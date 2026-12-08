/*
 * silhueta.js — processamento de imagem no navegador (OpenCV.js)
 * Mesmo algoritmo de python/silhueta_eva.py:
 *   1. acha a folha (maior quadrilátero claro) e corrige a perspectiva
 *   2. separa as ferramentas (escuras ou coloridas) do papel
 *   3. aplica folga + recorte para o dedo e vetoriza (mm)
 *   4. gera DXF R12 em milímetros
 */

export const PAPEIS = { A4: [210, 297], A3: [297, 420], CARTA: [215.9, 279.4] };

let cv = null;

/** Espera o OpenCV.js terminar de carregar (funciona com as duas formas de build). */
export async function iniciarOpenCV() {
  if (cv) return cv;
  let c = window.cv;
  while (!c) { await new Promise(r => setTimeout(r, 50)); c = window.cv; }
  if (c instanceof Promise) c = await c;
  else if (!c.Mat) await new Promise(r => { c.onRuntimeInitialized = r; });
  cv = c;
  return cv;
}

// ---------------------------------------------------------------------------
// utilitários
// ---------------------------------------------------------------------------
function elipse(d) {
  d = Math.max(1, Math.round(d)) | 1;            // ímpar
  return cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(d, d));
}

function pontosDe(contorno) {                      // Mat CV_32SC2 -> [[x,y],...]
  const d = contorno.data32S, pts = [];
  for (let i = 0; i < d.length; i += 2) pts.push([d[i], d[i + 1]]);
  return pts;
}

function maiorContorno(mask) {
  const conts = new cv.MatVector(), hier = new cv.Mat();
  cv.findContours(mask, conts, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE);
  let melhor = null, area = -1;
  for (let i = 0; i < conts.size(); i++) {
    const c = conts.get(i), a = cv.contourArea(c);
    if (a > area) { if (melhor) melhor.delete(); melhor = c; area = a; } else c.delete();
  }
  conts.delete(); hier.delete();
  return melhor;
}

function ordenarCantos(p) {
  const soma = p.map(([x, y]) => x + y), dif = p.map(([x, y]) => y - x);
  const idx = (arr, f) => arr.indexOf(f(...arr));
  return [p[idx(soma, Math.min)], p[idx(dif, Math.min)], p[idx(soma, Math.max)], p[idx(dif, Math.max)]];
}

// ---------------------------------------------------------------------------
// 1. folha
// ---------------------------------------------------------------------------
/**
 * Ajusta uma reta (mínimos quadrados totais) em cada borda do papel usando só
 * os pontos do contorno próximos dela e intersecta as retas: cantos subpixel.
 */
function refinarCantos(pts, cantos, tol) {
  const retas = [];
  for (let i = 0; i < 4; i++) {
    const a = cantos[i], b = cantos[(i + 1) % 4];
    const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy);
    const ux = dx / L, uy = dy / L;
    const sel = [];
    for (const [x, y] of pts) {
      const rx = x - a[0], ry = y - a[1];
      const t = (rx * ux + ry * uy) / L, dist = Math.abs(-rx * uy + ry * ux);
      if (t > 0.08 && t < 0.92 && dist < tol) sel.push([x, y]);
    }
    if (sel.length < 20) return cantos;
    let cx = 0, cy = 0;
    for (const [x, y] of sel) { cx += x; cy += y; }
    cx /= sel.length; cy /= sel.length;
    let sxx = 0, syy = 0, sxy = 0;
    for (const [x, y] of sel) { const u = x - cx, v = y - cy; sxx += u * u; syy += v * v; sxy += u * v; }
    const ang = 0.5 * Math.atan2(2 * sxy, sxx - syy);      // direção principal
    retas.push([[cx, cy], [Math.cos(ang), Math.sin(ang)]]);
  }
  const novos = [];
  for (let i = 0; i < 4; i++) {
    const [[p1x, p1y], [d1x, d1y]] = retas[(i + 3) % 4], [[p2x, p2y], [d2x, d2y]] = retas[i];
    const det = d1x * -d2y - -d2x * d1y;
    if (Math.abs(det) < 1e-9) return cantos;
    const bx = p2x - p1x, by = p2y - p1y;
    const s_ = (bx * -d2y - -d2x * by) / det;
    novos.push([p1x + s_ * d1x, p1y + s_ * d1y]);
  }
  const desvio = Math.max(...novos.map((n, i) => Math.hypot(n[0] - cantos[i][0], n[1] - cantos[i][1])));
  return desvio > 4 * tol ? cantos : novos;
}

function acharFolha(src) {
  const escala = Math.min(1, 1600 / Math.max(src.rows, src.cols));
  const peq = new cv.Mat(), cinza = new cv.Mat(), bin = new cv.Mat();
  cv.resize(src, peq, new cv.Size(0, 0), escala, escala, cv.INTER_AREA);
  cv.cvtColor(peq, cinza, cv.COLOR_RGBA2GRAY);
  cv.GaussianBlur(cinza, cinza, new cv.Size(5, 5), 0);
  cv.threshold(cinza, bin, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
  const k = cv.Mat.ones(15, 15, cv.CV_8U);
  cv.morphologyEx(bin, bin, cv.MORPH_CLOSE, k);
  const total = peq.rows * peq.cols;
  const maior = maiorContorno(bin);           // CHAIN_APPROX_NONE: todos os pontos
  peq.delete(); cinza.delete(); bin.delete(); k.delete();
  if (!maior) return null;
  if (cv.contourArea(maior) < 0.05 * total) { maior.delete(); return null; }

  const casco = new cv.Mat();
  cv.convexHull(maior, casco, false, true);
  const peri = cv.arcLength(casco, true);
  let cantos = null;
  for (let i = 0; i < 15 && !cantos; i++) {
    const f = 0.01 + i * (0.07 / 14), aprox = new cv.Mat();
    cv.approxPolyDP(casco, aprox, f * peri, true);
    if (aprox.rows === 4) cantos = ordenarCantos(pontosDe(aprox));
    aprox.delete();
  }
  if (cantos) cantos = refinarCantos(pontosDe(maior), cantos, 3).map(([x, y]) => [x / escala, y / escala]);
  maior.delete(); casco.delete();
  return cantos;
}

function retificar(src, cantos, papel, pxmm) {
  const [tl, tr, br, bl] = cantos;
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const larg = (dist(tl, tr) + dist(bl, br)) / 2, alt = (dist(tl, bl) + dist(tr, br)) / 2;
  const [a, b] = papel;
  const wmm = larg > alt ? Math.max(a, b) : Math.min(a, b);
  const hmm = larg > alt ? Math.min(a, b) : Math.max(a, b);
  const W = Math.round(wmm * pxmm), H = Math.round(hmm * pxmm);
  const s = cv.matFromArray(4, 1, cv.CV_32FC2, cantos.flat());
  const d = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, W - 1, 0, W - 1, H - 1, 0, H - 1]);
  const M = cv.getPerspectiveTransform(s, d), ret = new cv.Mat();
  cv.warpPerspective(src, ret, M, new cv.Size(W, H), cv.INTER_LINEAR);
  s.delete(); d.delete(); M.delete();
  return { ret, folha: [wmm, hmm] };
}

// ---------------------------------------------------------------------------
// 2. máscara das ferramentas
// ---------------------------------------------------------------------------
function preencherFuros(m) {
  const conts = new cv.MatVector(), hier = new cv.Mat();
  cv.findContours(m, conts, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
  const cheia = cv.Mat.zeros(m.rows, m.cols, cv.CV_8U);
  cv.drawContours(cheia, conts, -1, new cv.Scalar(255), cv.FILLED);
  conts.delete(); hier.delete();
  return cheia;
}

function limiarOtsu(hist, total) {
  let soma = 0;
  for (let i = 0; i < 256; i++) soma += i * hist[i];
  let somaB = 0, wB = 0, melhor = 0, t = 128;
  for (let i = 0; i < 256; i++) {
    wB += hist[i]; if (!wB) continue;
    const wF = total - wB; if (!wF) break;
    somaB += i * hist[i];
    const mB = somaB / wB, mF = (soma - somaB) / wF, v = wB * wF * (mB - mF) ** 2;
    if (v > melhor) { melhor = v; t = i; }
  }
  return t;
}

/**
 * Separa ferramenta de sombra com watershed. A borda da ferramenta é nítida e a
 * borda externa da sombra é suave: semeamos "ferramenta" no núcleo escuro de cada
 * peça e "papel" fora dos candidatos; as duas inundações se encontram na borda
 * mais forte, que é o contorno real da ferramenta.
 */
function removerSombras(rgb, norm, saturado, cheia, pxmm, guia = null, usarAuto = true) {
  const W = cheia.cols, H = cheia.rows, N = W * H;
  const rot = new cv.Mat();
  const nComp = cv.connectedComponents(cheia, rot, 8, cv.CV_32S);
  const L = rot.data32S;

  // limiar de Otsu dentro de cada peça
  const hist = new Uint32Array(nComp * 256), area = new Uint32Array(nComp);
  for (let i = 0; i < N; i++) { const l = L[i]; if (l) { hist[l * 256 + norm[i]]++; area[l]++; } }
  const lim = new Uint8Array(nComp);
  for (let l = 1; l < nComp; l++) lim[l] = limiarOtsu(hist.subarray(l * 256, l * 256 + 256), area[l]);

  const nucleo = cv.Mat.zeros(H, W, cv.CV_8U), nd = nucleo.data;
  for (let i = 0; i < N; i++) { const l = L[i]; if (l && (norm[i] < lim[l] || saturado[i])) nd[i] = 255; }
  const kCore = elipse(1.5 * pxmm), kFb = elipse(2 * pxmm);
  cv.erode(nucleo, nucleo, kCore);

  // peças sem núcleo claro (ex.: cromadas) mantêm o comportamento antigo
  const cont = new Uint32Array(nComp);
  for (let i = 0; i < N; i++) if (nd[i]) cont[L[i]]++;
  const fb = cv.Mat.zeros(H, W, cv.CV_8U), fd = fb.data;
  for (let i = 0; i < N; i++) {
    const l = L[i];
    if (l && cont[l] < 0.1 * area[l]) { fd[i] = 255; nd[i] = 0; }
  }
  cv.erode(fb, fb, kFb);

  // área de busca ampliada em volta dos riscos de "ferramenta" do usuário
  const area2 = cheia.clone(), ad = area2.data;
  let gd = null;
  if (guia) {
    gd = guia.data;
    const g2 = cv.Mat.zeros(H, W, cv.CV_8U), g2d = g2.data;
    for (let i = 0; i < N; i++) if (gd[i] === 2) g2d[i] = 255;
    const k = elipse(6 * pxmm);
    cv.dilate(g2, g2, k);
    for (let i = 0; i < N; i++) if (g2d[i]) ad[i] = 255;
    g2.delete(); k.delete();
  }
  if (!usarAuto) {                       // sem remoção automática: semente = miolo da peça
    const ero = new cv.Mat();
    cv.erode(cheia, ero, kFb);
    const ed0 = ero.data;
    for (let i = 0; i < N; i++) { nd[i] = ed0[i]; fd[i] = 0; }
    ero.delete();
  }
  const marc = new cv.Mat(H, W, cv.CV_32S), md = marc.data32S;
  for (let i = 0; i < N; i++) {
    md[i] = ad[i] === 0 ? 1 : (nd[i] || fd[i]) ? 2 : 0;
    if (gd && gd[i]) md[i] = gd[i];        // riscos do usuário têm prioridade
  }
  area2.delete();
  const suave = new cv.Mat();
  const sigma = 0.6 * pxmm / 5 + 0.4;
  cv.GaussianBlur(rgb, suave, new cv.Size(0, 0), sigma, sigma);
  cv.watershed(suave, marc);

  const ferr = cv.Mat.zeros(H, W, cv.CV_8U), ed = ferr.data;
  for (let i = 0; i < N; i++) if (md[i] === 2) ed[i] = 255;
  // pixels de fronteira (-1) colados na ferramenta entram nela
  const dil = new cv.Mat(), k3 = elipse(3);
  cv.dilate(ferr, dil, k3);
  const dd = dil.data;
  for (let i = 0; i < N; i++) if (md[i] === -1 && dd[i]) ed[i] = 255;
  const kO = elipse(1.0 * pxmm);
  cv.morphologyEx(ferr, ferr, cv.MORPH_OPEN, kO);
  const res = preencherFuros(ferr);
  [rot, nucleo, kCore, kFb, fb, marc, suave, ferr, dil, k3, kO].forEach(x => x.delete());
  return res;
}

/** Riscos do usuário direto na máscara: 1 = apaga (papel/sombra), 2 = inclui (ferramenta). */
function aplicarGuia(m, guia) {
  const d = m.data, g = guia.data;
  for (let i = 0; i < d.length; i++) { if (g[i] === 1) d[i] = 0; else if (g[i] === 2) d[i] = 255; }
  const r = preencherFuros(m);
  m.delete();
  return r;
}

/** Cromaticidade mediana do papel (cor sem brilho) e distância dela ao cinza. */
function corDoFundo(ret, pxmm) {
  const W = ret.cols, H = ret.rows, d = ret.data, m = Math.round(8 * pxmm);
  const R = [], G = [], B = [];
  for (let y = m; y < H - m; y += 3)
    for (let x = m; x < W - m; x += 3) {
      const i = (y * W + x) * 4, s = d[i] + d[i + 1] + d[i + 2] + 1e-3;
      R.push(d[i] / s); G.push(d[i + 1] / s); B.push(d[i + 2] / s);
    }
  const med = a => { a.sort((p, q) => p - q); return a[a.length >> 1]; };
  const c = [med(R), med(G), med(B)];
  return { croma: c, satur: Math.hypot(c[0] - 1 / 3, c[1] - 1 / 3, c[2] - 1 / 3) };
}

/**
 * Chroma key: é papel (com ou sem sombra) o que tem a mesma COR do papel.
 * A sombra muda o brilho, mas quase não muda a proporção entre R, G e B;
 * metal e cabos pretos não têm a cor do papel, mesmo dentro da sombra.
 */
function mascaraFundoColorido(ret, pxmm, margemMm, fundo, sensibilidade) {
  const W = ret.cols, H = ret.rows, d = ret.data, [cr, cg, cb] = fundo.croma;
  const tol = fundo.satur * Math.min(0.7, Math.max(0.2, 0.45 + (60 - sensibilidade) / 300));
  const m = cv.Mat.zeros(H, W, cv.CV_8U), out = m.data, b = Math.round(margemMm * pxmm);
  for (let y = b; y < H - b; y++)
    for (let x = b; x < W - b; x++) {
      const j = y * W + x, i = j * 4, r = d[i], g = d[i + 1], bl = d[i + 2], s = r + g + bl + 1e-3;
      const dist = Math.hypot(r / s - cr, g / s - cg, bl / s - cb);
      const ehFundo = dist < tol && Math.max(r, g, bl) > 22;
      if (!ehFundo) out[j] = 255;
    }
  const kA = elipse(1.0 * pxmm), kF = elipse(1.5 * pxmm);
  cv.morphologyEx(m, m, cv.MORPH_OPEN, kA);
  cv.morphologyEx(m, m, cv.MORPH_CLOSE, kF);
  kA.delete(); kF.delete();
  const r = preencherFuros(m);
  m.delete();
  return r;
}

function mascaraFerramentas(ret, pxmm, margemMm, sensibilidade, sombras = true, guia = null, info = {}) {
  const W = ret.cols, H = ret.rows;
  const fundoCor = corDoFundo(ret, pxmm);
  info.fundo = fundoCor.satur > 0.12 ? "colorido" : "branco";
  if (info.fundo === "colorido") {
    const m = mascaraFundoColorido(ret, pxmm, margemMm, fundoCor, sensibilidade);
    return guia ? aplicarGuia(m, guia) : m;
  }
  const rgb = new cv.Mat(), hsv = new cv.Mat(), cinza = new cv.Mat();
  cv.cvtColor(ret, rgb, cv.COLOR_RGBA2RGB);
  cv.cvtColor(rgb, hsv, cv.COLOR_RGB2HSV);
  cv.cvtColor(rgb, cinza, cv.COLOR_RGB2GRAY);

  // cor do papel estimada: fechamento (máximo local) de 80 mm em 1 px/mm
  const peq = new cv.Mat(), fundo = new cv.Mat();
  cv.resize(cinza, peq, new cv.Size(Math.round(W / pxmm), Math.round(H / pxmm)), 0, 0, cv.INTER_AREA);
  const k80 = elipse(81);
  cv.morphologyEx(peq, peq, cv.MORPH_CLOSE, k80, new cv.Point(-1, -1), 1, cv.BORDER_REPLICATE);
  cv.GaussianBlur(peq, peq, new cv.Size(0, 0), 10, 10, cv.BORDER_REPLICATE);
  cv.resize(peq, fundo, new cv.Size(W, H), 0, 0, cv.INTER_LINEAR);

  const m = cv.Mat.zeros(H, W, cv.CV_8U);
  const g = cinza.data, f = fundo.data, hs = hsv.data, out = m.data;
  const norm = new Uint8Array(W * H), saturado = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) {
    norm[i] = Math.min(255, Math.round((g[i] * 255) / Math.max(f[i], 1)));
    saturado[i] = hs[i * 3 + 1] > 70 && hs[i * 3 + 2] > 40 ? 1 : 0;
  }
  const limiar = 255 - sensibilidade, b = Math.round(margemMm * pxmm);
  for (let y = b; y < H - b; y++) {
    for (let x = b; x < W - b; x++) {
      const i = y * W + x;
      if (norm[i] < limiar || saturado[i]) out[i] = 255;
    }
  }
  [hsv, cinza, peq, fundo, k80].forEach(x => x.delete());

  const kA = elipse(1.5 * pxmm), kF = elipse(3 * pxmm);
  cv.morphologyEx(m, m, cv.MORPH_OPEN, kA);
  cv.morphologyEx(m, m, cv.MORPH_CLOSE, kF);
  kA.delete(); kF.delete();

  // preenche furos internos (o EVA é vazado inteiro)
  let cheia = preencherFuros(m);
  m.delete();
  if (sombras || guia) {
    const semSombra = removerSombras(rgb, norm, saturado, cheia, pxmm, guia, sombras);
    cheia.delete();
    cheia = semSombra;
  }
  rgb.delete();
  return cheia;
}

// ---------------------------------------------------------------------------
// 3. folga, dedo, vetorização
// ---------------------------------------------------------------------------
function posicaoDedo(mask, cont, pxmm) {
  const r = cv.minAreaRect(cont);
  const { width: w, height: h } = r.size;
  const a = ((r.angle + (w > h ? 90 : 0)) * Math.PI) / 180;
  const dx = Math.cos(a), dy = Math.sin(a), passo = 0.5 * pxmm;
  let x = r.center.x, y = r.center.y;
  const W = mask.cols, H = mask.rows, d = mask.data;
  for (let i = 0; i < 400 * pxmm; i++) {
    const xi = Math.round(x), yi = Math.round(y);
    if (xi < 0 || yi < 0 || xi >= W || yi >= H || d[yi * W + xi] === 0) break;
    x += dx * passo; y += dy * passo;
  }
  return [Math.round(x), Math.round(y)];
}

/** Média gaussiana circular ao longo do contorno (tira o serrilhado). */
function suavizarPontos(pts, sigma) {
  const n = pts.length;
  if (sigma < 0.5 || n < 10) return pts;
  const r = Math.min(Math.floor(3 * sigma), Math.floor(n / 2) - 1);
  const k = [];
  let soma = 0;
  for (let i = -r; i <= r; i++) { const w = Math.exp(-(i * i) / (2 * sigma * sigma)); k.push(w); soma += w; }
  return pts.map((_, i) => {
    let x = 0, y = 0;
    for (let j = -r; j <= r; j++) {
      const p = pts[(i + j + n) % n], w = k[j + r] / soma;
      x += p[0] * w; y += p[1] * w;
    }
    return [x, y];
  });
}

function extrairContornos(mask, pxmm, folgaMm, minAreaMm2, dedoMm, suavizarMm = 1) {
  if (folgaMm > 0) {
    const k = elipse(2 * Math.round(folgaMm * pxmm) + 1);
    cv.dilate(mask, mask, k);
    k.delete();
  }
  const conts = new cv.MatVector(), hier = new cv.Mat();
  cv.findContours(mask, conts, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE);
  const saida = [];
  for (let i = 0; i < conts.size(); i++) {
    const c = conts.get(i);
    if (cv.contourArea(c) / (pxmm * pxmm) < minAreaMm2) { c.delete(); continue; }
    const indiv = cv.Mat.zeros(mask.rows, mask.cols, cv.CV_8U);
    const um = new cv.MatVector(); um.push_back(c);
    cv.drawContours(indiv, um, 0, new cv.Scalar(255), cv.FILLED);
    um.delete();
    if (dedoMm > 0) {
      const [x, y] = posicaoDedo(indiv, c, pxmm);
      cv.circle(indiv, new cv.Point(x, y), Math.round((dedoMm * pxmm) / 2), new cv.Scalar(255), cv.FILLED);
    }
    if (suavizarMm > 0) {
      // fechamento: preenche dentes e reentrâncias estreitas (o encaixe só
      // fica mais folgado ali, nunca mais apertado)
      const kS = elipse(2 * suavizarMm * pxmm + 1);
      cv.morphologyEx(indiv, indiv, cv.MORPH_CLOSE, kS);
      kS.delete();
    }
    const cmax = maiorContorno(indiv);
    const lisa = suavizarPontos(pontosDe(cmax), 0.4 * suavizarMm * pxmm);
    const pm = cv.matFromArray(lisa.length, 1, cv.CV_32FC2, lisa.flat()), aprox = new cv.Mat();
    cv.approxPolyDP(pm, aprox, 0.1 * pxmm, true);
    const d = aprox.data32F, pts = [];
    for (let j = 0; j < d.length; j += 2) pts.push([d[j] / pxmm, d[j + 1] / pxmm]);
    saida.push(pts);
    [indiv, cmax, pm, aprox, c].forEach(m => m.delete());
  }
  conts.delete(); hier.delete();
  return saida;
}

// ---------------------------------------------------------------------------
// API principal
// ---------------------------------------------------------------------------
/**
 * @param {HTMLCanvasElement|HTMLImageElement} fonte  foto já carregada
 * @returns {{folha:number[], imagem:string, ferramentas:{pts:number[][],largura:number,altura:number}[]}}
 */
export function processar(fonte, { papel = "A4", folga = 1.5, dedo = 0, sensibilidade = 60,
                                   minArea = 150, margem = 4, pxmm = 5, sombras = true, suavizar = 1,
                                   riscos = [] } = {}) {
  const src = cv.imread(fonte);
  try {
    const cantos = acharFolha(src);
    if (!cantos) throw new Error("Não encontrei a folha. Use fundo escuro e deixe os 4 cantos visíveis.");
    const { ret, folha } = retificar(src, cantos, PAPEIS[papel] || PAPEIS.A4, pxmm);
    // riscos do usuário (em mm) -> máscara guia na escala da imagem retificada
    let guia = null;
    if (riscos.length) {
      guia = cv.Mat.zeros(ret.rows, ret.cols, cv.CV_8U);
      for (const r of riscos) {
        const esp = Math.max(1, Math.round(r.largura * pxmm)), cor = new cv.Scalar(r.tipo);
        const pts = r.pts.map(([x, y]) => new cv.Point(Math.round(x * pxmm), Math.round(y * pxmm)));
        if (pts.length === 1) cv.circle(guia, pts[0], Math.round(esp / 2), cor, cv.FILLED);
        for (let j = 1; j < pts.length; j++) cv.line(guia, pts[j - 1], pts[j], cor, esp, cv.LINE_8);
      }
    }
    const info = {};
    const mask = mascaraFerramentas(ret, pxmm, margem, sensibilidade, sombras, guia, info);
    if (guia) guia.delete();
    const polis = extrairContornos(mask, pxmm, folga, minArea, dedo, suavizar);
    mask.delete();

    // imagem retificada reduzida, para mostrar por baixo dos contornos
    const k = 1000 / Math.max(ret.rows, ret.cols), peq = new cv.Mat();
    cv.resize(ret, peq, new cv.Size(0, 0), k, k, cv.INTER_AREA);
    const cnv = document.createElement("canvas");
    cv.imshow(cnv, peq);
    peq.delete(); ret.delete();
    if (!polis.length) throw new Error("Nenhuma ferramenta encontrada. Tente aumentar a sensibilidade.");

    const amplitude = (v) => Math.max(...v) - Math.min(...v);
    return {
      folha,
      fundo: info.fundo,
      imagem: cnv.toDataURL("image/jpeg", 0.8),
      ferramentas: polis.map(p => ({
        pts: p.map(([x, y]) => [+x.toFixed(2), +y.toFixed(2)]),
        largura: +amplitude(p.map(q => q[0])).toFixed(1),
        altura: +amplitude(p.map(q => q[1])).toFixed(1),
      })),
    };
  } finally {
    src.delete();
  }
}

// ---------------------------------------------------------------------------
// 4. DXF R12 (mm). Abre em LightBurn, RDWorks, LaserCAD, Inkscape, AutoCAD...
// ---------------------------------------------------------------------------
export function gerarDXF(polis, folha, incluirFolha = true) {
  const h = folha[1], L = [];
  L.push("0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1009",
         "9", "$INSUNITS", "70", "4", "9", "$MEASUREMENT", "70", "1", "0", "ENDSEC");
  L.push("0", "SECTION", "2", "TABLES", "0", "TABLE", "2", "LAYER", "70", "2",
         "0", "LAYER", "2", "CORTE", "70", "0", "62", "1", "6", "CONTINUOUS",
         "0", "LAYER", "2", "REFERENCIA", "70", "0", "62", "5", "6", "CONTINUOUS",
         "0", "ENDTAB", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES");
  const poli = (pts, camada) => {
    L.push("0", "POLYLINE", "8", camada, "66", "1", "70", "1", "10", "0.0", "20", "0.0", "30", "0.0");
    for (const [x, y] of pts)
      L.push("0", "VERTEX", "8", camada, "10", x.toFixed(3), "20", (h - y).toFixed(3), "30", "0.0");
    L.push("0", "SEQEND", "8", camada);
  };
  polis.forEach(p => poli(p, "CORTE"));
  if (incluirFolha) poli([[0, 0], [folha[0], 0], [folha[0], h], [0, h]], "REFERENCIA");
  L.push("0", "ENDSEC", "0", "EOF");
  return L.join("\n") + "\n";
}
