/*
 * silhueta.js — processamento de imagem no navegador (OpenCV.js)
 *
 *   1. acha a folha e refina os 4 cantos (ajuste de reta em cada lado, subpixel)
 *      e corrige a perspectiva
 *   2. REMOÇÃO DE SOMBRAS / separação das ferramentas:
 *      - modela a luz do papel (superfície quadrática por canal) e normaliza a imagem
 *      - sementes de ferramenta: lado escuro de bordas NÍTIDAS com papel limpo do outro
 *        lado, pixels muito escuros ou bem coloridos; crescem pelo interior uniforme
 *      - sementes de fundo: papel limpo + rampas SUAVES que descem do papel (sombras)
 *      - watershed (Meyer) no relevo do gradiente de cor: a fronteira cai na borda
 *        nítida da ferramenta, não na borda difusa da sombra
 *   3. suaviza, aplica folga exata (transformada de distância) e recorte para o dedo
 *   4. vetoriza: contorno suavizado + simplificação (Douglas-Peucker) em mm
 *   5. exporta DXF R12 ou SVG (vermelho = corte, azul = referência)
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

/** Máscara (Uint8Array 0/1) só com os componentes conectados de área >= minPx. */
function grandes(bin, minPx) {
  const lab = new cv.Mat(), st = new cv.Mat(), ce = new cv.Mat();
  const n = cv.connectedComponentsWithStats(bin, lab, st, ce, 8, cv.CV_32S);
  const ok = new Uint8Array(n);
  for (let j = 1; j < n; j++) ok[j] = st.intAt(j, cv.CC_STAT_AREA) >= minPx ? 1 : 0;
  const ld = lab.data32S, out = new Uint8Array(ld.length);
  for (let i = 0; i < ld.length; i++) out[i] = ok[ld[i]];
  lab.delete(); st.delete(); ce.delete();
  return out;
}

function ordenarCantos(p) {
  const soma = p.map(([x, y]) => x + y), dif = p.map(([x, y]) => y - x);
  const idx = (arr, f) => arr.indexOf(f(...arr));
  return [p[idx(soma, Math.min)], p[idx(dif, Math.min)], p[idx(soma, Math.max)], p[idx(dif, Math.max)]];
}

/** Reta por mínimos quadrados totais: { p: ponto médio, d: direção unitária }. */
function ajustarReta(pts) {
  let mx = 0, my = 0;
  for (const [x, y] of pts) { mx += x; my += y; }
  mx /= pts.length; my /= pts.length;
  let sxx = 0, sxy = 0, syy = 0;
  for (const [x, y] of pts) { const a = x - mx, b = y - my; sxx += a * a; sxy += a * b; syy += b * b; }
  const t = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  return { p: [mx, my], d: [Math.cos(t), Math.sin(t)] };
}

function intersecao(a, b) {
  const det = b.d[0] * a.d[1] - a.d[0] * b.d[1];
  if (Math.abs(det) < 1e-9) return null;
  const ex = b.p[0] - a.p[0], ey = b.p[1] - a.p[1];
  const t = (b.d[0] * ey - b.d[1] * ex) / det;
  return [a.p[0] + t * a.d[0], a.p[1] + t * a.d[1]];
}

/** Resolve o sistema linear A·x = b (eliminação de Gauss com pivotamento). */
function resolver(A, b) {
  const n = b.length, M = A.map((l, i) => [...l, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let l = c + 1; l < n; l++) if (Math.abs(M[l][c]) > Math.abs(M[p][c])) p = l;
    [M[c], M[p]] = [M[p], M[c]];
    if (Math.abs(M[c][c]) < 1e-12) return null;
    for (let l = c + 1; l < n; l++) {
      const f = M[l][c] / M[c][c];
      for (let k = c; k <= n; k++) M[l][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let l = n - 1; l >= 0; l--) {
    let s = M[l][n];
    for (let k = l + 1; k < n; k++) s -= M[l][k] * x[k];
    x[l] = s / M[l][l];
  }
  return x;
}

// ---------------------------------------------------------------------------
// 1. folha
// ---------------------------------------------------------------------------
function acharFolha(src) {
  const escala = Math.min(1, 1400 / Math.max(src.rows, src.cols));
  const peq = new cv.Mat(), cinza = new cv.Mat(), bin = new cv.Mat();
  cv.resize(src, peq, new cv.Size(0, 0), escala, escala, cv.INTER_AREA);
  cv.cvtColor(peq, cinza, cv.COLOR_RGBA2GRAY);
  cv.GaussianBlur(cinza, cinza, new cv.Size(5, 5), 0);
  cv.threshold(cinza, bin, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
  const k = elipse(21);
  cv.morphologyEx(bin, bin, cv.MORPH_CLOSE, k);
  const total = peq.rows * peq.cols;
  const maior = maiorContorno(bin);
  peq.delete(); cinza.delete(); bin.delete(); k.delete();
  if (!maior) return null;
  if (cv.contourArea(maior) < 0.05 * total) { maior.delete(); return null; }

  // cantos aproximados
  const casco = new cv.Mat();
  cv.convexHull(maior, casco, false, true);
  const peri = cv.arcLength(casco, true);
  let aprox = null;
  for (let i = 0; i < 15 && !aprox; i++) {
    const f = 0.01 + i * (0.07 / 14), a = new cv.Mat();
    cv.approxPolyDP(casco, a, f * peri, true);
    if (a.rows === 4) aprox = ordenarCantos(pontosDe(a));
    a.delete();
  }
  const borda = pontosDe(maior);
  maior.delete(); casco.delete();
  if (!aprox) return null;

  // refino: uma reta por lado, usando só o miolo de cada lado (longe dos cantos)
  const retas = [];
  for (let s = 0; s < 4; s++) {
    const A = aprox[s], B = aprox[(s + 1) % 4];
    const dx = B[0] - A[0], dy = B[1] - A[1], L = Math.hypot(dx, dy);
    const tol = Math.max(3, 0.012 * L), sel = [];
    for (const [x, y] of borda) {
      const t = ((x - A[0]) * dx + (y - A[1]) * dy) / (L * L);
      const dist = Math.abs((x - A[0]) * dy - (y - A[1]) * dx) / L;
      if (t > 0.12 && t < 0.88 && dist < tol) sel.push([x, y]);
    }
    retas.push(sel.length >= 20 ? ajustarReta(sel) : null);
  }
  let cantos = aprox;
  if (retas.every(Boolean)) {
    const r = [3, 0, 1, 2].map((a, i) => intersecao(retas[a], retas[i]));
    // aceita o refino só se ficar perto da aproximação
    if (r.every((p, i) => p && Math.hypot(p[0] - aprox[i][0], p[1] - aprox[i][1]) < 0.03 * peri)) cantos = r;
  }
  return cantos.map(([x, y]) => [x / escala, y / escala]);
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
  const d = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, W, 0, W, H, 0, H]);
  const M = cv.getPerspectiveTransform(s, d), ret = new cv.Mat();
  cv.warpPerspective(src, ret, M, new cv.Size(W, H), cv.INTER_CUBIC, cv.BORDER_REPLICATE);
  s.delete(); d.delete(); M.delete();
  return { ret, folha: [wmm, hmm] };
}

// ---------------------------------------------------------------------------
// 2. iluminação do papel e máscara das ferramentas
// ---------------------------------------------------------------------------

/**
 * Estima a cor do papel em cada ponto (por canal), a 1 px/mm:
 * fechamento morfológico grande como 1º palpite, depois ajuste de uma superfície
 * quadrática só nos pixels que parecem papel. Funciona mesmo com ferramentas grandes.
 */
function modeloFundo(canais, W, H, pxmm) {
  const w = Math.max(8, Math.round(W / pxmm)), h = Math.max(8, Math.round(H / pxmm));
  const peq = canais.map(c => { const m = new cv.Mat(); cv.resize(c, m, new cv.Size(w, h), 0, 0, cv.INTER_AREA); return m; });
  const cinza = new Float32Array(w * h);
  for (const m of peq) for (let i = 0; i < w * h; i++) cinza[i] += m.data[i] / 3;

  const g8 = cv.matFromArray(h, w, cv.CV_8U, Array.from(cinza, v => Math.round(v)));
  const k = elipse(Math.min(121, Math.max(w, h) | 1));
  cv.morphologyEx(g8, g8, cv.MORPH_CLOSE, k, new cv.Point(-1, -1), 1, cv.BORDER_REPLICATE);
  cv.GaussianBlur(g8, g8, new cv.Size(0, 0), 8, 8, cv.BORDER_REPLICATE);
  k.delete();

  // pixels de papel: claros em relação ao 1º palpite
  const usar = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) usar[i] = cinza[i] >= 0.86 * g8.data[i] ? 1 : 0;
  g8.delete();

  const termos = (x, y) => { const u = x / w - 0.5, v = y / h - 0.5; return [1, u, v, u * u, u * v, v * v]; };
  const ajustar = (dados) => {
    const A = Array.from({ length: 6 }, () => new Array(6).fill(0)), b = new Array(6).fill(0);
    for (let y = 0; y < h; y += 2) for (let x = 0; x < w; x += 2) {
      const i = y * w + x;
      if (!usar[i]) continue;
      const t = termos(x, y), z = dados[i];
      for (let r = 0; r < 6; r++) { b[r] += t[r] * z; for (let c = 0; c < 6; c++) A[r][c] += t[r] * t[c]; }
    }
    return resolver(A, b);
  };
  // 2 passagens: a 2ª descarta o que ficou escuro demais em relação à 1ª superfície (sombras)
  for (let passo = 0; passo < 2; passo++) {
    const coef = ajustar(cinza);
    if (!coef) break;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const t = termos(x, y), i = y * w + x;
      const z = t.reduce((s, v, j) => s + v * coef[j], 0);
      usar[i] = usar[i] && cinza[i] >= 0.9 * z ? 1 : 0;
    }
  }

  // superfície final por canal, ampliada para o tamanho da imagem
  const saida = peq.map(m => {
    const coef = ajustar(m.data) || [128, 0, 0, 0, 0, 0];
    const f = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
      f[y * w + x] = Math.max(20, termos(x, y).reduce((s, v, j) => s + v * coef[j], 0));
    const mf = cv.matFromArray(h, w, cv.CV_32F, Array.from(f)), grande = new cv.Mat();
    cv.resize(mf, grande, new cv.Size(W, H), 0, 0, cv.INTER_LINEAR);
    mf.delete();
    return grande;
  });
  peq.forEach(m => m.delete());
  return saida;
}

/**
 * Watershed por inundação (Meyer) com fila de prioridade por níveis (0–255).
 * rotulo: 0 = desconhecido, >0 = semente; é preenchido no lugar.
 */
function inundar(rotulo, relevo, W, H) {
  const N = W * H, filas = Array.from({ length: 256 }, () => []);
  const pend = new Uint8Array(N), naFila = new Uint8Array(N);
  const empurrar = (j, lab, nivel) => {
    if (rotulo[j] || naFila[j]) return;
    naFila[j] = 1; pend[j] = lab;
    filas[Math.max(nivel, relevo[j])].push(j);
  };
  const vizinhos = (i, f) => {
    const x = i % W;
    if (x > 0) f(i - 1);
    if (x < W - 1) f(i + 1);
    if (i >= W) f(i - W);
    if (i < N - W) f(i + W);
  };
  for (let i = 0; i < N; i++) if (rotulo[i]) vizinhos(i, j => empurrar(j, rotulo[i], 0));
  for (let nivel = 0; nivel < 256; nivel++) {
    const fila = filas[nivel];
    for (let p = 0; p < fila.length; p++) {               // FIFO: crescimento justo entre as sementes
      const i = fila[p];
      rotulo[i] = pend[i];
      vizinhos(i, j => empurrar(j, rotulo[i], nivel));
    }
    filas[nivel] = null;
  }
}

function mascaraFerramentas(ret, pxmm, margemMm, sensibilidade) {
  const W = ret.cols, H = ret.rows, N = W * H;
  const rgb = new cv.Mat();
  cv.cvtColor(ret, rgb, cv.COLOR_RGBA2RGB);
  cv.GaussianBlur(rgb, rgb, new cv.Size(0, 0), Math.max(0.6, 0.12 * pxmm));
  const canais = new cv.MatVector();
  cv.split(rgb, canais);
  const cs = [canais.get(0), canais.get(1), canais.get(2)];
  const fundo = modeloFundo(cs, W, H, pxmm);

  // imagem normalizada: papel vira branco uniforme, sem gradiente de luz
  const norm = new cv.Mat(H, W, cv.CV_8UC3);
  const nd = norm.data, lum = new Uint8Array(N), croma = new Uint8Array(N);
  const c0 = cs[0].data, c1 = cs[1].data, c2 = cs[2].data;
  const f0 = fundo[0].data32F, f1 = fundo[1].data32F, f2 = fundo[2].data32F;
  for (let i = 0; i < N; i++) {
    const r = Math.min(255, (255 * c0[i]) / f0[i]);
    const g = Math.min(255, (255 * c1[i]) / f1[i]);
    const b = Math.min(255, (255 * c2[i]) / f2[i]);
    nd[3 * i] = r; nd[3 * i + 1] = g; nd[3 * i + 2] = b;
    lum[i] = (r + g + b) / 3;
    croma[i] = Math.max(r, g, b) - Math.min(r, g, b);
  }
  cs.forEach(c => c.delete()); canais.delete(); fundo.forEach(f => f.delete()); rgb.delete();

  // ---- gradiente (inclinação do brilho, em unidades por mm) ----
  const lumM = cv.matFromArray(H, W, cv.CV_8U, lum), gx = new cv.Mat(), gy = new cv.Mat();
  cv.Sobel(lumM, gx, cv.CV_32F, 1, 0, 3);
  cv.Sobel(lumM, gy, cv.CV_32F, 0, 1, 3);
  lumM.delete();
  const gxd = Float32Array.from(gx.data32F), gyd = Float32Array.from(gy.data32F);
  gx.delete(); gy.delete();

  const b = Math.max(1, Math.round(margemMm * pxmm));
  const dentro = (x, y) => x >= b && y >= b && x < W - b && y < H - b;

  // ---- sementes de FERRAMENTA ----
  // (a) borda nítida com papel limpo de um lado: o lado escuro é ferramenta.
  //     A borda de uma sombra é difusa (não passa no limiar) e, no encontro
  //     ferramenta–sombra, nenhum dos lados é papel limpo: sombra nunca vira semente.
  // (b) muito escuro ou bem colorido (sombra não é tão escura nem colorida)
  const limiarBorda = Math.max(25, 140 - sensibilidade);  // padrão 80 níveis/mm
  const fg = cv.Mat.zeros(H, W, cv.CV_8U);
  {
    const fd = fg.data, k = pxmm / 8;                       // Sobel 3x3 = 8 × inclinação por px
    const d1 = Math.max(2, 0.7 * pxmm), d2 = Math.max(3, 1.6 * pxmm);
    for (let y = b; y < H - b; y++) for (let x = b; x < W - b; x++) {
      const i = y * W + x, gxv = gxd[i], gyv = gyd[i], g = Math.hypot(gxv, gyv);
      if (g * k <= limiarBorda) continue;
      const ux = gxv / g, uy = gyv / g;                      // aponta para o lado claro
      const xc = Math.round(x + ux * d1), yc = Math.round(y + uy * d1);
      if (!dentro(xc, yc)) continue;
      const claro = lum[yc * W + xc];
      if (claro < 215 || croma[yc * W + xc] > 35) continue;  // o lado claro tem que ser papel
      for (let d = d1; d <= d2; d += 1) {
        const xe = Math.round(x - ux * d), ye = Math.round(y - uy * d);
        if (!dentro(xe, ye)) break;
        const j = ye * W + xe;
        if (claro - lum[j] < 35) break;                      // pouco contraste: não marca
        fd[j] = 255;
      }
    }
    const escuro = 30 + sensibilidade / 2;                  // padrão 60 (≈ 24% da luz do papel)
    for (let i = 0; i < N; i++)
      if (lum[i] < escuro || (croma[i] > 70 && lum[i] < 235)) fd[i] = 255;
  }
  const fgOk = grandes(fg, 2 * pxmm * pxmm);
  fg.delete();

  // ---- sementes de FUNDO: papel limpo, em regiões grandes ----
  const papel = new cv.Mat(H, W, cv.CV_8U);
  {
    const pd = papel.data;
    for (let i = 0; i < N; i++) pd[i] = lum[i] > 226 && croma[i] < 28 ? 255 : 0;
  }
  const kB = elipse(1.2 * pxmm);
  cv.morphologyEx(papel, papel, cv.MORPH_OPEN, kB);
  kB.delete();
  const papelOk = grandes(papel, 100 * pxmm * pxmm);
  papel.delete();

  // ---- sementes de SOMBRA: rampa suave que desce a partir do papel limpo.
  //      Percorre a rampa para baixo até ela acabar (brilho para de cair, aparece
  //      borda nítida, ou a inclinação volta a subir = começo de outra coisa).
  const sombra = new Uint8Array(N);
  {
    const k = pxmm / 8, minimo = 12;                         // inclinação mínima (acima do ruído), níveis/mm
    const d1 = Math.max(2, 0.7 * pxmm), maxPassos = Math.round(8 * pxmm);
    const incl = (j) => Math.hypot(gxd[j], gyd[j]) * k;
    for (let y = b; y < H - b; y += 1) for (let x = b; x < W - b; x += 1) {
      const i = y * W + x, gxv = gxd[i], gyv = gyd[i], g = Math.hypot(gxv, gyv), gi = g * k;
      if (gi <= minimo || gi > limiarBorda) continue;
      const ux = gxv / g, uy = gyv / g;
      const xc = Math.round(x + ux * d1), yc = Math.round(y + uy * d1);
      if (!dentro(xc, yc)) continue;
      const claro = lum[yc * W + xc];
      if (claro < 215 || croma[yc * W + xc] > 35) continue;   // começa no papel limpo
      // entre o ponto e o papel não pode haver borda nítida (senão é a "cauda" de uma
      // borda de ferramenta, e não uma rampa de sombra)
      let nitida = false;
      for (let s = 1; s <= Math.ceil(d1) + 1 && !nitida; s++) {
        const xs = Math.round(x + ux * s), ys = Math.round(y + uy * s);
        if (dentro(xs, ys) && incl(ys * W + xs) > limiarBorda) nitida = true;
      }
      if (nitida) continue;
      let ant = lum[i], maxI = gi, minDepois = Infinity;
      for (let s = 0; s < maxPassos; s++) {
        const xe = Math.round(x - ux * s), ye = Math.round(y - uy * s);
        if (!dentro(xe, ye)) break;
        const j = ye * W + xe, l = lum[j], q = incl(j);
        if (q > limiarBorda || l > ant + 3 || croma[j] > 40) break;
        if (q > maxI) maxI = q;
        if (q < 0.6 * maxI) minDepois = Math.min(minDepois, q);
        if (minDepois < Infinity && q > 1.6 * minDepois + 8) break;   // nova subida: outra borda
        if (claro - l > 10) sombra[j] = 1;
        ant = Math.min(ant, l);
      }
    }
  }

  // ---- watershed (inundação de Meyer) sobre o relevo do gradiente:
  //      ferramenta e papel crescem a partir das sementes, do mais plano para o mais íngreme,
  //      e se encontram na crista = borda nítida. A sombra é uma rampa suave (relevo baixo)
  //      e é atravessada pelo papel antes que a ferramenta consiga "transbordar".
  // relevo = maior gradiente entre R, G e B: separa também ferramenta colorida de sombra
  // cinza com o mesmo brilho (ex.: cabo vermelho sobre a própria sombra)
  const relevo = new Uint8Array(N);
  {
    const k = pxmm / 8 / 4;                                  // níveis por mm ÷ 4
    for (let i = 0; i < N; i++) relevo[i] = Math.min(255, Math.hypot(gxd[i], gyd[i]) * k);
    const ch = new cv.MatVector();
    cv.split(norm, ch);
    for (let c = 0; c < 3; c++) {
      const m1 = ch.get(c), sx = new cv.Mat(), sy = new cv.Mat();
      cv.Sobel(m1, sx, cv.CV_32F, 1, 0, 3);
      cv.Sobel(m1, sy, cv.CV_32F, 0, 1, 3);
      const xd = sx.data32F, yd = sy.data32F;
      for (let i = 0; i < N; i++) {
        const v = Math.min(255, Math.hypot(xd[i], yd[i]) * k);
        if (v > relevo[i]) relevo[i] = v;
      }
      m1.delete(); sx.delete(); sy.delete();
    }
    ch.delete();
  }
  // ---- as sementes de ferramenta crescem pelo interior uniforme da própria peça
  //      (mesmo brilho/cor da semente), sem atravessar borda nítida nem sombra marcada.
  //      Assim o interior liso de uma peça cinza não é "roubado" pelo fundo.
  {
    const ref = new Int16Array(N).fill(-1), refC = new Int16Array(N), fila = new Int32Array(N);
    let ini = 0, fim = 0;
    for (let i = 0; i < N; i++) if (fgOk[i]) { ref[i] = lum[i]; refC[i] = croma[i]; fila[fim++] = i; }
    const corte = limiarBorda / 4;                            // mesmo nível do relevo
    while (ini < fim) {
      const i = fila[ini++], x = i % W, r = ref[i], rc = refC[i];
      const tol = Math.max(10, 0.15 * (255 - r));
      for (const j of [x > 0 ? i - 1 : -1, x < W - 1 ? i + 1 : -1, i - W, i + W]) {
        if (j < 0 || j >= N || ref[j] >= 0 || sombra[j] || papelOk[j] || relevo[j] > corte) continue;
        if (Math.abs(lum[j] - r) > tol || Math.abs(croma[j] - rc) > 25) continue;
        ref[j] = r; refC[j] = rc; fgOk[j] = 1; fila[fim++] = j;
      }
    }
  }

  const rotulo = new Uint8Array(N);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    rotulo[i] = !dentro(x, y) ? 1 : fgOk[i] ? 2 : papelOk[i] || sombra[i] ? 1 : 0;
  }
  inundar(rotulo, relevo, W, H);

  const m = cv.Mat.zeros(H, W, cv.CV_8U);
  {
    const out = m.data;
    for (let y = b; y < H - b; y++) for (let x = b; x < W - b; x++)
      if (rotulo[y * W + x] === 2) out[y * W + x] = 255;
  }
  const k1 = elipse(3);
  cv.morphologyEx(m, m, cv.MORPH_OPEN, k1);
  k1.delete();

  // preenche furos internos (o EVA é cortado só pelo contorno externo)
  const conts = new cv.MatVector(), hier = new cv.Mat();
  cv.findContours(m, conts, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE);
  const cheia = cv.Mat.zeros(H, W, cv.CV_8U);
  cv.drawContours(cheia, conts, -1, new cv.Scalar(255), cv.FILLED);
  conts.delete(); hier.delete(); m.delete();

  // ---- imagem sem sombras: papel (com as sombras) vira branco, ferramentas ficam como estão ----
  const limpa = new cv.Mat(H, W, cv.CV_8UC4);
  {
    const ld = limpa.data, nd2 = norm.data, cd = cheia.data;
    for (let i = 0; i < N; i++) {
      const papelAqui = !cd[i];
      ld[4 * i]     = papelAqui ? 255 : nd2[3 * i];
      ld[4 * i + 1] = papelAqui ? 255 : nd2[3 * i + 1];
      ld[4 * i + 2] = papelAqui ? 255 : nd2[3 * i + 2];
      ld[4 * i + 3] = 255;
    }
  }
  norm.delete();
  return { mask: cheia, limpa };
}

// ---------------------------------------------------------------------------
// 3. folga, dedo, vetorização
// ---------------------------------------------------------------------------

/** Centro do recorte do dedo: na borda, no meio do lado comprido (eixo principal por momentos). */
function posicaoDedo(mask, pxmm) {
  const mo = cv.moments(mask, true);
  if (!mo.m00) return null;
  const cx = mo.m10 / mo.m00, cy = mo.m01 / mo.m00;
  const th = 0.5 * Math.atan2(2 * mo.mu11, mo.mu20 - mo.mu02);   // eixo comprido
  const W = mask.cols, H = mask.rows, d = mask.data, passo = 0.25 * pxmm;
  const dentro = (x, y) => {
    const xi = Math.round(x), yi = Math.round(y);
    return xi >= 0 && yi >= 0 && xi < W && yi < H && d[yi * W + xi] !== 0;
  };
  let melhor = null;
  for (const s of [1, -1]) {                          // perpendicular ao eixo, para os dois lados
    const dx = -Math.sin(th) * s, dy = Math.cos(th) * s;
    let x = cx, y = cy, entrou = dentro(x, y), n = 0;
    for (; n < 2000; n++) {
      const ok = dentro(x, y);
      if (ok) entrou = true;
      else if (entrou) break;
      x += dx * passo; y += dy * passo;
    }
    if (entrou && n < 2000 && (!melhor || n < melhor.n)) melhor = { n, p: [Math.round(x), Math.round(y)] };
  }
  return melhor && melhor.p;
}

/** Suaviza um contorno fechado (gaussiana ao longo do contorno). */
function suavizarFechado(pts, sigma) {
  const n = pts.length;
  if (sigma < 0.5 || n < 8) return pts.map(p => [...p]);
  const r = Math.min(Math.ceil(3 * sigma), Math.floor((n - 1) / 2));
  const w = [];
  let soma = 0;
  for (let k = -r; k <= r; k++) { const v = Math.exp(-(k * k) / (2 * sigma * sigma)); w.push(v); soma += v; }
  return pts.map((_, i) => {
    let x = 0, y = 0;
    for (let k = -r; k <= r; k++) {
      const p = pts[(i + k + n) % n], wk = w[k + r];
      x += p[0] * wk; y += p[1] * wk;
    }
    return [x / soma, y / soma];
  });
}

/** Douglas-Peucker para polígono fechado. */
function simplificarFechado(pts, tol) {
  const n = pts.length;
  if (n < 4) return pts;
  let j = 0, dmax = -1;
  for (let i = 1; i < n; i++) {
    const d = Math.hypot(pts[i][0] - pts[0][0], pts[i][1] - pts[0][1]);
    if (d > dmax) { dmax = d; j = i; }
  }
  const dp = (a) => {
    if (a.length < 3) return a;
    const [x1, y1] = a[0], [x2, y2] = a[a.length - 1];
    const dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy) || 1e-9;
    let im = 0, dm = -1;
    for (let i = 1; i < a.length - 1; i++) {
      const d = Math.abs((a[i][0] - x1) * dy - (a[i][1] - y1) * dx) / L;
      if (d > dm) { dm = d; im = i; }
    }
    if (dm <= tol) return [a[0], a[a.length - 1]];
    const e = dp(a.slice(0, im + 1)), f = dp(a.slice(im));
    return e.slice(0, -1).concat(f);
  };
  const A = dp(pts.slice(0, j + 1)), B = dp(pts.slice(j).concat([pts[0]]));
  return A.slice(0, -1).concat(B.slice(0, -1));
}

function extrairContornos(mask, pxmm, { folga, dedo, suavizar, minArea }) {
  // suavização da forma: tira pontas e entalhes menores que o raio escolhido
  if (suavizar > 0) {
    const k = elipse(2 * Math.round(suavizar * pxmm) + 1);
    cv.morphologyEx(mask, mask, cv.MORPH_CLOSE, k);
    cv.morphologyEx(mask, mask, cv.MORPH_OPEN, k);
    k.delete();
  }
  // folga exata: distância euclidiana até a ferramenta
  if (folga > 0) {
    const inv = new cv.Mat(), dist = new cv.Mat();
    cv.bitwise_not(mask, inv);
    cv.distanceTransform(inv, dist, cv.DIST_L2, 0);       // 0 = DIST_MASK_PRECISE
    cv.threshold(dist, dist, folga * pxmm, 255, cv.THRESH_BINARY_INV);
    dist.convertTo(mask, cv.CV_8U);
    inv.delete(); dist.delete();
  }
  const conts = new cv.MatVector(), hier = new cv.Mat();
  cv.findContours(mask, conts, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE);
  const saida = [];
  for (let i = 0; i < conts.size(); i++) {
    const c = conts.get(i);
    if (cv.contourArea(c) / (pxmm * pxmm) < minArea) { c.delete(); continue; }
    const indiv = cv.Mat.zeros(mask.rows, mask.cols, cv.CV_8U);
    const um = new cv.MatVector(); um.push_back(c);
    cv.drawContours(indiv, um, 0, new cv.Scalar(255), cv.FILLED);
    um.delete();
    if (dedo > 0) {
      const p = posicaoDedo(indiv, pxmm);
      if (p) cv.circle(indiv, new cv.Point(p[0], p[1]), Math.round((dedo * pxmm) / 2), new cv.Scalar(255), cv.FILLED);
    }
    const cmax = maiorContorno(indiv);
    // pontos no centro do pixel de borda -> suaviza a "escada" -> mm -> simplifica
    let pts = suavizarFechado(pontosDe(cmax), 0.45 * pxmm);
    pts = pts.map(([x, y]) => [(x + 0.5) / pxmm, (y + 0.5) / pxmm]);
    saida.push(simplificarFechado(pts, 0.06));
    [indiv, cmax, c].forEach(m => m.delete());
  }
  conts.delete(); hier.delete();
  return saida;
}

// ---------------------------------------------------------------------------
// API principal
// ---------------------------------------------------------------------------
/**
 * @param {HTMLCanvasElement|HTMLImageElement} fonte  foto já carregada
 * @returns {{folha:number[], imagem:string, avisos:string[], ferramentas:{pts:number[][],largura:number,altura:number}[]}}
 */
export function processar(fonte, { papel = "A4", folga = 1.5, dedo = 0, sensibilidade = 60,
                                   suavizar = 0.5, minArea = 150, margem = 3 } = {}) {
  const src = cv.imread(fonte);
  try {
    const cantos = acharFolha(src);
    if (!cantos) throw new Error("Não encontrei a folha. Use fundo escuro e deixe os 4 cantos visíveis.");
    const dims = PAPEIS[papel] || PAPEIS.A4;

    // resolução de trabalho = a da própria foto (entre 4 e 8 px/mm)
    const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    const ladoPx = Math.max(dist(cantos[0], cantos[1]), dist(cantos[1], cantos[2]),
                            dist(cantos[2], cantos[3]), dist(cantos[3], cantos[0]));
    const pxmm = Math.min(8, Math.max(4, Math.round(ladoPx / Math.max(...dims))));

    const avisos = [];
    const r1 = dist(cantos[0], cantos[1]) / dist(cantos[3], cantos[2]);
    const r2 = dist(cantos[0], cantos[3]) / dist(cantos[1], cantos[2]);
    if (Math.max(r1, 1 / r1, r2, 1 / r2) > 1.25)
      avisos.push("Foto bem inclinada: fotografe mais de cima para medidas mais precisas.");
    if (ladoPx / Math.max(...dims) < 4)
      avisos.push("A folha ficou pequena na foto: aproxime o celular (ou use zoom) para mais detalhe.");

    const { ret, folha } = retificar(src, cantos, dims, pxmm);
    const { mask, limpa } = mascaraFerramentas(ret, pxmm, margem, sensibilidade);
    const polis = extrairContornos(mask, pxmm, { folga, dedo, suavizar, minArea });
    mask.delete();

    // imagens reduzidas para a prévia: original retificada e sem sombras
    const k = 1000 / Math.max(ret.rows, ret.cols);
    const previa = (mat) => {
      const peq = new cv.Mat(), cnv = document.createElement("canvas");
      cv.resize(mat, peq, new cv.Size(0, 0), k, k, cv.INTER_AREA);
      cv.imshow(cnv, peq);
      peq.delete();
      return cnv.toDataURL("image/jpeg", 0.82);
    };
    const imagem = previa(ret), imagemLimpa = previa(limpa);
    ret.delete(); limpa.delete();
    if (!polis.length) throw new Error("Nenhuma ferramenta encontrada. Tente aumentar a sensibilidade.");

    const amplitude = (v) => Math.max(...v) - Math.min(...v);
    return {
      folha, avisos, imagem, imagemLimpa,
      ferramentas: polis.map(p => ({
        pts: p.map(([x, y]) => [+x.toFixed(3), +y.toFixed(3)]),
        largura: +amplitude(p.map(q => q[0])).toFixed(1),
        altura: +amplitude(p.map(q => q[1])).toFixed(1),
      })),
    };
  } finally {
    src.delete();
  }
}

// ---------------------------------------------------------------------------
// 4. exportação. Cores no padrão do K40 Whisperer: vermelho = corte, azul = gravação vetorial
// ---------------------------------------------------------------------------

/** DXF R12 em mm. Abre em K40 Whisperer, LightBurn, RDWorks, LaserCAD, Inkscape, AutoCAD... */
export function gerarDXF(polis, folha, incluirFolha = false) {
  const h = folha[1], L = [];
  const todos = polis.flat().concat(incluirFolha ? [[0, 0], folha] : []);
  const xs = todos.map(p => p[0]), ys = todos.map(p => h - p[1]);
  L.push("0", "SECTION", "2", "HEADER",
         "9", "$ACADVER", "1", "AC1009",
         "9", "$INSUNITS", "70", "4",                  // mm (lido por programas novos)
         "9", "$MEASUREMENT", "70", "1",               // métrico
         "9", "$EXTMIN", "10", Math.min(...xs).toFixed(3), "20", Math.min(...ys).toFixed(3), "30", "0.0",
         "9", "$EXTMAX", "10", Math.max(...xs).toFixed(3), "20", Math.max(...ys).toFixed(3), "30", "0.0",
         "0", "ENDSEC");
  L.push("0", "SECTION", "2", "TABLES", "0", "TABLE", "2", "LAYER", "70", "2",
         "0", "LAYER", "2", "CORTE", "70", "0", "62", "1", "6", "CONTINUOUS",
         "0", "LAYER", "2", "REFERENCIA", "70", "0", "62", "5", "6", "CONTINUOUS",
         "0", "ENDTAB", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES");
  const poli = (pts, camada, cor) => {
    L.push("0", "POLYLINE", "8", camada, "62", cor, "66", "1", "70", "1", "10", "0.0", "20", "0.0", "30", "0.0");
    for (const [x, y] of pts)
      L.push("0", "VERTEX", "8", camada, "62", cor, "10", x.toFixed(3), "20", (h - y).toFixed(3), "30", "0.0");
    L.push("0", "SEQEND", "8", camada);
  };
  polis.forEach(p => poli(p, "CORTE", "1"));
  if (incluirFolha) poli([[0, 0], [folha[0], 0], [folha[0], h], [0, h]], "REFERENCIA", "5");
  L.push("0", "ENDSEC", "0", "EOF");
  return L.join("\r\n") + "\r\n";
}

/** SVG em mm (formato nativo do K40 Whisperer). */
export function gerarSVG(polis, folha, incluirFolha = false) {
  const [w, h] = folha, f = v => +v.toFixed(3);
  const caminho = pts => "M" + pts.map(([x, y]) => `${f(x)},${f(y)}`).join("L") + "Z";
  const linhas = [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<svg xmlns="http://www.w3.org/2000/svg" width="${f(w)}mm" height="${f(h)}mm" viewBox="0 0 ${f(w)} ${f(h)}">`,
    `<g id="CORTE" fill="none" stroke="#FF0000" stroke-width="0.1">`,
    ...polis.map(p => `<path d="${caminho(p)}"/>`),
    `</g>`,
  ];
  if (incluirFolha)
    linhas.push(`<g id="REFERENCIA" fill="none" stroke="#0000FF" stroke-width="0.1">`,
                `<rect x="0" y="0" width="${f(w)}" height="${f(h)}"/>`, `</g>`);
  linhas.push(`</svg>`);
  return linhas.join("\n") + "\n";
}
