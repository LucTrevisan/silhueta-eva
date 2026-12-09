#!/usr/bin/env python3
"""
silhueta_eva.py — Foto de ferramentas sobre folha A4  ->  DXF para corte a laser em EVA

Como fotografar:
  1. Coloque a folha A4 (branca) sobre uma superfície ESCURA (mesa, tecido preto).
  2. Disponha as ferramentas sobre a folha, sem encostar na borda do papel.
  3. Fotografe de cima, o mais perpendicular possível, de longe e com zoom
     (menos distorção). Luz difusa, sem sombras fortes.
  4. Os 4 cantos da folha precisam aparecer inteiros na foto.

Uso:
  python silhueta_eva.py foto.jpg
  python silhueta_eva.py foto.jpg --folga 1.5 --dedo 25 --saida gaveta1.dxf

Saída:
  - arquivo .dxf (R12, unidades em mm) com uma polilinha fechada por ferramenta
    (camada CORTE) e, opcionalmente, o retângulo da folha (camada REFERENCIA)
  - arquivo _preview.png para conferir o resultado

Dependências:  pip install opencv-python numpy
"""

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

PAPEIS = {"A4": (210.0, 297.0), "A3": (297.0, 420.0), "CARTA": (215.9, 279.4)}


# ----------------------------------------------------------------------------
# 1. Localizar a folha e corrigir a perspectiva
# ----------------------------------------------------------------------------
def ordenar_cantos(pts):
    """Ordena 4 pontos: sup-esq, sup-dir, inf-dir, inf-esq."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def refinar_cantos(pts, cantos, tol):
    """Ajusta uma reta (mínimos quadrados totais) em cada borda do papel,
    usando só os pontos do contorno perto dela, e intersecta as retas.
    Dá cantos com precisão de subpixel e ignora ferramentas encostadas na borda."""
    retas = []
    for i in range(4):
        a, b = cantos[i], cantos[(i + 1) % 4]
        d = b - a
        L = np.linalg.norm(d)
        u = d / L
        n = np.array([-u[1], u[0]])
        rel = pts - a
        t = rel @ u / L
        sel = pts[(t > 0.08) & (t < 0.92) & (np.abs(rel @ n) < tol)]
        if len(sel) < 20:
            return cantos
        c = sel.mean(axis=0)
        w, v = np.linalg.eigh(np.cov((sel - c).T))
        retas.append((c, v[:, np.argmax(w)]))
    novos = []
    for i in range(4):
        (p1, d1), (p2, d2) = retas[i - 1], retas[i]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-9:
            return cantos
        s_, _ = np.linalg.solve(A, p2 - p1)
        novos.append(p1 + s_ * d1)
    novos = np.array(novos, np.float32)
    # segurança: se o refinamento andou demais, fica com o original
    if np.max(np.linalg.norm(novos - cantos, axis=1)) > 4 * tol:
        return cantos
    return novos


def achar_folha(img):
    """Retorna os 4 cantos da folha (maior quadrilátero claro da imagem)."""
    escala = min(1.0, 1600.0 / max(img.shape[:2]))
    peq = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    cinza = cv2.GaussianBlur(cv2.cvtColor(peq, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, bin_ = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # fecha os "buracos" que as ferramentas fazem dentro da folha
    bin_ = cv2.morphologyEx(bin_, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    conts, _ = cv2.findContours(bin_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not conts:
        return None
    maior = max(conts, key=cv2.contourArea)
    if cv2.contourArea(maior) < 0.05 * peq.shape[0] * peq.shape[1]:
        return None
    # usa o contorno convexo: ferramentas que encostam na borda não atrapalham
    casco = cv2.convexHull(maior)
    peri = cv2.arcLength(casco, True)
    for f in np.linspace(0.01, 0.08, 15):
        aprox = cv2.approxPolyDP(casco, f * peri, True)
        if len(aprox) == 4:
            cantos = ordenar_cantos(aprox)
            pts = maior.reshape(-1, 2).astype(np.float64)
            cantos = refinar_cantos(pts, cantos.astype(np.float64), tol=3.0)
            return (cantos / escala).astype(np.float32)
    return None


def retificar(img, cantos, papel_mm, px_mm):
    """Projeta a folha num retângulo de escala conhecida (px_mm pixels por mm)."""
    tl, tr, br, bl = cantos
    larg = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    alt = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    w_mm, h_mm = papel_mm
    if larg > alt:                       # folha deitada na foto
        w_mm, h_mm = max(papel_mm), min(papel_mm)
    else:
        w_mm, h_mm = min(papel_mm), max(papel_mm)
    W, H = int(round(w_mm * px_mm)), int(round(h_mm * px_mm))
    destino = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(cantos, destino)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC), (w_mm, h_mm)


# ----------------------------------------------------------------------------
# 2. Segmentar as ferramentas
# ----------------------------------------------------------------------------
def _elipse(d):
    d = max(1, int(round(d))) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def preencher(m):
    conts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cheia = np.zeros_like(m)
    cv2.drawContours(cheia, conts, -1, 255, cv2.FILLED)
    return cheia


def aplicar_guia(mask, guia):
    """Riscos do usuário: 1 = é papel/sombra (apaga), 2 = é ferramenta (inclui)."""
    m = mask.copy()
    m[guia == 1] = 0
    m[guia == 2] = 255
    return preencher(m)


def remover_sombras(ret, norm, saturado, cheia, px_mm, guia=None, usar_auto=True):
    """Separa ferramenta de sombra com watershed.

    A borda da ferramenta é nítida e a borda externa da sombra é suave.
    Semeamos 'ferramenta' no núcleo escuro de cada peça e 'papel' em tudo
    que não é candidato; o watershed inunda a região duvidosa (sombra) a
    partir das duas sementes e elas se encontram na borda mais forte,
    que é o contorno real da ferramenta.
    """
    n_comp, rotulos = cv2.connectedComponents(cheia)
    semente = np.zeros(cheia.shape, np.uint8)
    k_core = _elipse(1.5 * px_mm)
    k_fallback = _elipse(2 * px_mm)
    for i in range(1, n_comp):
        comp = rotulos == i
        vals = norm[comp]
        if vals.size < 50:
            continue
        # limiar de Otsu só dentro desta peça: separa o mais escuro (ferramenta)
        # do mais claro (sombra/penumbra)
        t, _ = cv2.threshold(vals.reshape(-1, 1).astype(np.uint8), 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        nucleo = (comp & ((norm < t) | saturado)).astype(np.uint8) * 255
        nucleo = cv2.erode(nucleo, k_core)
        if cv2.countNonZero(nucleo) < 0.10 * vals.size:
            # sem núcleo claro (ex.: peça cromada): mantém o comportamento antigo
            nucleo = cv2.erode(comp.astype(np.uint8) * 255, k_fallback)
        semente |= nucleo

    if guia is not None:
        # riscos de "ferramenta" fora dos candidatos ampliam a área de busca
        cheia = cheia.copy()
        cheia[cv2.dilate((guia == 2).astype(np.uint8), _elipse(3 * px_mm)) > 0] = 255
    if not usar_auto:
        semente = cv2.erode(cheia, k_fallback)
    marcadores = np.zeros(cheia.shape, np.int32)
    marcadores[cheia == 0] = 1          # papel
    marcadores[semente > 0] = 2         # ferramenta
    if guia is not None:
        marcadores[guia == 1] = 1       # riscos do usuário têm prioridade
        marcadores[guia == 2] = 2
    img = cv2.GaussianBlur(ret, (0, 0), 0.6 * px_mm / 5 + 0.4)
    cv2.watershed(img, marcadores)
    ferr = (marcadores == 2).astype(np.uint8) * 255
    borda = (marcadores == -1).astype(np.uint8) * 255
    ferr |= borda & cv2.dilate(ferr, _elipse(3))
    ferr = cv2.morphologyEx(ferr, cv2.MORPH_OPEN, _elipse(1.0 * px_mm))
    return preencher(ferr)


def cromaticidade(img):
    """Cor sem o brilho: (b, g, r) / (b + g + r). Uma sombra muda o brilho,
    mas quase não muda essa proporção."""
    f = img.astype(np.float32)
    soma = f.sum(axis=2, keepdims=True) + 1e-3
    return f / soma


def cor_do_fundo(ret, px_mm):
    """Cromaticidade mediana do papel e quanto ela se afasta do cinza."""
    m = int(8 * px_mm)
    c = cromaticidade(ret[m:-m:3, m:-m:3]).reshape(-1, 3)
    mediana = np.median(c, axis=0)
    return mediana, float(np.linalg.norm(mediana - 1 / 3))


def mascara_fundo_colorido(ret, px_mm, margem_mm, papel_croma, satur_papel, sensibilidade):
    """Chroma key: é papel (com ou sem sombra) o que tem a mesma cor do papel.
    Metal e cabos pretos não têm essa cor, mesmo dentro da sombra."""
    c = cromaticidade(ret)
    dist = np.linalg.norm(c - papel_croma, axis=2)
    brilho = ret.max(axis=2)
    # sensibilidade 60 (padrão) -> aceita até 45 % da "distância ao cinza" do papel
    tol = satur_papel * np.clip(0.45 + (60 - sensibilidade) / 300, 0.2, 0.7)
    fundo = (dist < tol) & (brilho > 22)
    m = (~fundo * 255).astype(np.uint8)
    b = int(margem_mm * px_mm)
    m[:b, :] = 0; m[-b:, :] = 0; m[:, :b] = 0; m[:, -b:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _elipse(1.0 * px_mm))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _elipse(1.5 * px_mm))
    return preencher(m)


def mascara_ferramentas(ret, px_mm, margem_mm, sensibilidade, sombras=True, guia=None):
    papel_croma, satur = cor_do_fundo(ret, px_mm)
    if satur > 0.12:                      # folha colorida detectada
        m = mascara_fundo_colorido(ret, px_mm, margem_mm, papel_croma, satur, sensibilidade)
        if guia is not None:
            m = aplicar_guia(m, guia)
        return m

    hsv = cv2.cvtColor(ret, cv2.COLOR_BGR2HSV)
    cinza = cv2.cvtColor(ret, cv2.COLOR_BGR2GRAY)

    # compensa iluminação desigual: divide pela "cor do papel" estimada.
    # O fechamento morfológico (máximo local) com janela de 80 mm apaga as
    # ferramentas e deixa só o papel; feito em baixa resolução por velocidade.
    peq = cv2.resize(cinza, None, fx=1 / px_mm, fy=1 / px_mm, interpolation=cv2.INTER_AREA)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))
    fundo = cv2.morphologyEx(peq, cv2.MORPH_CLOSE, k)
    fundo = cv2.GaussianBlur(fundo, (0, 0), 10)
    fundo = cv2.resize(fundo, (cinza.shape[1], cinza.shape[0]), interpolation=cv2.INTER_LINEAR)
    norm = cv2.divide(cinza, np.maximum(fundo, 1), scale=255)

    # escuro (metal, cabos pretos)  OU  saturado (cabos coloridos)
    limiar_v = 255 - sensibilidade
    escuro = norm < limiar_v
    saturado = (hsv[..., 1] > 70) & (hsv[..., 2] > 40)
    m = ((escuro | saturado) * 255).astype(np.uint8)

    # ignora a borda da folha (sombra/recorte imperfeito)
    b = int(margem_mm * px_mm)
    m[:b, :] = 0; m[-b:, :] = 0; m[:, :b] = 0; m[:, -b:] = 0

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(1.5 * px_mm) | 1,) * 2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)            # tira poeira
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(3 * px_mm) | 1,) * 2)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k2)          # junta reflexos

    # preenche furos internos (o EVA é vazado inteiro)
    cheia = preencher(m)
    if sombras or guia is not None:
        cheia = remover_sombras(ret, norm, saturado, cheia, px_mm, guia, usar_auto=sombras)
    return cheia


# ----------------------------------------------------------------------------
# 3. Folga, recorte para o dedo e vetorização
# ----------------------------------------------------------------------------
def adicionar_dedo(mask_ferr, cont, px_mm, diam_mm):
    """Círculo no meio do lado comprido da ferramenta, metade para fora."""
    (cx, cy), (w, h), ang = cv2.minAreaRect(cont)
    # direção perpendicular ao eixo mais longo
    a = math.radians(ang + (90 if w > h else 0))
    dx, dy = math.cos(a), math.sin(a)
    # anda a partir do centro até sair da ferramenta
    x, y = cx, cy
    H, W = mask_ferr.shape
    passo = 0.5 * px_mm
    for _ in range(int(400 * px_mm)):
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < W and 0 <= yi < H) or mask_ferr[yi, xi] == 0:
            break
        x += dx * passo; y += dy * passo
    return int(round(x)), int(round(y)), int(round(diam_mm * px_mm / 2))


def suavizar_pontos(pts, sigma_px):
    """Média gaussiana circular ao longo do contorno (tira o serrilhado)."""
    n = len(pts)
    if sigma_px < 0.5 or n < 10:
        return pts.astype(np.float32)
    r = min(int(3 * sigma_px), n // 2 - 1)
    x = np.arange(-r, r + 1)
    k = np.exp(-x**2 / (2 * sigma_px**2))
    k /= k.sum()
    ext = np.concatenate([pts[-r:], pts, pts[:r]]).astype(np.float64)
    sx = np.convolve(ext[:, 0], k, mode="valid")
    sy = np.convolve(ext[:, 1], k, mode="valid")
    return np.stack([sx, sy], axis=1).astype(np.float32)


def extrair_contornos(mask, px_mm, folga_mm, min_area_mm2, dedo_mm, suavizar_mm=1.0):
    # aplica a folga na máscara inteira: partes da mesma ferramenta que se
    # tocam (cabo + haste) viram uma peça só
    if folga_mm > 0:
        r = int(round(folga_mm * px_mm))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        mask = cv2.dilate(mask, k)
    conts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    conts = [c for c in conts if cv2.contourArea(c) / px_mm**2 >= min_area_mm2]

    saida = []
    for c in conts:
        indiv = np.zeros_like(mask)
        cv2.drawContours(indiv, [c], -1, 255, cv2.FILLED)
        if dedo_mm > 0:
            x, y, r = adicionar_dedo(indiv, c, px_mm, dedo_mm)
            cv2.circle(indiv, (x, y), r, 255, cv2.FILLED)
        if suavizar_mm > 0:
            # fechamento: preenche dentes e reentrâncias estreitas (o encaixe
            # só fica mais folgado ali, nunca mais apertado)
            indiv = cv2.morphologyEx(indiv, cv2.MORPH_CLOSE, _elipse(2 * suavizar_mm * px_mm + 1))
        cs, _ = cv2.findContours(indiv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cmax = max(cs, key=cv2.contourArea).reshape(-1, 2)
        lisa = suavizar_pontos(cmax, 0.4 * suavizar_mm * px_mm)
        # simplifica com tolerância de 0,1 mm
        aprox = cv2.approxPolyDP(lisa.reshape(-1, 1, 2), 0.1 * px_mm, True).reshape(-1, 2)
        saida.append(aprox.astype(np.float64) / px_mm)     # em mm
    return saida


# ----------------------------------------------------------------------------
# 4. Gravar DXF R12 (sem dependências; abre em LightBurn, RDWorks, LaserCAD,
#    Inkscape, LibreCAD, AutoCAD, SolidWorks...)
# ----------------------------------------------------------------------------
def dxf_texto(polis_mm, folha_mm, incluir_folha=True):
    h_mm = folha_mm[1]
    L = []
    add = L.extend
    add(["0", "SECTION", "2", "HEADER",
         "9", "$ACADVER", "1", "AC1009",
         "9", "$INSUNITS", "70", "4",          # 4 = milímetros
         "9", "$MEASUREMENT", "70", "1",
         "0", "ENDSEC"])
    add(["0", "SECTION", "2", "TABLES",
         "0", "TABLE", "2", "LAYER", "70", "2",
         "0", "LAYER", "2", "CORTE", "70", "0", "62", "1", "6", "CONTINUOUS",
         "0", "LAYER", "2", "REFERENCIA", "70", "0", "62", "5", "6", "CONTINUOUS",
         "0", "ENDTAB", "0", "ENDSEC"])
    add(["0", "SECTION", "2", "ENTITIES"])

    def poli(pts, camada):
        add(["0", "POLYLINE", "8", camada, "66", "1", "70", "1",
             "10", "0.0", "20", "0.0", "30", "0.0"])
        for x, y in pts:
            add(["0", "VERTEX", "8", camada,
                 "10", f"{x:.3f}", "20", f"{h_mm - y:.3f}", "30", "0.0"])  # Y para cima
        add(["0", "SEQEND", "8", camada])

    for p in polis_mm:
        poli(p, "CORTE")
    if incluir_folha:
        w, h = folha_mm
        poli([(0, 0), (w, 0), (w, h), (0, h)], "REFERENCIA")
    add(["0", "ENDSEC", "0", "EOF"])
    return "\n".join(L) + "\n"


def gravar_dxf(caminho, polis_mm, folha_mm, incluir_folha=True):
    Path(caminho).write_text(dxf_texto(polis_mm, folha_mm, incluir_folha), encoding="ascii")


# ----------------------------------------------------------------------------
# Função principal reutilizável (usada pela linha de comando e pelo app web)
# ----------------------------------------------------------------------------
def processar(img, papel="A4", folga=1.5, dedo=0, sensibilidade=60,
              min_area=150, margem=4, resolucao=5, sombras=True, suavizar=1.0, guia=None):
    """Retorna (imagem_retificada, (largura_mm, altura_mm), [polilinhas em mm])."""
    cantos = achar_folha(img)
    if cantos is None:
        raise ValueError("Não encontrei a folha. Use fundo escuro e deixe os 4 cantos visíveis.")
    ret, folha_mm = retificar(img, cantos, PAPEIS[papel], resolucao)
    mask = mascara_ferramentas(ret, resolucao, margem, sensibilidade, sombras, guia)
    polis = extrair_contornos(mask, resolucao, folga, min_area, dedo, suavizar)
    if not polis:
        raise ValueError("Nenhuma ferramenta encontrada. Tente aumentar a sensibilidade.")
    return ret, folha_mm, polis


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Foto de ferramentas sobre A4 -> DXF para EVA")
    ap.add_argument("foto")
    ap.add_argument("--saida", help="arquivo .dxf (padrão: mesmo nome da foto)")
    ap.add_argument("--papel", default="A4", choices=PAPEIS.keys())
    ap.add_argument("--folga", type=float, default=1.5, help="folga em mm ao redor (padrão 1,5)")
    ap.add_argument("--dedo", type=float, default=0, help="diâmetro do recorte p/ dedo em mm (0 = sem)")
    ap.add_argument("--min-area", type=float, default=150, help="ignora manchas menores que isso (mm²)")
    ap.add_argument("--margem", type=float, default=4, help="ignora esta faixa na borda da folha (mm)")
    ap.add_argument("--sensibilidade", type=int, default=60,
                    help="0-255: maior = pega objetos mais claros (padrão 60)")
    ap.add_argument("--resolucao", type=float, default=5, help="pixels por mm (padrão 5)")
    ap.add_argument("--sem-folha", action="store_true", help="não desenha o retângulo da folha no DXF")
    ap.add_argument("--suavizar", type=float, default=1.0,
                    help="suavização do contorno em mm (0 = desliga, padrão 1)")
    ap.add_argument("--manter-sombras", action="store_true",
                    help="desliga a remoção de sombras (comportamento antigo)")
    a = ap.parse_args()

    img = cv2.imread(a.foto)
    if img is None:
        sys.exit(f"Não consegui abrir {a.foto}")

    try:
        ret, folha_mm, polis = processar(img, a.papel, a.folga, a.dedo, a.sensibilidade,
                                         a.min_area, a.margem, a.resolucao,
                                         sombras=not a.manter_sombras, suavizar=a.suavizar)
    except ValueError as e:
        sys.exit(str(e))

    saida = Path(a.saida) if a.saida else Path(a.foto).with_suffix(".dxf")
    gravar_dxf(saida, polis, folha_mm, not a.sem_folha)

    # preview para conferência
    prev = ret.copy()
    for p in polis:
        cv2.polylines(prev, [np.round(p * a.resolucao).astype(np.int32)], True, (0, 0, 255), 3)
    prev_path = saida.with_name(saida.stem + "_preview.png")
    cv2.imwrite(str(prev_path), prev)

    print(f"Folha {a.papel}: {folha_mm[0]:.0f} x {folha_mm[1]:.0f} mm")
    print(f"{len(polis)} ferramenta(s) encontradas:")
    for i, p in enumerate(polis, 1):
        w, h = np.ptp(p[:, 0]), np.ptp(p[:, 1])
        print(f"  {i}: {w:6.1f} x {h:6.1f} mm (com folga de {a.folga} mm)")
    print(f"DXF:     {saida}")
    print(f"Preview: {prev_path}")


if __name__ == "__main__":
    main()
