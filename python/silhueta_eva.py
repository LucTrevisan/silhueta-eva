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


def achar_folha(img):
    """Retorna os 4 cantos da folha (maior quadrilátero claro da imagem)."""
    escala = 1000.0 / max(img.shape[:2])
    peq = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    cinza = cv2.GaussianBlur(cv2.cvtColor(peq, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, bin_ = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # fecha os "buracos" que as ferramentas fazem dentro da folha
    bin_ = cv2.morphologyEx(bin_, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    conts, _ = cv2.findContours(bin_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
            return ordenar_cantos(aprox / escala)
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
def mascara_ferramentas(ret, px_mm, margem_mm, sensibilidade):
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
    conts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cheia = np.zeros_like(m)
    cv2.drawContours(cheia, conts, -1, 255, cv2.FILLED)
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


def extrair_contornos(mask, px_mm, folga_mm, min_area_mm2, dedo_mm):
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
        cs, _ = cv2.findContours(indiv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cmax = max(cs, key=cv2.contourArea)
        # simplifica com tolerância de 0,15 mm
        aprox = cv2.approxPolyDP(cmax, 0.15 * px_mm, True).reshape(-1, 2)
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
              min_area=150, margem=4, resolucao=5):
    """Retorna (imagem_retificada, (largura_mm, altura_mm), [polilinhas em mm])."""
    cantos = achar_folha(img)
    if cantos is None:
        raise ValueError("Não encontrei a folha. Use fundo escuro e deixe os 4 cantos visíveis.")
    ret, folha_mm = retificar(img, cantos, PAPEIS[papel], resolucao)
    mask = mascara_ferramentas(ret, resolucao, margem, sensibilidade)
    polis = extrair_contornos(mask, resolucao, folga, min_area, dedo)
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
    a = ap.parse_args()

    img = cv2.imread(a.foto)
    if img is None:
        sys.exit(f"Não consegui abrir {a.foto}")

    try:
        ret, folha_mm, polis = processar(img, a.papel, a.folga, a.dedo, a.sensibilidade,
                                         a.min_area, a.margem, a.resolucao)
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
