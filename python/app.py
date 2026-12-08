#!/usr/bin/env python3
"""
Silhueta EVA — app web
Rode num PC da rede e abra no celular (mesma rede Wi-Fi):

    pip install -r requirements.txt
    python app.py

O terminal mostra o endereço (ex.: http://192.168.0.15:5000).
"""

import base64
import socket

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

import silhueta_eva as se

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024   # fotos de até 25 MB


def num(nome, padrao, minimo, maximo):
    try:
        v = float(request.form.get(nome, padrao))
    except ValueError:
        v = padrao
    return min(max(v, minimo), maximo)


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.post("/api/processar")
def api_processar():
    arq = request.files.get("foto")
    if not arq:
        return jsonify(erro="Nenhuma foto enviada."), 400
    dados = np.frombuffer(arq.read(), np.uint8)
    img = cv2.imdecode(dados, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(erro="Não consegui ler a imagem."), 400

    papel = request.form.get("papel", "A4")
    if papel not in se.PAPEIS:
        papel = "A4"
    try:
        ret, folha_mm, polis = se.processar(
            img, papel=papel,
            folga=num("folga", 1.5, 0, 10),
            dedo=num("dedo", 0, 0, 60),
            sensibilidade=int(num("sensibilidade", 60, 5, 200)),
            min_area=num("min_area", 150, 10, 5000),
            sombras=request.form.get("sombras", "1") != "0",
            suavizar=num("suavizar", 1.0, 0, 5),
        )
    except ValueError as e:
        return jsonify(erro=str(e)), 422

    # imagem retificada (reduzida) para mostrar por baixo dos contornos
    escala = 1000 / max(ret.shape[:2])
    peq = cv2.resize(ret, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", peq, [cv2.IMWRITE_JPEG_QUALITY, 80])

    ferramentas = []
    for p in polis:
        ferramentas.append({
            "pts": np.round(p, 2).tolist(),                  # mm, y para baixo
            "largura": round(float(np.ptp(p[:, 0])), 1),
            "altura": round(float(np.ptp(p[:, 1])), 1),
        })
    return jsonify(
        folha=[folha_mm[0], folha_mm[1]],
        imagem="data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode(),
        ferramentas=ferramentas,
    )


@app.post("/api/dxf")
def api_dxf():
    d = request.get_json(force=True, silent=True) or {}
    try:
        folha = [float(d["folha"][0]), float(d["folha"][1])]
        polis = [np.array(p, dtype=float).reshape(-1, 2) for p in d.get("polis", [])]
    except (KeyError, TypeError, ValueError):
        return jsonify(erro="Dados inválidos."), 400
    if not polis:
        return jsonify(erro="Nenhuma ferramenta selecionada."), 400
    nome = "".join(c for c in str(d.get("nome", "gaveta")) if c.isalnum() or c in "-_ ") or "gaveta"
    texto = se.dxf_texto(polis, folha, bool(d.get("incluir_folha", True)))
    return Response(texto, mimetype="application/dxf",
                    headers={"Content-Disposition": f'attachment; filename="{nome}.dxf"'})


def ip_local():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    porta = 5000
    url = f"http://{ip_local()}:{porta}"
    print("\n  Silhueta EVA rodando!")
    print(f"  Abra no celular (mesma rede Wi-Fi):  {url}\n")
    try:                                   # QR code no terminal, se disponível
        import qrcode
        q = qrcode.QRCode(border=1)
        q.add_data(url)
        q.print_ascii(invert=True)
    except ImportError:
        print("  (dica: pip install qrcode  para mostrar um QR code aqui)\n")
    app.run(host="0.0.0.0", port=porta)
