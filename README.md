# Silhueta EVA

Gera silhuetas de ferramentas para cortar **EVA de gaveta na máquina laser**:
tire uma foto das ferramentas sobre uma folha A4 e baixe um **DXF** em escala real,
já com folga e recorte para o dedo.

O processamento roda **no navegador do celular** (OpenCV.js). Não precisa de servidor
e a foto não sai do aparelho.

## Como usar

1. Coloque uma folha **A4 branca** sobre uma superfície **escura**.
2. Disponha as ferramentas sobre a folha, sem encostar na borda.
3. Abra o site no celular e toque em **Tirar foto**. Fotografe de cima, com os 4 cantos da folha visíveis.
4. Ajuste a **folga** (padrão de 1,5 mm), o **recorte para o dedo** e, se precisar, a **sensibilidade**.
5. Toque nas silhuetas para incluir ou excluir cada uma, e depois em **Baixar DXF**.

A folha A4 serve de régua: como as medidas dela são conhecidas (210 × 297 mm), o app corrige a
perspectiva da foto e calcula a escala sozinho.

## O DXF

- Versão R12, unidades em **mm**. Abre no LightBurn, RDWorks, LaserCAD, Inkscape e AutoCAD.
- Camada `CORTE`: uma polilinha fechada por ferramenta.
- Camada `REFERENCIA`: retângulo da folha (opcional).

## Como funciona

| Etapa | OpenCV |
|---|---|
| Achar a folha | limiarização de Otsu → maior contorno → `convexHull` + `approxPolyDP` (4 cantos) |
| Corrigir perspectiva | `getPerspectiveTransform` + `warpPerspective` (5 px/mm) |
| Separar ferramentas | compensação de iluminação (fechamento morfológico) + pixels escuros **ou** saturados |
| Folga | `dilate` com elemento circular |
| Recorte para o dedo | `minAreaRect` → círculo no meio do lado comprido |
| Vetorizar | `findContours` + `approxPolyDP` (tolerância de 0,15 mm) |

## Estrutura

```
index.html          interface (celular)
js/silhueta.js      processamento de imagem + geração do DXF
lib/opencv.js       OpenCV.js 4.11 (Apache 2.0)
img/senai.png       logo SENAI-SP
python/             mesma lógica em Python
  silhueta_eva.py   linha de comando: python silhueta_eva.py foto.jpg --dedo 25
  app.py            versão servidor (Flask) para rodar na rede local
exemplo/            foto de teste
```

### Versão Python

```
cd python
pip install -r requirements.txt
python silhueta_eva.py ../exemplo/foto_exemplo.jpg --folga 1.5 --dedo 25
# ou, para servir na rede local:
python app.py
```

## Publicar no GitHub Pages

Em **Settings → Pages → Build and deployment**, selecione *Deploy from a branch*,
branch `main`, pasta `/ (root)`. O site fica em `https://luctrevisan.github.io/silhueta-eva/`.

---
SENAI São Carlos
