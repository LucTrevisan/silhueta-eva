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
5. Toque nas silhuetas para incluir ou excluir cada uma, escolha **DXF** ou **SVG** e toque em **Baixar**.

A folha A4 serve de régua: como as medidas dela são conhecidas (210 × 297 mm), o app corrige a
perspectiva da foto e calcula a escala sozinho.

## Arquivo de corte (DXF ou SVG)

- Medidas em **mm**, tamanho real. Contornos suavizados e simplificados (tolerância 0,06 mm).
- **Vermelho = corte** (camada `CORTE`), **azul = referência** (contorno da folha, opcional).
  É o padrão de cores do **K40 Whisperer**: use *Vector Cut*.
- DXF R12 (abre no K40 Whisperer, LightBurn, RDWorks, LaserCAD, Inkscape e AutoCAD) ou SVG
  (formato nativo do K40 Whisperer).

## Remoção de sombras

A prévia mostra a foto **com as sombras removidas**; dá para alternar para a original.

| Etapa | Técnica |
|---|---|
| Achar a folha | Otsu → maior contorno → 4 cantos; cada lado refinado por ajuste de reta (subpixel) |
| Corrigir perspectiva | `getPerspectiveTransform` + `warpPerspective` (4–8 px/mm, conforme a foto) |
| Corrigir a luz | superfície quadrática ajustada ao papel, por canal de cor → papel branco uniforme |
| Sementes de ferramenta | lado escuro de bordas **nítidas** com papel limpo do outro lado; pixels muito escuros ou coloridos; crescem pelo interior uniforme da peça |
| Sementes de sombra | rampas **suaves** que descem a partir do papel limpo |
| Separar | watershed (inundação de Meyer) no relevo do gradiente de cor: a fronteira cai na borda nítida da ferramenta |
| Folga | transformada de distância (offset euclidiano exato) |
| Recorte para o dedo | eixo principal (momentos) → círculo no meio do lado comprido |
| Vetorizar | contorno suavizado (gaussiana) + Douglas-Peucker |

**Dica de foto:** luz difusa (teto, dia nublado) ou duas luminárias de lados opostos. Para
zero sombra, folha sobre uma mesa de luz ou tablet com a tela branca.

## Estrutura

```
index.html          interface (celular)
js/silhueta.js      processamento de imagem + geração do DXF
lib/opencv.js       OpenCV.js 4.11 (Apache 2.0)
img/senai.png       logo SENAI-SP
python/             versão Python (algoritmo independente do app web)
  silhueta_eva.py   linha de comando: python silhueta_eva.py foto.jpg --dedo 25
  app.py            versão servidor (Flask) para rodar na rede local
exemplo/            fotos de teste (com sombra, alicate, folha verde)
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
