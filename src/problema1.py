from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


def imfillhole(img):
    """
    Rellena los huecos de una imagen binaria. Versión con cv2.floodFill de la
    cátedra (U6, PI_U6_Morfologico_p2_Reconstruccion.py, imfillhole_v2).

    Recibe:
        img (np.ndarray): Imagen binaria (0 / 255). El píxel (0, 0) debe ser fondo.

    Devuelve:
        np.ndarray: Imagen binaria con los huecos rellenos.
    """
    img_flood_fill = img.copy().astype("uint8")
    h, w = img.shape[:2]
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(img_flood_fill, mask, (0, 0), 255)       # Inundo el fondo desde la esquina
    img_flood_fill_inv = cv2.bitwise_not(img_flood_fill)   # Quedan solo los huecos
    return img | img_flood_fill_inv


# =====================================================================
# 1. CARGA DE IMAGEN
# =====================================================================

# Ruta armada desde la ubicación del script: funciona desde cualquier carpeta.
ruta = Path(__file__).parent.parent / "images" / "monedas.jpg"

imagen = cv2.imread(str(ruta))

if imagen is None:
    raise FileNotFoundError(f"No se pudo cargar la imagen {ruta}")


# OpenCV trabaja en BGR, Matplotlib utiliza RGB
imagen_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)

alto, ancho = imagen.shape[:2]

print("Dimensiones:", ancho, "x", alto)

# Factor de escala: los tamaños de kernel y las áreas de este script están
# expresados para un ancho de referencia de 2576 px. Se multiplican por 'esc'
# (o por esc**2 en el caso de áreas) para llevarlos a la resolución real de la
# imagen (monedas.jpg mide 3871 px de ancho -> esc ≈ 1.5).
ANCHO_REFERENCIA = 2576
esc = ancho / ANCHO_REFERENCIA


def impar(k):
    """Tamaño de kernel escalado, siempre impar y >= 3."""
    return max(3, int(k * esc) | 1)


plt.figure(figsize=(12, 7))
plt.imshow(imagen_rgb)
plt.title("Imagen original")
plt.axis("off")
plt.show()


# =====================================================================
# 2. ESCALA DE GRISES Y ESPACIO HSV
# =====================================================================

gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV)

H_canal = hsv[:, :, 0]
S_canal = hsv[:, :, 1]
V_canal = hsv[:, :, 2]

plt.figure(figsize=(12, 7))
plt.imshow(gris, cmap="gray")
plt.title("Imagen en escala de grises")
plt.axis("off")
plt.show()


# =====================================================================
# 3. HISTOGRAMA
# =====================================================================

histograma, _ = np.histogram(gris.flatten(), 256, [0, 256])   # Como en U4 (Ruido)

plt.figure(figsize=(10, 5))
plt.plot(histograma)
plt.title("Histograma de intensidades")
plt.xlabel("Intensidad")
plt.ylabel("Cantidad de píxeles")
plt.grid()
plt.show()


# =====================================================================
# 4. ESTIMACIÓN DEL FONDO (intensidad no uniforme)
# =====================================================================
# Mediana de gran tamaño sobre la imagen reducida: los objetos (más chicos
# que la ventana) desaparecen y queda solamente el fondo.

chica = cv2.resize(gris, None, fx=0.25, fy=0.25)
fondo = cv2.resize(
    cv2.medianBlur(chica, impar(101)),
    (ancho, alto)
)

fig, ax = plt.subplots(1, 3, figsize=(16, 6))

ax[0].imshow(gris, cmap="gray")
ax[0].set_title("Original")

ax[1].imshow(fondo, cmap="gray")
ax[1].set_title("Fondo estimado")

ax[2].imshow(cv2.absdiff(gris, fondo), cmap="gray")
ax[2].set_title("|Original - Fondo|")

for a in ax:
    a.axis("off")

plt.tight_layout()
plt.show()


# =====================================================================
# 5. DETECCIÓN DE DADOS (primero)
# =====================================================================
# Los puntos de la cara superior de un dado son manchas negras rodeadas de
# blanco. Las monedas no tienen ese patrón: el entorno de sus zonas oscuras
# es gris. Los puntos de las caras laterales están en sombra y por eso
# no tienen anillo blanco: solo se cuentan los de la cara superior.

UMBRAL_NEGRO = 60          # V < 60 -> píxel negro
UMBRAL_ANILLO_BLANCO = 185  # V medio del entorno del punto

oscuro = (V_canal < UMBRAL_NEGRO).astype(np.uint8) * 255
oscuro = cv2.morphologyEx(
    oscuro,
    cv2.MORPH_OPEN,
    np.ones((3, 3), np.uint8)
)

cont_oscuros, _ = cv2.findContours(
    oscuro,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

puntos = []   # (cx, cy, contorno)

for c in cont_oscuros:

    area = cv2.contourArea(c)

    if not (200 * esc ** 2 < area < 4000 * esc ** 2):
        continue

    mk = np.zeros((alto, ancho), np.uint8)
    cv2.drawContours(mk, [c], -1, 255, cv2.FILLED)

    # Anillo alrededor de la mancha
    anillo = (
        cv2.dilate(mk, np.ones((impar(31),) * 2, np.uint8))
        - cv2.dilate(mk, np.ones((impar(11),) * 2, np.uint8))
    )

    if V_canal[anillo > 0].mean() > UMBRAL_ANILLO_BLANCO:
        M = cv2.moments(c)
        puntos.append((M["m10"] / M["m00"], M["m01"] / M["m00"], c))

print("Puntos de dado detectados:", len(puntos))

# Región blanca de cada dado (blanco RELATIVO al fondo local, para que el
# fondo claro del lado derecho no se confunda con el dado)
mask_puntos = np.zeros((alto, ancho), np.uint8)
for _, _, c in puntos:
    cv2.drawContours(mask_puntos, [c], -1, 255, cv2.FILLED)

blanco = (
    ((gris.astype(np.int16) - fondo.astype(np.int16) > 35) & (S_canal < 60))
    .astype(np.uint8) * 255
) | mask_puntos

blanco = cv2.morphologyEx(
    blanco,
    cv2.MORPH_CLOSE,
    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (impar(25),) * 2)
)

blanco = cv2.morphologyEx(
    blanco,
    cv2.MORPH_OPEN,
    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (impar(15),) * 2)
)

n_comp, etiquetas, estadisticas, _ = cv2.connectedComponentsWithStats(blanco)

dados = []
resultados_dados = []
mascara_dados = np.zeros((alto, ancho), np.uint8)

for i in range(1, n_comp):

    region = etiquetas == i
    area_region = estadisticas[i, cv2.CC_STAT_AREA]

    # Puntos de dado que caen dentro de esta región blanca
    pts = [
        (x, y) for x, y, _ in puntos
        if region[int(y), int(x)]
    ]

    if len(pts) >= 1 and area_region > 3000 * esc ** 2:

        m = imfillhole(region.astype(np.uint8) * 255)
        mascara_dados |= m

        cs, _ = cv2.findContours(
            m,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        c = max(cs, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)

        dados.append({
            "contorno": c,
            "area": cv2.contourArea(c),
            "perimetro": cv2.arcLength(c, True),
            "circularidad": 0.0,
            "x": x, "y": y, "w": w, "h": h,
            "aspecto": w / h,
            "tipo": "Dado",
            "centros": pts,
            "valor": len(pts)
        })

        resultados_dados.append(len(pts))

print("Dados detectados:", len(dados))
print("Valores de la cara superior:", resultados_dados)

plt.figure(figsize=(12, 7))
plt.imshow(mascara_dados, cmap="gray")
plt.title("Máscara de dados")
plt.axis("off")
plt.show()

# Se retiran los dados (dilatados, para eliminar también su sombra)
mascara_dados_dil = cv2.dilate(
    mascara_dados,
    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (impar(61),) * 2)
)


# =====================================================================
# 6. SEGMENTACIÓN DE MONEDAS (sin los dados)
# =====================================================================
# Ninguna cue sola alcanza:
#   - diferencia con el fondo: falla en monedas de intensidad similar al fondo
#   - gradiente (bordes):      falla en monedas doradas lisas
#   - saturación:              solo detecta las monedas doradas
# Se combinan las tres.

# Cue 1: diferencia respecto al fondo
dif = cv2.absdiff(
    cv2.GaussianBlur(gris, (impar(7),) * 2, 0),
    fondo
)
_, cue_fondo = cv2.threshold(dif, 25, 255, cv2.THRESH_BINARY)

# Cue 2: magnitud del gradiente + Otsu
suave = cv2.GaussianBlur(gris, (impar(5),) * 2, 0)
gx = cv2.Sobel(suave, cv2.CV_32F, 1, 0)
gy = cv2.Sobel(suave, cv2.CV_32F, 0, 1)
mag = np.sqrt(gx**2 + gy**2)                     # Magnitud exacta del gradiente (U3)
mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
umbral_otsu, cue_bordes = cv2.threshold(
    mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# Cue 3: saturación (monedas doradas)
_, cue_color = cv2.threshold(
    cv2.GaussianBlur(S_canal, (impar(7),) * 2, 0),
    60, 255, cv2.THRESH_BINARY
)

print("Umbral Otsu (gradiente):", umbral_otsu)

fig, ax = plt.subplots(1, 3, figsize=(16, 6))

ax[0].imshow(cue_fondo, cmap="gray")
ax[0].set_title("Cue 1: diferencia con fondo")

ax[1].imshow(cue_bordes, cmap="gray")
ax[1].set_title("Cue 2: bordes (gradiente + Otsu)")

ax[2].imshow(cue_color, cmap="gray")
ax[2].set_title("Cue 3: saturación")

for a in ax:
    a.axis("off")

plt.tight_layout()
plt.show()

# Unión de cues y eliminación de los dados
mascara = cue_fondo | cue_bordes | cue_color
mascara[mascara_dados_dil > 0] = 0

# Cierre: une los bordes de cada moneda
mascara = cv2.morphologyEx(
    mascara,
    cv2.MORPH_CLOSE,
    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (impar(21),) * 2)
)

# Relleno de huecos (interior de las monedas)
mascara_rellena = imfillhole(mascara)

# Apertura fuerte: elimina ruido y restos finos de sombra
mascara_rellena = cv2.morphologyEx(
    mascara_rellena,
    cv2.MORPH_OPEN,
    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (impar(41),) * 2)
)

plt.figure(figsize=(12, 7))
plt.imshow(mascara_rellena, cmap="gray")
plt.title("Máscara de monedas (sin dados)")
plt.axis("off")
plt.show()


# =====================================================================
# 7. DETECCIÓN DE CONTORNOS DE MONEDAS
# =====================================================================

contornos_monedas, _ = cv2.findContours(
    mascara_rellena,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

AREA_MINIMA = 8000 * esc ** 2
UMBRAL_CIRCULARIDAD = 0.80   # filtro de seguridad contra restos de sombra

monedas = []

for contorno in contornos_monedas:

    area = cv2.contourArea(contorno)

    if area < AREA_MINIMA:
        continue

    perimetro = cv2.arcLength(contorno, True)

    if perimetro == 0:
        continue

    circularidad = (4 * np.pi * area) / (perimetro ** 2)

    if circularidad < UMBRAL_CIRCULARIDAD:
        print(
            f"Descartado (circularidad {circularidad:.2f}, "
            f"area {area:.0f})"
        )
        continue

    x, y, w, h = cv2.boundingRect(contorno)

    monedas.append({
        "contorno": contorno,
        "area": area,
        "perimetro": perimetro,
        "circularidad": circularidad,
        "x": x, "y": y, "w": w, "h": h,
        "aspecto": w / h,
        "tipo": "Moneda"
    })

objetos = monedas + dados

print("Monedas detectadas:", len(monedas))
print("Dados detectados:", len(dados))
print("Objetos detectados:", len(objetos))


# Visualización de la segmentación

imagen_clasificada = imagen_rgb.copy()

for objeto in monedas:

    cv2.drawContours(
        imagen_clasificada, [objeto["contorno"]], -1, (0, 255, 0), 3
    )

    # cv2.putText no aparece en el código de la cátedra: se usa solo para rotular
    # los objetos en las figuras de resultados (no interviene en el procesamiento).
    cv2.putText(
        imagen_clasificada,
        "Moneda",
        (objeto["x"], objeto["y"] - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

for objeto in dados:

    cv2.drawContours(
        imagen_clasificada, [objeto["contorno"]], -1, (255, 0, 0), 3
    )

    cv2.putText(
        imagen_clasificada,
        "Dado",
        (objeto["x"], objeto["y"] - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

plt.figure(figsize=(14, 8))
plt.imshow(imagen_clasificada)
plt.title("Segmentación: monedas (verde) y dados (azul)")
plt.axis("off")
plt.show()


# =====================================================================
# 8. CLASIFICACIÓN DE MONEDAS
# =====================================================================
# Todas las monedas son circulares (rho ≈ 0.88-0.90), así que la forma no
# sirve para distinguirlas: lo que cambia es el TAMAÑO. Se clasifica con
# umbrales de área, igual que AREA_TH en clasifico_celulas.py (cátedra):
#   10 centavos (plateada, chica)    ->  área < A_10C_1P
#   1 peso      (bimetálica)         ->  A_10C_1P <= área < A_1P_50C
#   50 centavos (dorada, grande)     ->  área >= A_1P_50C
# Los umbrales están puestos en el medio de los saltos que se ven en el
# gráfico de áreas ordenadas (ver figura). Como son áreas, escalan con esc**2.
# La proporción de píxeles dorados se informa como verificación: las de
# 1 peso tienen el centro dorado y las de 50 centavos son doradas enteras.

A_10C_1P = 33000 * esc ** 2      # ≈ 74.500 px en monedas.jpg
A_1P_50C = 44000 * esc ** 2      # ≈ 99.400 px en monedas.jpg

if len(monedas) < 1:
    raise ValueError("No se detectaron monedas")

for moneda in monedas:

    x, y, w, h = moneda["x"], moneda["y"], moneda["w"], moneda["h"]

    # Diámetro equivalente (diámetro del círculo de igual área)
    moneda["diametro"] = np.sqrt((4 * moneda["area"]) / np.pi)

    # Píxeles de la moneda dentro de su bounding box
    mascara_roi = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mascara_roi, [moneda["contorno"] - np.array([[[x, y]]])], -1, 255, cv2.FILLED)
    pixeles = hsv[y:y + h, x:x + w][mascara_roi > 0]

    # Proporción de píxeles dorados (H entre 5 y 35, saturados)
    dorados = (pixeles[:, 0] >= 5) & (pixeles[:, 0] <= 35) & (pixeles[:, 1] > 45)
    moneda["prop_dorado"] = float(np.mean(dorados))

    if moneda["area"] < A_10C_1P:
        moneda["tipo"] = "10 centavos"
    elif moneda["area"] < A_1P_50C:
        moneda["tipo"] = "1 peso"
    else:
        moneda["tipo"] = "50 centavos"

TIPOS = ["10 centavos", "1 peso", "50 centavos"]
COLORES_TIPO = {"10 centavos": (0, 200, 255), "1 peso": (255, 200, 0), "50 centavos": (255, 0, 0)}

print(f"Umbrales de área: A_10C_1P = {A_10C_1P:.0f} px, A_1P_50C = {A_1P_50C:.0f} px")
for i, moneda in enumerate(monedas):
    print(
        f"Moneda {i + 1:2d}: área = {moneda['area']:8.0f} px  "
        f"diámetro = {moneda['diametro']:5.0f} px  "
        f"dorado = {moneda['prop_dorado']:.2f}  ->  {moneda['tipo']}"
    )

# Gráfico de áreas ordenadas con los umbrales
orden = sorted(range(len(monedas)), key=lambda i: monedas[i]["area"])

plt.figure(figsize=(10, 5))
for k, i in enumerate(orden):
    color = np.array(COLORES_TIPO[monedas[i]["tipo"]]) / 255
    plt.bar(k, monedas[i]["area"], color=color)
plt.axhline(A_10C_1P, color="k", linestyle="--", label="A_10C_1P")
plt.axhline(A_1P_50C, color="k", linestyle=":", label="A_1P_50C")
plt.title("Áreas de las monedas ordenadas y umbrales de clasificación")
plt.xlabel("Monedas (ordenadas por área)")
plt.ylabel("Área [px]")
plt.legend()
plt.show()

# Dibujamos el tipo sobre la imagen
imagen_monedas = imagen_rgb.copy()

for moneda in monedas:

    color = COLORES_TIPO[moneda["tipo"]]

    cv2.drawContours(imagen_monedas, [moneda["contorno"]], -1, color, 8)

    cv2.putText(
        imagen_monedas,
        moneda["tipo"],
        (moneda["x"], moneda["y"] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.0,
        color,
        5
    )

plt.figure(figsize=(14, 8))
plt.imshow(imagen_monedas)
plt.title("Clasificación de monedas por área (celeste: 10c, amarillo: $1, rojo: 50c)")
plt.axis("off")
plt.show()

# Conteo de cada tipo
conteo_monedas = Counter(moneda["tipo"] for moneda in monedas)

print("\nConteo de monedas por tipo:")

for tipo in TIPOS:
    print(f"{tipo}: {conteo_monedas[tipo]} monedas")


# =====================================================================
# 9. RECONOCIMIENTO DE DADOS (cara superior)
# =====================================================================
# El valor de cada dado es la cantidad de puntos negros con anillo blanco
# contenidos en su región (los de las caras laterales no cumplen esa
# condición porque están en sombra).

imagen_dados = imagen_rgb.copy()

for i, dado in enumerate(dados):

    cv2.drawContours(
        imagen_dados, [dado["contorno"]], -1, (255, 0, 0), 3
    )

    for cx, cy in dado["centros"]:
        cv2.circle(
            imagen_dados, (int(cx), int(cy)), 14, (0, 255, 0), 3
        )

    cv2.putText(
        imagen_dados,
        f"Dado {i + 1}: {dado['valor']}",
        (dado["x"], dado["y"] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 0, 0),
        3
    )

    print(f"Dado {i + 1}: {dado['valor']} puntos")

plt.figure(figsize=(14, 8))
plt.imshow(imagen_dados)
plt.title("Reconocimiento de las caras superiores de los dados")
plt.axis("off")
plt.show()


# =====================================================================
# 10. RESULTADOS FINALES
# =====================================================================

print("\n========== RESULTADOS FINALES ==========\n")

print("Objetos detectados:", len(objetos))
print("Monedas:", len(monedas))
print("Dados:", len(dados))


# Tabla de monedas

print("\nCLASIFICACIÓN DE MONEDAS")
print(f"{'Moneda':>6}  {'Tipo':<12} {'Área':>9}  {'Circularidad':>12}")

for i, moneda in enumerate(monedas):
    print(
        f"{i + 1:>6}  {moneda['tipo']:<12} {moneda['area']:>9.0f}  "
        f"{moneda['circularidad']:>12.3f}"
    )


# Conteo de monedas por tipo

print("\nCONTEO DE MONEDAS")

for tipo in TIPOS:
    print(f"{tipo}: {conteo_monedas[tipo]}")


# Tabla de dados

print("\nVALORES DE LOS DADOS")

for i, valor in enumerate(resultados_dados):
    print(f"Dado {i + 1}: {valor}")


# Conteo de cada valor de dado

conteo_dados = Counter(resultados_dados)

print("\nCONTEO DE VALORES DE DADOS")

for valor, cantidad in sorted(conteo_dados.items()):
    print(f"Valor {valor}: {cantidad} dados")


# Gráfico de monedas

plt.figure(figsize=(8, 5))
plt.bar(TIPOS, [conteo_monedas[t] for t in TIPOS])
plt.title("Cantidad de monedas por tipo")
plt.xlabel("Tipo")
plt.ylabel("Cantidad")
plt.grid(axis="y")
plt.show()


# Gráfico de dados

valores = sorted(conteo_dados)

plt.figure(figsize=(8, 5))
plt.bar([str(v) for v in valores], [conteo_dados[v] for v in valores])
plt.title("Cantidad de dados por valor")
plt.xlabel("Valor")
plt.ylabel("Cantidad")
plt.grid(axis="y")
plt.show()
