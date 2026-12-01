"""
TUIA - Procesamiento de Imágenes I
Trabajo Práctico N° 2 - Problema 2: Detección de patentes

A. Detectar automáticamente la placa patente y segmentarla.
B. Segmentar los caracteres de la placa detectada.

Idea general:
    Las patentes tienen caracteres claros sobre un fondo negro. Un carácter es
    una componente conectada más alta que ancha y de un tamaño acotado, y en la
    placa aparecen varios caracteres de la misma altura, uno al lado del otro.
    Primero se busca esa "fila de caracteres" en toda la imagen (punto A) y
    después se segmentan los caracteres dentro de la placa encontrada (punto B).
    Si el método principal no encuentra los 6 caracteres, se prueba con un
    segundo método y se queda el resultado que más se acerca a 6.
"""

from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


# =====================================================
# PARÁMETROS
# =====================================================

# Umbrales que se prueban en el barrido (imagen en escala de grises). Los
# caracteres son claros, pero su brillo cambia mucho de una foto a otra, por
# eso no alcanza con un único umbral fijo.
UMBRALES = range(90, 231, 10)

# Tamaño de un carácter candidato (en píxeles, imágenes de 640x360).
ALTO_MIN, ALTO_MAX = 9, 30
ANCHO_MIN, ANCHO_MAX = 2, 18
# Relación alto/ancho: los caracteres son más altos que anchos ("1" es el más angosto).
REL_ASPECTO_MIN, REL_ASPECTO_MAX = 1.2, 5.0
AREA_MIN = 12
# Fracción mínima del bounding box ocupada por el carácter (descarta líneas diagonales).
OCUPACION_MIN = 0.2

# Dos caracteres pertenecen a la misma fila si su altura difiere menos del 20 %,
# sus centros verticales están a menos de 0.35 alturas y la separación
# horizontal es menor a 1.6 alturas (el espacio entre letras y números entra).
TOL_ALTO = 0.2
TOL_CENTRO = 0.35
SEPARACION_MAX = 1.6

# Cantidad de caracteres de una patente argentina (3 letras + 3 números).
N_CARACTERES = 6

# Recorte de búsqueda de la placa alrededor de la fila de caracteres, medido en
# alturas de carácter (la placa es bastante más ancha y alta que la fila).
MARGEN_X, MARGEN_Y = 3, 1

# Relación ancho/alto aceptable para la placa (la placa vieja mide 294x129 mm,
# ~2.3, pero la perspectiva la modifica).
ASPECTO_PLACA_MIN, ASPECTO_PLACA_MAX = 1.5, 4.5
# Tamaño máximo de la placa en alturas de carácter (la placa mide ~4.2 x 1.8 alturas).
# Si la máscara es más grande, el fondo negro se unió con algo de afuera.
ANCHO_PLACA_MAX, ALTO_PLACA_MAX = 6.0, 2.6

# Si la placa no se puede segmentar, se usa la fila de caracteres agrandada.
MARGEN_PLACA_X, MARGEN_PLACA_Y = 1.0, 0.6

# Filtro de caracteres dentro de la placa (en alturas de carácter de referencia).
ALTO_CAR_MIN, ALTO_CAR_MAX = 0.6, 1.4
ANCHO_CAR_MIN, ANCHO_CAR_MAX = 0.2, 1.2      # el mínimo descarta los pedazos del marco
# Margen horizontal (en alturas) alrededor de la placa al buscar caracteres,
# para no cortar el primer y el último carácter.
MARGEN_BUSQUEDA_CAR = 0.4
CENTRO_CAR_MAX = 0.5


# =====================================================
# UTILIDADES (helpers de la cátedra)
# =====================================================

def imfillhole(img):
    """
    Rellena los huecos de una imagen binaria (versión con cv2.floodFill de la
    cátedra, U6 PI_U6_Morfologico_p2_Reconstruccion.py).

    Recibe:
        img (np.ndarray): Imagen binaria (0 / 255).

    Devuelve:
        np.ndarray: Imagen binaria con los huecos rellenos.
    """
    img_flood_fill = img.copy().astype("uint8")
    h, w = img.shape[:2]
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(img_flood_fill, mask, (0, 0), 255)
    img_flood_fill_inv = cv2.bitwise_not(img_flood_fill)
    return img | img_flood_fill_inv


def dibujar_cajas(img, cajas, color, grosor=1, dx=0, dy=0):
    """
    Dibuja rectángulos (x, y, w, h) sobre una copia de la imagen.

    Recibe:
        img (np.ndarray): Imagen (gris o color).
        cajas (list[tuple]): Rectángulos (x, y, w, h, ...).
        color (tuple): Color RGB.
        grosor (int): Grosor de línea.
        dx, dy (int): Desplazamiento a sumar a cada caja.

    Devuelve:
        np.ndarray: Imagen RGB con los rectángulos dibujados.
    """
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img.copy()
    for c in cajas:
        x, y, w, h = c[:4]
        cv2.rectangle(out, (x + dx, y + dy), (x + dx + w - 1, y + dy + h - 1), color, grosor)
    return out


# =====================================================
# CARGA Y PREPROCESAMIENTO
# =====================================================

def obtener_ruta_imagenes():
    """
    Obtiene todas rutas de las imágenes de la carpeta 'images'.

    Recibe:
        Nada.

    Devuelve:
        list[Path]: Lista ordenada con las rutas de las imágenes.
    """
    carpeta = Path(__file__).parent.parent / "images"
    return sorted(carpeta.glob("img*.png"))


def preprocesar_imagen(img):
    """
    Convierte la imagen a escala de grises.

    No se suaviza: los caracteres miden ~18 px de alto y tienen trazos de 2-3 px,
    un filtro de suavizado los pega al marco de la placa.

    Recibe:
        img (np.ndarray): Imagen original en color (BGR).

    Devuelve:
        np.ndarray: Imagen en escala de grises.
    """
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# =====================================================
# PUNTO A: DETECCIÓN DE LA PATENTE
# =====================================================

def buscar_candidatos(img_bin):
    """
    Obtiene las componentes conectadas con tamaño y forma de carácter.

    Recibe:
        img_bin (np.ndarray): Imagen binaria (0 / 255).

    Devuelve:
        list[tuple]: Candidatos (x, y, w, h, area).
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(img_bin, connectivity=8)
    candidatos = []
    for i in range(1, num_labels):             # La etiqueta 0 es el fondo
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        if not (ALTO_MIN <= h <= ALTO_MAX and ANCHO_MIN <= w <= ANCHO_MAX):
            continue
        if not (REL_ASPECTO_MIN <= h / w <= REL_ASPECTO_MAX):
            continue
        if area < AREA_MIN or area / (w * h) < OCUPACION_MIN:
            continue
        candidatos.append((int(x), int(y), int(w), int(h), int(area)))
    return candidatos


def buscar_fila_caracteres(candidatos):
    """
    Busca la fila más larga de candidatos de altura parecida, alineados
    verticalmente y uno al lado del otro.

    Recibe:
        candidatos (list[tuple]): Candidatos (x, y, w, h, area).

    Devuelve:
        list[tuple]: Candidatos que forman la fila, ordenados de izquierda a derecha.
    """
    mejor = []
    for ref in candidatos:
        x0, y0, w0, h0, _ = ref
        # Candidatos de altura parecida y a la misma altura que 'ref'
        similares = [c for c in candidatos
                     if abs(c[3] - h0) <= TOL_ALTO * h0
                     and abs((c[1] + c[3] / 2) - (y0 + h0 / 2)) <= TOL_CENTRO * h0]
        similares.sort(key=lambda c: c[0])
        # Desde 'ref' se extiende la fila hacia ambos lados mientras la separación sea chica
        k = similares.index(ref)
        izq, der = k, k
        while izq > 0 and similares[izq][0] - (similares[izq - 1][0] + similares[izq - 1][2]) <= SEPARACION_MAX * h0:
            izq -= 1
        while der < len(similares) - 1 and similares[der + 1][0] - (similares[der][0] + similares[der][2]) <= SEPARACION_MAX * h0:
            der += 1
        fila = similares[izq:der + 1]
        if len(fila) > len(mejor):
            mejor = fila
    return mejor


def barrido_umbrales(gray):
    """
    Binariza la imagen con varios umbrales y, para cada uno, busca la fila de
    caracteres. Se elige el umbral cuya fila tiene una cantidad de caracteres
    más cercana a 6 (en caso de empate, la más larga).

    Recibe:
        gray (np.ndarray): Imagen en escala de grises.

    Devuelve:
        tuple: (umbral elegido, fila de caracteres, lista [(umbral, largo de fila)]).
    """
    resultados = []
    for T in UMBRALES:
        img_bin = np.uint8(gray > T) * 255
        fila = buscar_fila_caracteres(buscar_candidatos(img_bin))
        resultados.append((T, fila))
    T, fila = max(resultados, key=lambda r: (-abs(len(r[1]) - N_CARACTERES), len(r[1])))
    return T, fila, [(t, len(f)) for t, f in resultados]


def segmentar_placa(gray, fila):
    """
    Segmenta la placa alrededor de la fila de caracteres.

    En un recorte alrededor de la fila se binariza con Otsu (local). El fondo
    negro de la placa son las componentes oscuras que tocan a los caracteres
    (pueden ser varias si algún carácter toca el marco y parte el fondo). Se
    unen, se aplica una clausura horizontal y se rellenan los huecos (los
    caracteres): eso es la máscara de la placa.
    Si esa máscara no tiene forma de placa (por ejemplo, porque el fondo negro
    se une con el paragolpes), se usa la fila de caracteres agrandada.

    Recibe:
        gray (np.ndarray): Imagen en escala de grises.
        fila (list[tuple]): Fila de caracteres (x, y, w, h, area).

    Devuelve:
        dict: Recorte de búsqueda, binarizaciones, máscara y rectángulo de la placa
              (en coordenadas de la imagen completa) y el método usado.
    """
    H, W = gray.shape
    alturas = sorted(c[3] for c in fila)
    hm = alturas[len(alturas) // 2]                     # Altura de referencia: la del medio (mediana)
    fx0 = min(c[0] for c in fila)
    fx1 = max(c[0] + c[2] for c in fila)
    fy0 = min(c[1] for c in fila)
    fy1 = max(c[1] + c[3] for c in fila)

    # Recorte de búsqueda
    rx0, rx1 = max(0, fx0 - MARGEN_X * hm), min(W, fx1 + MARGEN_X * hm)
    ry0, ry1 = max(0, fy0 - MARGEN_Y * hm), min(H, fy1 + MARGEN_Y * hm)
    roi = gray[ry0:ry1, rx0:rx1]

    T_otsu, roi_bin = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    oscuro = cv2.bitwise_not(roi_bin)

    # Componente oscura que está entre los caracteres (fondo negro de la placa).
    # Conectividad 4 para que no se una al exterior por un píxel en diagonal.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(oscuro, connectivity=4)
    votos = {}
    for (x, y, w, h, _) in fila:
        cy = y + h // 2 - ry0
        for cx in (x - rx0 - 2, x + w - rx0 + 1):          # Un poco a la izquierda y a la derecha del carácter
            if 0 <= cx < roi.shape[1] and labels[cy, cx] != 0:
                votos[labels[cy, cx]] = votos.get(labels[cy, cx], 0) + 1

    metodo = "fondo negro + clausura + relleno de huecos"
    mascara = np.zeros_like(roi)
    ok = False
    if votos:
        mascara = np.zeros_like(roi)
        for etiqueta in votos:                                # Unión de las componentes votadas
            mascara[labels == etiqueta] = 255
        k = hm // 2 * 2 + 1                     # Elemento estructurante de ~1 carácter de ancho (impar)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 3)))
        mascara = imfillhole(mascara)
        px, py, pw, ph = cv2.boundingRect(mascara)
        contiene_fila = (px <= fx0 - rx0 and py <= fy0 - ry0 and
                         px + pw >= fx1 - rx0 and py + ph >= fy1 - ry0)
        ok = (contiene_fila
              and ASPECTO_PLACA_MIN <= pw / ph <= ASPECTO_PLACA_MAX
              and pw <= ANCHO_PLACA_MAX * hm and ph <= ALTO_PLACA_MAX * hm)
    if not ok:
        # Respaldo: rectángulo alrededor de la fila de caracteres
        metodo = "fila de caracteres agrandada"
        px = max(0, fx0 - rx0 - int(MARGEN_PLACA_X * hm))
        py = max(0, fy0 - ry0 - int(MARGEN_PLACA_Y * hm))
        pw = min(roi.shape[1], fx1 - rx0 + int(MARGEN_PLACA_X * hm)) - px
        ph = min(roi.shape[0], fy1 - ry0 + int(MARGEN_PLACA_Y * hm)) - py
        mascara = np.zeros_like(roi)
        mascara[py:py + ph, px:px + pw] = 255

    return {
        "roi": (rx0, ry0, rx1 - rx0, ry1 - ry0),
        "roi_gray": roi,
        "roi_bin": roi_bin,
        "T_otsu": T_otsu,
        "mascara": mascara,
        "placa": (rx0 + px, ry0 + py, pw, ph),
        "fila_x": (fx0, fx1),
        "altura_ref": hm,
        "centro_fila": (fy0 + fy1) / 2,
        "metodo": metodo,
    }


# =====================================================
# PUNTO B: SEGMENTACIÓN DE CARACTERES
# =====================================================

def filtrar_caracteres(img_bin, hm, centro_y):
    """
    Obtiene las componentes de una placa binarizada que tienen tamaño de
    carácter y están sobre la línea de la fila de caracteres.

    Recibe:
        img_bin (np.ndarray): Placa binarizada (caracteres en blanco).
        hm (int): Altura de referencia de un carácter.
        centro_y (float): Coordenada y del centro de la fila, dentro de la placa.

    Devuelve:
        list[tuple]: Caracteres (x, y, w, h) ordenados de izquierda a derecha.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(img_bin, connectivity=8)
    caracteres = []
    for i in range(1, num_labels):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        if not (ALTO_CAR_MIN * hm <= h <= ALTO_CAR_MAX * hm):
            continue
        if not (ANCHO_CAR_MIN * hm <= w <= ANCHO_CAR_MAX * hm) or h / w < 1.0:
            continue
        if abs(y + h / 2 - centro_y) > CENTRO_CAR_MAX * hm:
            continue
        caracteres.append((int(x), int(y), int(w), int(h)))
    return sorted(caracteres, key=lambda c: c[0])      # Orden de izquierda a derecha


def segmentar_caracteres(gray, placa_info, T_barrido):
    """
    Segmenta los caracteres dentro de la placa.

    Método 1: binarización de Otsu calculada en el recorte de la placa.
    Método 2 (si el 1 no encuentra 6): el umbral elegido en el barrido.
    Se conserva el resultado con cantidad de caracteres más cercana a 6.

    Recibe:
        gray (np.ndarray): Imagen en escala de grises.
        placa_info (dict): Resultado de segmentar_placa().
        T_barrido (int): Umbral elegido en el barrido del punto A.

    Devuelve:
        tuple: (zona recortada en gris, zona binarizada, caracteres, método usado,
                x de la zona en la imagen completa).
    """
    hm = placa_info["altura_ref"]
    px, py, pw, ph = placa_info["placa"]
    # Zona de búsqueda: la placa con un margen horizontal (que también incluya la fila)
    W = gray.shape[1]
    fx0, fx1 = placa_info["fila_x"]
    x0 = max(0, min(px, fx0) - int(MARGEN_BUSQUEDA_CAR * hm))
    x1 = min(W, max(px + pw, fx1) + int(MARGEN_BUSQUEDA_CAR * hm))
    placa = gray[py:py + ph, x0:x1]
    centro_y = placa_info["centro_fila"] - py

    _, bin1 = cv2.threshold(placa, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    car1 = filtrar_caracteres(bin1, hm, centro_y)
    if len(car1) == N_CARACTERES:
        return placa, bin1, car1, "Otsu en la placa", x0

    bin2 = np.uint8(placa > T_barrido) * 255
    car2 = filtrar_caracteres(bin2, hm, centro_y)
    if abs(len(car2) - N_CARACTERES) < abs(len(car1) - N_CARACTERES):
        return placa, bin2, car2, f"umbral del barrido (T={T_barrido})", x0
    return placa, bin1, car1, "Otsu en la placa", x0


# =====================================================
# VISUALIZACIÓN
# =====================================================

def mostrar_etapas(nombre, img_rgb, gray, T, fila, barrido, placa_info, placa_bin, caracteres, zx):
    """
    Muestra en una figura todas las etapas del procesamiento de una imagen.

    Recibe:
        nombre (str): Nombre del archivo.
        img_rgb (np.ndarray): Imagen original en RGB.
        gray (np.ndarray): Imagen en escala de grises.
        T (int): Umbral elegido en el barrido.
        fila (list): Fila de caracteres encontrada.
        barrido (list): [(umbral, largo de fila)] del barrido.
        placa_info (dict): Resultado de segmentar_placa().
        placa_bin (np.ndarray): Zona de la placa binarizada.
        caracteres (list): Caracteres (x, y, w, h) dentro de la zona de la placa.
        zx (int): Coordenada x de la zona de la placa en la imagen completa.

    Devuelve:
        Nada.
    """
    rx, ry, rw, rh = placa_info["roi"]
    px, py, pw, ph = placa_info["placa"]

    plt.figure(figsize=(15, 8))
    plt.suptitle(f"{nombre}  -  {len(caracteres)} caracteres segmentados")

    plt.subplot(3, 3, 1)
    plt.imshow(img_rgb); plt.title("Imagen original"); plt.xticks([]), plt.yticks([])

    plt.subplot(3, 3, 2)
    plt.plot([b[0] for b in barrido], [b[1] for b in barrido], "o-")
    plt.axvline(T, color="r", linestyle="--")
    plt.axhline(N_CARACTERES, color="g", linestyle=":")
    plt.title(f"Barrido de umbrales (elegido T={T})")
    plt.xlabel("Umbral"); plt.ylabel("Caracteres en la fila")

    plt.subplot(3, 3, 3)
    img_bin = np.uint8(gray > T) * 255
    plt.imshow(dibujar_cajas(img_bin, fila, (255, 0, 0), 2))
    plt.title(f"Binaria T={T} + fila de caracteres ({len(fila)})"); plt.xticks([]), plt.yticks([])

    plt.subplot(3, 3, 4)
    plt.imshow(placa_info["roi_gray"], cmap="gray"); plt.title("Recorte de búsqueda"); plt.xticks([]), plt.yticks([])

    plt.subplot(3, 3, 5)
    plt.imshow(placa_info["roi_bin"], cmap="gray")
    plt.title(f"Otsu local (T={placa_info['T_otsu']:.0f})"); plt.xticks([]), plt.yticks([])

    plt.subplot(3, 3, 6)
    plt.imshow(placa_info["mascara"], cmap="gray")
    plt.title(f"Máscara de la placa\n({placa_info['metodo']})"); plt.xticks([]), plt.yticks([])

    plt.subplot(3, 3, 7)
    resultado = dibujar_cajas(img_rgb, [placa_info["placa"]], (0, 255, 0), 2)
    resultado = dibujar_cajas(resultado, caracteres, (255, 0, 0), 1, zx, py)
    plt.imshow(resultado[max(0, ry - 20):ry + rh + 20, max(0, rx - 20):rx + rw + 20])
    plt.title("A: placa (verde) - B: caracteres (rojo)"); plt.xticks([]), plt.yticks([])

    plt.subplot(3, 3, 8)
    plt.imshow(dibujar_cajas(placa_bin, caracteres, (255, 0, 0), 1))
    plt.title("Placa binarizada + caracteres"); plt.xticks([]), plt.yticks([])

    # Caracteres recortados uno al lado del otro
    plt.subplot(3, 3, 9)
    if caracteres:
        alto = max(c[3] for c in caracteres)
        tiras = []
        for (x, y, w, h) in caracteres:
            recorte = placa_bin[y:y + h, x:x + w]
            recorte = cv2.copyMakeBorder(recorte, 0, alto - h, 2, 2, cv2.BORDER_CONSTANT, value=0)
            tiras.append(recorte)
        plt.imshow(np.concatenate(tiras, axis=1), cmap="gray")   # Como en U7 (momentos)
    plt.title("Caracteres segmentados"); plt.xticks([]), plt.yticks([])

    plt.tight_layout()
    plt.show()


def mostrar_resumen(resumen):
    """
    Muestra todas las placas detectadas con sus caracteres en una sola figura.

    Recibe:
        resumen (list[tuple]): (nombre, placa RGB con caracteres, cantidad).

    Devuelve:
        Nada.
    """
    plt.figure(figsize=(14, 7))
    plt.suptitle("Resumen: placas detectadas y caracteres segmentados")
    for i, (nombre, placa_rgb, n) in enumerate(resumen):
        plt.subplot(3, 4, i + 1)
        plt.imshow(placa_rgb)
        plt.title(f"{nombre}: {n} caracteres")
        plt.xticks([]), plt.yticks([])
    plt.tight_layout()
    plt.show()


# =====================================================
# PROCESAMIENTO DE UNA IMAGEN
# =====================================================

def procesar_imagen(path):
    """
    Procesa una imagen: detecta la placa (A) y segmenta sus caracteres (B).

    Recibe:
        path (Path): Ruta de la imagen a procesar.

    Devuelve:
        tuple | None: (placa RGB con caracteres dibujados, cantidad de caracteres),
                      o None si no se encontró la placa.
    """
    print(f"\nProcesando {path.name}")

    img = cv2.imread(str(path))
    if img is None:
        print(f"  Error al cargar {path.name}")
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # PREPROCESAMIENTO
    gray = preprocesar_imagen(img)

    # A. DETECCIÓN DE LA PATENTE
    T, fila, barrido = barrido_umbrales(gray)
    print(f"  Barrido de umbrales (umbral: caracteres en la fila): {barrido}")
    print(f"  Umbral elegido: {T} -> fila de {len(fila)} caracteres")
    if len(fila) < 2:
        print("  No se encontró una fila de caracteres: no se detecta la placa.")
        return None

    placa_info = segmentar_placa(gray, fila)
    print(f"  Placa (x, y, w, h): {placa_info['placa']}  -  método: {placa_info['metodo']}")

    # B. SEGMENTACIÓN DE CARACTERES
    placa, placa_bin, caracteres, metodo, zx = segmentar_caracteres(gray, placa_info, T)
    print(f"  Caracteres segmentados: {len(caracteres)}  -  método: {metodo}")
    for k, (x, y, w, h) in enumerate(caracteres, start=1):
        print(f"    Carácter {k}: x={x:3d}  y={y:3d}  w={w:2d}  h={h:2d}")

    # VISUALIZACIÓN
    mostrar_etapas(path.name, img_rgb, gray, T, fila, barrido, placa_info, placa_bin, caracteres, zx)

    px, py, pw, ph = placa_info["placa"]
    zona = img_rgb[py:py + ph, zx:zx + placa.shape[1]]
    placa_rgb = dibujar_cajas(zona, [(px - zx, 0, pw, ph)], (0, 255, 0), 1)
    placa_rgb = dibujar_cajas(placa_rgb, caracteres, (255, 0, 0), 1)
    return placa_rgb, len(caracteres)


# =====================================================
# MAIN
# =====================================================

def main():
    """
    Recorre todas las imágenes, ejecuta el procesamiento sobre cada una y
    muestra un resumen final.

    Recibe:
        Nada.

    Devuelve:
        Nada.
    """
    resumen = []
    for path in obtener_ruta_imagenes():
        resultado = procesar_imagen(path)
        if resultado is not None:
            resumen.append((path.name, *resultado))

    print("\n========== RESUMEN ==========")
    for nombre, _, n in resumen:
        estado = "OK" if n == N_CARACTERES else "revisar"
        print(f"{nombre}: {n} caracteres ({estado})")
    completas = sum(1 for _, _, n in resumen if n == N_CARACTERES)
    print(f"Placas con los {N_CARACTERES} caracteres: {completas} de {len(resumen)}")

    mostrar_resumen(resumen)


if __name__ == "__main__":
    main()
