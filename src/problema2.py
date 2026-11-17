import cv2
from matplotlib.cm import gray
import numpy as np
from pathlib import Path

from pathlib import Path
import cv2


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


def procesar_imagen(path):
    """
    Procesa una imagen del conjunto de datos.

    Recibe:
        path (Path): Ruta de la imagen a procesar.

    Devuelve:
        Nada.
    """

    print(f"\nProcesando {path.name}")

    img = cv2.imread(str(path))

    if img is None:
        print(f"Error al cargar {path.name}")
        return

    
    # PREPROCESAMIENTO
    gray = preprocesar_imagen(img)
    


    
    # DETECCIÓN DE PATENTE

    edges = detectar_bordes(gray)
    limpia = limpiar_bordes(edges)
    # contornos = obtener_contornos(limpia)
    # candidatos = filtrar_candidatos(contornos)
    # patente = seleccionar_patente(candidatos)
    # roi = recortar_patente(img, patente)

  

    # SEGMENTACIÓN DE CARACTERES

    # binaria = binarizar_patente(roi)
    # limpia_roi = limpiar_patente(binaria)
    # componentes = obtener_componentes(limpia_roi)
    # caracteres = filtrar_caracteres(componentes)
    # caracteres = ordenar_caracteres(caracteres)
    # rois = extraer_roi_caracteres(limpia_roi, caracteres)

  
    # VISUALIZACIÓN

    # mostrar_etapas(...)






# =====================================================
# PREPROCESAMIENTO
# =====================================================
def preprocesar_imagen(img):
    """
    Convierte la imagen a escala de grises y reduce el ruido mediante
    un filtro Gaussiano.

    Recibe:
        img (np.ndarray): Imagen original en color.

    Devuelve:
        np.ndarray: Imagen preprocesada en escala de grises.
    """

    # Convertir a escala de grises
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Suavizar la imagen para reducir ruido
    gray = cv2.GaussianBlur(gray, (5, 5), 0)  # Eligimos (5, 5) como tamaño del kernel y 0 como desviación estándar
    return gray




# =====================================================
# DETECCIÓN DE LA PATENTE
# =====================================================

def detectar_bordes(img):
    """
    Detecta los bordes presentes en la imagen utilizando
    el algoritmo de Canny.

    Recibe:
        img (np.ndarray): Imagen preprocesada en escala de grises.

    Devuelve:
        np.ndarray: Imagen binaria con los bordes detectados.
    """

    bordes = cv2.Canny(img, threshold1=50, threshold2=150)
    return bordes


def limpiar_bordes(edges):
    """
    Aplica operaciones morfológicas para unir bordes cercanos
    y reducir pequeñas discontinuidades.

    Recibe:
        edges (np.ndarray): Imagen binaria con los bordes detectados.

    Devuelve:
        np.ndarray: Imagen procesada con los bordes más continuos.
    """

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(17,5))

    img = cv2.dilate(edges, kernel, iterations=1)
    img = cv2.morphologyEx(img,cv2.MORPH_OPEN,kernel)
    img = cv2.bitwise_not(img)
    img = cv2.morphologyEx(img,cv2.MORPH_OPEN,kernel)
    return img


def obtener_contornos(img_bin):
    """
    Obtiene todos los contornos presentes en la imagen.
    """
    pass


def filtrar_candidatos(contornos):
    """
    Filtra los contornos utilizando criterios como:

    - Área mínima
    - Relación ancho/alto
    - Forma aproximadamente rectangular
    """
    pass


def seleccionar_patente(candidatos):
    """
    Selecciona el mejor candidato entre todos
    los rectángulos encontrados.
    """
    pass


def recortar_patente(img, rectangulo):
    """
    Recorta la región correspondiente a la patente.
    """
    pass





# =====================================================
# SEGMENTACIÓN DE CARACTERES
# =====================================================

def binarizar_patente(roi):
    """
    Convierte la patente en una imagen binaria
    donde los caracteres queden bien diferenciados.
    """
    pass


def limpiar_patente(img_bin):
    """
    Aplica operaciones morfológicas para eliminar
    ruido y mejorar los caracteres.
    """
    pass


def obtener_componentes(img_bin):
    """
    Detecta todos los componentes conectados
    presentes en la patente.
    """
    pass


def filtrar_caracteres(componentes):
    """
    Conserva únicamente aquellos componentes que
    tengan tamaño y relación de aspecto compatibles
    con caracteres.
    """
    pass


def ordenar_caracteres(caracteres):
    """
    Ordena los caracteres de izquierda a derecha.
    """
    pass


def extraer_roi_caracteres(img_bin, caracteres):
    """
    Recorta cada carácter individualmente y los
    devuelve en una lista.
    """
    pass






# =====================================================
# VISUALIZACIÓN
# =====================================================

def mostrar_etapas(imagenes):
    """
    Muestra todas las etapas del procesamiento.
    """
    pass






# =====================================================
# MAIN
# =====================================================

def main():
    """
    Recorre todas las imágenes y ejecuta el procesamiento sobre cada una.

    Recibe:
        Nada.

    Devuelve:
        Nada.
    """

    imagenes = obtener_ruta_imagenes()

    for path in imagenes:
        procesar_imagen(path)


if __name__ == "__main__":
    main()