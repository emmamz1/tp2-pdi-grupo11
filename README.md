# TP2 - Procesamiento de Imágenes I (TUIA - FCEIA - UNR) - Grupo 11

Trabajo Práctico N° 2, 2° semestre 2026.

- **Problema 1:** detección y clasificación de monedas y dados (`images/monedas.jpg`).
- **Problema 2:** detección de patentes y segmentación de sus caracteres (`images/img01.png` a `images/img12.png`).

## Estructura

```
tp2-pdi-grupo11/
├── images/            # Imágenes de entrada
├── src/
│   ├── problema1.py   # Monedas y dados
│   └── problema2.py   # Patentes
├── informe/
│   ├── informe_tp2.pdf   # Informe
│   ├── informe_tp2.docx  # Versión editable del informe
│   └── figuras/          # Capturas de las etapas usadas en el informe
├── requirements.txt
└── README.md
```

## Requisitos

- Python 3.12 (probado con 3.12.10)
- Librerías (versiones probadas, también en `requirements.txt`):

| Librería | Versión |
|---|---|
| numpy | 2.5.5 |
| opencv-python | 5.1.0.95 |
| matplotlib | 3.11.2 |

## Instalación

Desde la carpeta raíz del repositorio:

```bash
python -m venv venv

# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

## Ejecución

Los scripts buscan las imágenes en la carpeta `images/` de forma relativa a su
propia ubicación, así que se pueden ejecutar desde cualquier carpeta.

### Problema 1 - Monedas y dados

```bash
python src/problema1.py
```

- Muestra una figura por cada etapa del procesamiento. Hay que cerrar cada ventana para pasar a la siguiente.
- En la consola informa:
  - las monedas y los dados detectados;
  - el área, el diámetro y el tipo de cada moneda;
  - el conteo por tipo (10 centavos, 1 peso, 50 centavos);
  - el valor de la cara superior de cada dado y el conteo de valores.

### Problema 2 - Patentes

```bash
python src/problema2.py
```

- Procesa las 12 imágenes. Para cada una muestra una figura con todas las etapas:
  1. barrido de umbrales;
  2. fila de caracteres;
  3. recorte;
  4. Otsu local;
  5. máscara de la placa;
  6. placa detectada;
  7. caracteres segmentados.
- Al final muestra un resumen con las 12 placas.
- En la consola informa el umbral elegido, la ubicación de la placa, el método usado y la posición de cada carácter.
