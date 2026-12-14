# Detección de Tumores Cerebrales en Imágenes MRI con CNN (Keras / TensorFlow)

Modelo de aprendizaje profundo (*Convolutional Neural Network*) desarrollado en **Python** y **Google Colab** para la clasificación binaria de resonancias magnéticas cerebrales (**Sano** vs. **Tumor**), acompañado de una interfaz interactiva dentro del cuaderno para realizar pruebas e inferencias sobre imágenes nuevas.

> **Nota / Descargo de responsabilidad:** Este proyecto tiene fines estrictamente educativos, experimentales y de exploración en visión por computadora. No constituye un dispositivo médico ni sustituye el criterio o diagnóstico de un profesional de la salud.

---

## Arquitectura y Flujo del Proyecto

1. **Preprocesamiento y Carga de Datos (`ImageDataGenerator`)**
   * Reescalado de píxeles (`1./255`).
   * Redimensionamiento estándar de entrada a `150 × 150 × 3` (RGB).
   * Clasificación binaria (`0: Sano`, `1: Tumor`) con tamaño de lote (`batch_size`) de `32`.

2. **Arquitectura de la Red Neuronal Convolucional (`Sequential`)**
   * `Conv2D(32, (3, 3), activation='relu')` + `MaxPooling2D(2, 2)`
   * `Conv2D(64, (3, 3), activation='relu')` + `MaxPooling2D(2, 2)`
   * `Flatten()` + `Dropout(0.5)` (para mitigar sobreajuste)
   * `Dense(128, activation='relu')`
   * `Dense(1, activation='sigmoid')` (salida probabilística binaria)
   * Compilación con optimizador `Adam` y función de pérdida `binary_crossentropy`.

3. **Evaluación Visual**
   * Gráficas comparativas de precisión (`accuracy` vs. `val_accuracy`) por época utilizando `matplotlib`.

4. **Inferencia Interactiva (`ipywidgets`)**
   * **Selector de muestras de prueba:** Menú desplegable (`Dropdown`) y botón de ejecución para evaluar imágenes del conjunto de validación y visualizar la probabilidad predicha.
   * **Carga de imágenes personalizadas:** Componente `FileUpload` que permite subir una imagen local, preprocesarla automáticamente (`150 × 150`, normalización) y obtener la clasificación con su porcentaje de confianza.

---

## Tecnologías Utilizadas

* **Python 3**
* **TensorFlow / Keras** (`Sequential`, `Conv2D`, `MaxPooling2D`, `Dropout`, `Dense`, `ImageDataGenerator`)
* **NumPy** & **Pillow (PIL)**
* **Matplotlib**
* **ipywidgets** & **IPython.display**
* **Google Colab**

---

## Estructura Esperada del Dataset

Para ejecutar el cuaderno en Google Colab, las imágenes deben organizarse en Google Drive bajo la siguiente estructura de directorios:

```text
brain_mri/
├── train/
│   ├── no/    # Imágenes sin tumor (clase 0)
│   └── yes/   # Imágenes con tumor (clase 1)
└── test/
    ├── no/    # Imágenes de validación sin tumor
    └── yes/   # Imágenes de validación con tumor
