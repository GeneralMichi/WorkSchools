# Animation Style Image Classifier (`WorkSchools`)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-cv2-5C3EE8?logo=opencv&logoColor=white)
![HDF5](https://img.shields.io/badge/Storage-h5py%20(HDF5)-005571)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

> **Language / Idioma:** [English](#english) | [Español](#espanol)

---

<a id="english"></a>
## English

A deep learning computer vision pipeline built with **TensorFlow/Keras**, **OpenCV**, and **HDF5 (`h5py`)** that classifies movie and TV animation frames into four visual styles: **3D**, **Anime**, **StopMotion**, and **Cartoon**. Designed to handle large image datasets within constrained RAM by preprocessing frames in batches into an on-disk HDF5 store and streaming mini-batches through a custom `tf.data.Dataset` generator.

### Architecture & Data Flow

```mermaid
flowchart LR
    A["Raw Frame Folders\n3D · Anime · StopMotion · cartoon"] --> B["Batched OpenCV Preprocessing\nResize 400×400×3 · One-hot labels · gc.collect()"]
    B --> C[("processed_images.h5\nHDF5 Out-of-Core Store (~12.6k samples)")]
    C --> D["tf.data.Dataset.from_generator\nShuffled batch streaming (batch_size=32)"]
    D --> E["3-Block CNN (Keras Sequential)\nConv2D(32)→MaxPool → Conv2D(32)→MaxPool\n→ Conv2D(64)→MaxPool → Flatten\n→ Dense(64, ReLU) → Dropout(0.5) → Dense(4)"]
    E --> F["Training\nAdam · Categorical Cross-Entropy · 10 epochs\n85.24% train accuracy · 0.3802 loss"]
    F --> G["Model Export\nmimodelo.keras · my_model.h5"]
    G --> H["Single-Image Inference\ncv2 resize/normalize → Class probabilities & Matplotlib preview"]
```

### Key Technical Features

- **Out-of-Core HDF5 Preprocessing:** Walks class directories, resizes frames to `400×400×3` (`float32`), encodes 4-class one-hot vectors, and flushes each batch directly to `processed_images.h5` with explicit `gc.collect()` calls to avoid RAM exhaustion.
- **Streaming `tf.data` Generator:** Reads shuffled mini-batches (`batch_size=32`, 396 steps/epoch) lazily from HDF5 using `tf.data.Dataset.from_generator` with explicit `TensorSpec` signatures and automatic tail-batch padding.
- **Custom 3-Block Convolutional Network:** Three `Conv2D(3×3) + ReLU + MaxPooling2D(2×2)` feature-extraction stages (`32 → 32 → 64` filters) feeding a `Dense(64)` classifier with `Dropout(0.5)` regularization.
- **Multi-Format Persistence & Visual Inference:** Saves trained weights in both native `.keras` and `.h5` formats, then evaluates unseen animation frames with per-class probability readouts and Matplotlib rendering.

### Project Structure

```text
WorkSchools/
├── ImageClasificator.ipynb   # End-to-end HDF5 preprocessing, CNN training, export, and inference
├── requirements.txt          # Python runtime dependencies
├── .gitignore                # Excludes generated model weights and checkpoints
└── README.md
```

### Quick Start (Local Execution)

> **Note:** The notebook was originally developed in Google Colab using Google Drive paths (`/content/drive/MyDrive/balanced_train/`). To run locally, organize your dataset into four subfolders (`3D/`, `Anime/`, `StopMotion/`, `cartoon/`) and update `ruta_train`, `output_file`, and `ruta_predict` accordingly.

```bash
git clone https://github.com/GeneralMichi/WorkSchools.git
cd WorkSchools
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook ImageClasificator.ipynb
```

No API keys or external environment variables are required (GPU recommended for training).

---

<a id="espanol"></a>
## Español

Pipeline de visión por computadora con **TensorFlow/Keras**, **OpenCV** y **HDF5 (`h5py`)** que clasifica fotogramas de películas y series animadas en cuatro estilos visuales: **3D**, **Anime**, **StopMotion** y **Cartoon**. Está diseñado para entrenar con datasets grandes en entornos con RAM limitada, preprocesando imágenes por lotes en un archivo HDF5 en disco y alimentando el entrenamiento mediante un generador `tf.data.Dataset`.

### Características Técnicas Principales

- **Preprocesamiento fuera de memoria con HDF5:** Recorre las carpetas por clase, redimensiona cada imagen a `400×400×3` (`float32`), codifica etiquetas *one-hot* y escribe cada lote en `processed_images.h5` liberando memoria con `gc.collect()`.
- **Streaming con `tf.data.Dataset.from_generator`:** Carga mini-lotes mezclados (`batch_size=32`, 396 pasos por época) bajo demanda desde HDF5 con `TensorSpec` explícito y *padding* automático del último lote.
- **CNN de 3 bloques convolucionales:** Tres bloques `Conv2D(3×3) + ReLU + MaxPooling2D(2×2)` (`32 → 32 → 64` filtros) conectados a `Dense(64, ReLU)`, `Dropout(0.5)` y salida de 4 clases (alcanzando **85.24%** de *accuracy* en entrenamiento y **0.3802** de *loss* en 10 épocas).
- **Exportación e inferencia visual:** Guarda los pesos en formato `.keras` y `.h5` y evalúa fotogramas nuevos mostrando la probabilidad por clase con Matplotlib.

### Instalación y Ejecución Local

Organiza tus imágenes en cuatro carpetas (`3D/`, `Anime/`, `StopMotion/`, `cartoon/`), actualiza las rutas locales dentro de `ImageClasificator.ipynb` y ejecuta:

```bash
git clone https://github.com/GeneralMichi/WorkSchools.git
cd WorkSchools
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook ImageClasificator.ipynb
```
