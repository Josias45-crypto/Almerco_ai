# 📡 Radar de Precios de Mercado y Emparejamiento Competitivo
### Sistema de Machine Learning para Grupo Almerco

---

## 🎯 Objetivo

Sistema que analiza productos tecnológicos de la competencia, detecta anomalías en precios y agrupa productos idénticos con nombres distintos mediante Procesamiento de Lenguaje Natural (NLP).

Permite al área de ventas ajustar precios basándose en la **media real del mercado**, maximizando el margen de ganancia sin perder competitividad.

---

## 📁 Estructura del Proyecto

```
Tarea)seman4/
├── data/
│   ├── productos_tecnologicos.csv    # Dataset bruto (generado por generate_dataset.py)
│   └── productos_limpios.csv         # Output del PR #1
├── scripts/
│   ├── generate_dataset.py           # Genera el CSV de muestra
│   ├── 01_outlier_cleaning.py        # PR #1 – Limpieza estadística de outliers
│   ├── 02_visualization.py           # PR #2 – Visualización (Campana de Gauss)
│   ├── 03_tfidf_vectorization.py     # PR #3 – Vectorización TF-IDF de nombres
│   ├── 04_clustering.py              # PR #4 – Clustering no supervisado
│   └── 05_price_prediction.py        # PR #5 – Red neuronal de predicción de precios
├── outputs/                          # Gráficos generados automáticamente
├── models/                           # Modelos entrenados exportados
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Instalación

```bash
# 1. Clonar el repositorio
git clone <URL_DEL_REPO>
cd "Tarea)seman4"

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Generar o colocar el dataset
python scripts/generate_dataset.py
```

---

## 🚀 Ejecución (en orden de PR)

| PR | Script | Descripción |
|----|--------|-------------|
| #1 | `python scripts/01_outlier_cleaning.py`     | Limpieza estadística de outliers          |
| #2 | `python scripts/02_visualization.py`         | Boxplots e histogramas con media marcada  |
| #3 | `python scripts/03_tfidf_vectorization.py`   | Matriz TF-IDF de nombres de productos     |
| #4 | `python scripts/04_clustering.py`            | Clustering K-Means / DBSCAN               |
| #5 | `python scripts/05_price_prediction.py`      | Red neuronal para predicción de precios   |

---

## 📐 Fundamento Matemático por PR

### PR #1 – Limpieza de Outliers

Se calcula la **media (μ)** y **desviación estándar (σ)** por categoría:

$$\mu = \frac{1}{N}\sum_{i=1}^{N} x_i$$

$$\sigma = \sqrt{\frac{\sum_{i=1}^{N}(x_i - \mu)^2}{N}}$$

Cualquier precio con **|z-score| > 3** se elimina:

$$z = \frac{x_i - \mu}{\sigma}, \quad |z| > 3 \Rightarrow \text{outlier}$$

### PR #3 – Similitud de Texto con TF-IDF

$$\text{TF}(t,d) = \frac{f_{t,d}}{\sum_{t'} f_{t',d}}, \quad \text{IDF}(t) = \log\frac{N}{|\{d : t \in d\}|}$$

La **similitud coseno** determina si dos nombres son el mismo producto:

$$\cos(\theta) = \frac{\vec{A} \cdot \vec{B}}{||\vec{A}|| \cdot ||\vec{B}||}$$

---

## 📊 Dataset

- **Origen**: Dataset sintético generado con `generate_dataset.py`, simulando datos de Amazon/MercadoLibre.
- **Tamaño**: ~500 filas con outliers intencionales.
- **Columnas**: `nombre`, `precio`, `marca`, `categoria`.
- **Categorías**: Laptops, Monitores, Auriculares, Teclados, Ratones.

---

## 🔄 Pull Requests

| PR | Descripción | Estado |
|----|-------------|--------|
| #1 | Limpieza estadística de outliers (μ, σ, z-score) | ✅ Completado |
| #2 | Visualización Campana de Gauss (Boxplots + Histogramas) | 🔜 Pendiente |
| #3 | TF-IDF y vectorización de texto con NLTK/SciPy | 🔜 Pendiente |
| #4 | Clustering no supervisado K-Means/DBSCAN | 🔜 Pendiente |
| #5 | Red neuronal de predicción de precios (TensorFlow) | 🔜 Pendiente |

---

## 👥 Equipo

**Grupo Almerco – Área de Ventas & Data Science**
