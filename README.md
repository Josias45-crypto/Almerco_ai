# 📡 Radar de Precios de Mercado Inteligente
## Sistema de Machine Learning para Grupo Almerco

---

## 🎯 1. Objetivo y Visión
Este sistema tiene como objetivo dotar al área de ventas de **Grupo Almerco** de una herramienta analítica avanzada que procesa miles de datos de productos de la competencia, detecta anomalías y agrupa productos idénticos para determinar la **media real del mercado**. 

**Impacto Empresarial:** 
- Maximización de márgenes sin perder competitividad.
- Automatización de la limpieza de datos basura.
- Detección de duplicados mediante procesamiento de lenguaje natural (NLP).
- Predicción predictiva de precios óptimos para ingresos de stock nuevo.

---

## 🛠️ 2. Stack Tecnológico

| Componente | Tecnología |
|------------|------------|
| **Lenguaje** | Python 3.10+ |
| **Data Science** | Pandas, NumPy, Scikit-learn, SciPy |
| **Visualización** | Matplotlib, Seaborn |
| **IA / Deep Learning** | TensorFlow 2.17+, Keras |
| **NLP** | NLTK |
| **Dashboard** | Streamlit |
| **Model Persistence** | Joblib, JSON |

---

## 📁 3. Estructura del Proyecto

```text
Tarea)seman4/
├── data/                       # Almacén de datos CSV
│   ├── productos_tecnologicos.csv    # Datos originales (raw)
│   ├── productos_limpios.csv         # Datos tras limpieza de outliers
│   └── productos_con_clusters.csv    # Datos con agrupamiento por IA
├── scripts/                    # Pipeline de procesamiento
│   ├── generate_dataset.py           # Generador de datos sintéticos
│   ├── 01_outlier_cleaning.py        # Limpieza estadística
│   ├── 02_visualization.py           # Análisis visual (Gauss)
│   ├── 03_tfidf_vectorization.py     # NLP y Álgebra Lineal
│   ├── 04_clustering.py              # Agrupamiento no supervisado
│   ├── 05_price_prediction.py        # Entrenamiento de Red Neuronal
│   ├── predict_interactive.py        # Motor de inferencia rápida
│   └── dashboard_almerco.py          # Interfaz web principal
├── models/                     # Cerebros de la IA (Exportados)
│   ├── price_predictor.keras         # Modelo de Red Neuronal
│   ├── tfidf_vectorizer.joblib       # Diccionario de NLP
│   ├── svd_reducer.joblib            # Sistema de reducción dimensional
│   ├── kmeans_model.joblib           # Sistema de clústeres
│   ├── scaler.joblib                 # Escalador de datos
│   └── metadata.json                 # Mapeo de categorías y marcas
├── outputs/                    # Visualizaciones y evidencias
├── requirements.txt            # Dependencias del sistema
└── README.md                   # Esta documentación
```

---

## 🚀 4. Guía de Ejecución

### Fase A: Preparación
```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Generar dataset de muestra
python scripts/generate_dataset.py
```

### Fase B: Pipeline de Datos
Ejecute los scripts en orden secuencial para reconstruir los modelos:
```bash
python scripts/01_outlier_cleaning.py
python scripts/02_visualization.py
python scripts/03_tfidf_vectorization.py
python scripts/04_clustering.py
python scripts/05_price_prediction.py
```

### Fase C: Interacción y Resultados
Para usar el sistema en el día a día:
```bash
# Dashboard Web (Recomendado)
streamlit run scripts/dashboard_almerco.py

# Inferencia por línea de comandos
python scripts/predict_interactive.py
```

---

## 📐 5. Fundamento Matemático Detallado

### a) Limpieza Estadística (Z-Score)
No se utilizan filtros arbitrarios (ej: `if precio < 10`). Se aplica la **Regla Empírica 3σ**:
$$\mu = \frac{1}{N}\sum_{i=1}^{N} x_i, \quad \sigma = \sqrt{\frac{\sum_{i=1}^{N}(x_i - \mu)^2}{N}}$$
$$z = \frac{x_i - \mu}{\sigma} \implies \text{Si } |z| > 3, \text{ es un Outlier}$$

### b) Vectorización NLP (TF-IDF)
Representa el texto como vectores de alta dimensionalidad:
$$\text{TF}(t,d) = \frac{f_{t,d}}{N_d}, \quad \text{IDF}(t) = \log\frac{N}{|\{d : t \in d\}|}$$
La **Similitud Coseno** mide qué tan parecidos son dos nombres de productos:
$$\text{sim}(A,B) = \cos(\theta) = \frac{A \cdot B}{||A|| \cdot ||B||}$$

### c) Clustering (K-Means)
Optimiza la inercia (WCSS) para agrupar productos idénticos:
$$J = \sum_{k=1}^{K} \sum_{x \in C_k} ||x - \mu_k||^2$$
Usamos el **Elbow Method** para encontrar el $K$ óptimo analizando la curvatura de $J$.

### d) Red Neuronal (ANN)
Arquitectura secuencial para regresión de precios:
- **Capa de entrada**: One-Hot Encoding de [Marca, Categoría, Clúster].
- **Capas Ocultas**: Neuronas con activación ReLU ($max(0, x)$).
- **Optimizer**: Adam (Adaptive Moment Estimation).
- **Loss**: MSE (Mean Squared Error).

---

## 📊 6. Gráficos y Evidencia
El sistema genera automáticamente en la carpeta `outputs/`:
1. **Campana de Gauss**: Histogramas con líneas de media técnica.
2. **Boxplots**: Identificación visual de la dispersión de precios por categoría.
3. **Training Loss**: Curva de aprendizaje de la red neuronal.

---

## 🔐 7. Reglas de Entrega y Git
- Integración continua mediante Pull Requests.
- Todo commit incluye justificación matemática.
- Los modelos se exportan a archivos binarios para garantizar la reproducibilidad.

---
**Grupo Almerco - Módulo de Inteligencia Comercial 2026**
