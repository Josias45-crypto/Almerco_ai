"""
============================================================
DÍA 6 – Sistema de Inferencia Interactivo
         Predicción de Precios en Tiempo Real
============================================================
Autor  : Radar de Precios – Grupo Almerco
Fecha  : 2026-03-11

OBJETIVO
--------
Permitir que el equipo de ventas de Grupo Almerco ingrese nuevos
productos y obtenga instantáneamente una estimación del precio
promedio de mercado basándose en los modelos de ML entrenados.

FLUJO DE INFERENCIA
-------------------
1. CARGA: Modelos TF-IDF, SVD, K-Means, Scaler y Red Neuronal.
2. ENTRADA: Usuario provee Marca, Categoría y Nombre del producto.
3. NLP: El Nombre se preprocesa y se vectoriza con TF-IDF.
4. REPRESENTACIÓN: El vector se reduce con SVD.
5. CLUSTERING: Se asigna el producto a un clúster existente con K-Means.
6. PREDICCIÓN: La Red Neuronal recibe [Marca, Categoría, Cluster] y
   estima el precio final.

USO
---
    python scripts/predict_interactive.py

============================================================
"""

import os
import sys
import json
import string
import joblib
import pandas as pd
import numpy as np
import nltk
from tensorflow.keras.models import load_model

# ─────────────────────────────────────────────────────────────
# RUTAS DE MODELOS
# ─────────────────────────────────────────────────────────────
MODEL_DIR   = "models"
TFIDF_PATH  = f"{MODEL_DIR}/tfidf_vectorizer.joblib"
SVD_PATH    = f"{MODEL_DIR}/svd_reducer.joblib"
KMEANS_PATH = f"{MODEL_DIR}/kmeans_model.joblib"
SCALER_PATH = f"{MODEL_DIR}/scaler.joblib"
NN_PATH     = f"{MODEL_DIR}/price_predictor.keras"
META_PATH   = f"{MODEL_DIR}/metadata.json"

# ─────────────────────────────────────────────────────────────
# CARGA DE RECURSOS
# ─────────────────────────────────────────────────────────────
def cargar_recursos():
    print("📥 Cargando modelos y recursos de inferencia …")
    
    # Verificar existencia
    for p in [TFIDF_PATH, SVD_PATH, KMEANS_PATH, SCALER_PATH, NN_PATH, META_PATH]:
        if not os.path.exists(p):
            print(f"❌ Falta el archivo: {p}")
            sys.exit(1)

    with open(META_PATH, "r") as f:
        meta = json.load(f)

    # Cargar modelos con joblib y keras
    tfidf  = joblib.load(TFIDF_PATH)
    svd    = joblib.load(SVD_PATH)
    kmeans = joblib.load(KMEANS_PATH)
    scaler = joblib.load(SCALER_PATH)
    nn     = load_model(NN_PATH)

    # NLTK Stopwords
    try:
        from nltk.corpus import stopwords
        stop_words = set(stopwords.words("spanish")) | set(stopwords.words("english"))
    except:
        nltk.download("stopwords", quiet=True)
        from nltk.corpus import stopwords
        stop_words = set(stopwords.words("spanish")) | set(stopwords.words("english"))

    return tfidf, svd, kmeans, scaler, nn, meta, stop_words


def preprocesar_nombre(nombre, stop_words):
    nombre = nombre.lower()
    nombre = nombre.translate(str.maketrans("", "", string.punctuation))
    tokens = nltk.word_tokenize(nombre, language="spanish")
    tokens_limpios = [t for t in tokens if t not in stop_words and len(t) >= 2]
    return " ".join(tokens_limpios)


def predecir_precio(nombre, marca, categoria, tfidf, svd, kmeans, scaler, nn, meta, stop_words):
    # 1. NLP
    nombre_limpio = preprocesar_nombre(nombre, stop_words)
    vec_tfidf = tfidf.transform([nombre_limpio])
    
    # 2. SVD + Normalización
    vec_reducido = svd.transform(vec_tfidf)
    from sklearn.preprocessing import normalize
    vec_final = normalize(vec_reducido, norm="l2")
    
    # 3. Cluster ID
    cluster_id = kmeans.predict(vec_final)[0]
    
    # 4. Preparar características para la ANN (One-Hot)
    # Debemos recrear el DataFrame con las columnas exactas que la red espera
    feature_names = meta["feature_names"]
    input_df = pd.DataFrame(columns=feature_names)
    input_df.loc[0] = 0.0 # Inicializar en 0
    
    # Activar las columnas correspondientes
    col_marca = f"marca_{marca}"
    col_cat   = f"categoria_{categoria}"
    col_cls   = f"cluster_id_{cluster_id}"
    
    found = False
    if col_marca in input_df.columns:
        input_df.loc[0, col_marca] = 1.0
        found = True
    if col_cat in input_df.columns:
        input_df.loc[0, col_cat] = 1.0
        found = True
    if col_cls in input_df.columns:
        input_df.loc[0, col_cls] = 1.0
        found = True
    
    if not found:
        print("⚠️ Advertencia: Algunos atributos no coinciden con los datos de entrenamiento.")

    # 5. Escalar y Predecir
    input_scaled = scaler.transform(input_df)
    precio_pred  = nn.predict(input_scaled.astype(np.float32), verbose=0)[0][0]
    
    return float(precio_pred), cluster_id


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*60)
    print("      SISTEMA INTERACTIVO DE PREDICCIÓN DE PRECIOS")
    print("             Radar de Precios - Grupo Almerco")
    print("="*60 + "\n")

    tfidf, svd, kmeans, scaler, nn, meta, stop_words = cargar_recursos()
    
    print("\n✅ Recursos cargados correctamente.")
    print(f"   Marcas conocidas    : {', '.join(meta['marcas'][:6])} …")
    print(f"   Categorías conocidas: {', '.join(meta['categorias'])}")

    while True:
        print("\n" + "-"*40)
        print(" INGRESE LOS DATOS DEL PRODUCTO (o 'salir'):")
        
        nombre = input(" > Nombre del producto: ").strip()
        if nombre.lower() == 'salir': break
        
        marca = input(" > Marca del producto : ").strip()
        cat   = input(" > Categoría (ej: Laptops, Monitores, Auriculares, Teclados, Ratones): ").strip()

        if not nombre or not marca or not cat:
            print("❌ Error: Todos los campos son obligatorios.")
            continue

        try:
            precio, cluster = predecir_precio(nombre, marca, cat, tfidf, svd, kmeans, scaler, nn, meta, stop_words)
            
            print("\n" + "── RESULTADO DE LA IA ────────────────────────")
            print(f"   ID de Clúster detectado: {cluster}")
            print(f"   PRECIO ESTIMADO MERCADO: S/ {precio:,.2f}")
            print("   ─────────────────────────────────────────────")
            
        except Exception as e:
            print(f"❌ Ocurrió un error en la predicción: {e}")

    print("\n👋 ¡Gracias por usar el Radar de Precios de Almerco!")


if __name__ == "__main__":
    main()
