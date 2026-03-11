"""
============================================================
PR #5 – Predicción de Tendencias de Precio (Regresión)
         Red Neuronal Secuencial con TensorFlow/Keras
============================================================
Autor  : Radar de Precios – Grupo Almerco
Fecha  : 2026-03-11

OBJETIVO
--------
Construir y entrenar una Red Neuronal Artificial (ANN) que pueda
predecir el precio óptimo de un producto basándose en sus
características principales: Marca, Categoría y ID de Clúster.

FUNDAMENTO MATEMÁTICO
---------------------

1. ARQUITECTURA SEQUENTIAL (ANN)
   La red procesa la información en capas densas (fully connected):
       h1 = g(W1 * x + b1)
       h2 = g(W2 * h1 + b2)
       y_pred = W3 * h2 + b3

   Donde:
     x = vector de entrada (One-Hot Encoded)
     W = matriz de pesos (sinapsis)
     b = sesgo (bias)
     g = función de activación ReLu(z) = max(0, z)

2. FUNCIÓN DE PÉRDIDA (LOSS FUNCTION) – MSE
   Como es un problema de REGRESIÓN, buscamos minimizar el Error
   Cuadrático Medio:

       MSE = (1/N) * Σ (y_real - y_pred)²

3. OPTIMIZADOR ADAM
   Utiliza el descenso de gradiente estocástico controlado por un
   momento adaptativo para actualizar los pesos:

       W_t+1 = W_t - η * m_hat / (sqrt(v_hat) + ε)

4. MÉTRICA MAE (Mean Absolute Error)
   Indica en promedio cuántos soles (S/) se equivoca la red.

USO
---
    python scripts/05_price_prediction.py

ENTRADAS
--------
    data/productos_con_clusters.csv   (PR #4)

SALIDAS
-------
    models/price_predictor.keras      ← Modelo exportado
    outputs/05_training_history.png   ← Curva de aprendizaje
============================================================
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input

# ─────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────
INPUT_CSV   = "data/productos_con_clusters.csv"
MODEL_PATH  = "models/price_predictor.keras"
SCALER_PATH = "models/scaler.joblib"
META_PATH   = "models/metadata.json"
OUTPUT_DIR  = "outputs"

RANDOM_STATE = 42
TEST_SIZE    = 0.2
EPOCHS       = 100
BATCH_SIZE   = 16

PALETA = {
    "fondo":  "#0F1117", "panel":  "#1A1D2E",
    "acento": "#7C3AED", "media":  "#EF4444",
    "texto":  "#E2E8F0", "grid":   "#2D3748",
    "line":   "#06B6D4",
}

plt.rcParams.update({
    "figure.facecolor": PALETA["fondo"], "axes.facecolor": PALETA["panel"],
    "axes.edgecolor":   PALETA["grid"],  "axes.labelcolor": PALETA["texto"],
    "xtick.color":      PALETA["texto"], "ytick.color":     PALETA["texto"],
    "text.color":       PALETA["texto"], "grid.color":      PALETA["grid"],
    "grid.alpha": 0.4,
})


# ─────────────────────────────────────────────────────────────
# FUNCIONES
# ─────────────────────────────────────────────────────────────

def preparar_datos(df: pd.DataFrame):
    """
    Convierte variables categóricas en numéricas (One-Hot) y escala
    el objetivo o las entradas si es necesario.

    Características (X): Marca, Categoria, Cluster_id.
    Objetivo (y): Precio.
    """
    # 1. Feature Engineering: One-Hot Encoding
    # Tratamos cluster_id como categoría, no como número secuencial
    df["cluster_id"] = df["cluster_id"].astype(str)

    features = ["marca", "categoria", "cluster_id"]
    X = pd.get_dummies(df[features], drop_first=False)
    y = df["precio"].values

    print(f"   Variables generadas (Input Dim): {X.shape[1]}")

    # 2. Split Train/Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # 3. Escalamiento de X (Opcional para One-Hot pero recomendado para redes)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Convertir a float32 para TF
    X_train_scaled = X_train_scaled.astype(np.float32)
    X_test_scaled  = X_test_scaled.astype(np.float32)
    y_train = y_train.astype(np.float32)
    y_test  = y_test.astype(np.float32)

    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns, scaler


def construir_modelo(input_dim: int):
    """
    Arquitectura de la Red Neuronal Artificial (ANN).

    - Capa de Entrada: input_dim neuronas.
    - Oculta 1: 64 neuronas, activación ReLu.
    - Dropout : 20% para prevenir overfitting.
    - Oculta 2: 32 neuronas, activación ReLu.
    - Salida   : 1 neurona (regresión lineal: predice el precio).
    """
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(16, activation="relu"),
        Dense(1)  # Una sola neurona sin activación para precio directo
    ])

    model.compile(
        optimizer="adam",
        loss="mse",      # Error Cuadrático Medio
        metrics=["mae"]  # Error Absoluto Medio (interpretación en S/)
    )

    return model


def graficar_historial(history):
    """Genera gráfico de pérdida y error durante el entrenamiento."""
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(PALETA["fondo"])
    ax.set_facecolor(PALETA["panel"])

    ax.plot(history.history["loss"], label="Train MSE", color=PALETA["acento"], linewidth=2)
    ax.plot(history.history["val_loss"], label="Val MSE", color=PALETA["line"], linewidth=2)

    ax.set_title("📉 Historial de Entrenamiento (Loss)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("MSE (Soles al cuadrado)")
    ax.legend()

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/05_training_history.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  💾 Guardado: {path}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    # 1. Verificar entrada
    if not os.path.exists(INPUT_CSV):
        print(f"❌ No se encontró '{INPUT_CSV}'. Ejecuta PR #4.")
        sys.exit(1)

    # 2. Cargar y preparar datos
    print(f"📥 Cargando datos agrupados: {INPUT_CSV} …")
    df = pd.read_csv(INPUT_CSV)

    X_train, X_test, y_train, y_test, feature_names, scaler = preparar_datos(df)

    # 3. Construir modelo
    print("\n🏗️ Construyendo Red Neuronal Artificial (ANN) …")
    model = construir_modelo(input_dim=X_train.shape[1])
    model.summary()

    # 4. Entrenar
    print(f"\n🧠 Entrenando durante {EPOCHS} épocas …")
    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0  # Silencioso
    )

    # 5. Evaluar
    print("\n🧪 Evaluando modelo en datos de test …")
    eval_res = model.evaluate(X_test, y_test, verbose=0)
    print(f"   MSE final : {eval_res[0]:.2f}")
    print(f"   MAE final : {eval_res[1]:.2f} S/  (Error promedio en soles)")

    # 6. Guardar Gráficos, Modelo y Metadatos
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    graficar_historial(history)
    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    
    metadata = {
        "feature_names": list(feature_names),
        "categorias": list(df["categoria"].unique()),
        "marcas": list(df["marca"].unique())
    }
    with open(META_PATH, "w") as f:
        json.dump(metadata, f)

    print(f"💾 Modelo guardado en: {MODEL_PATH}")
    print(f"💾 Scaler guardado en: {SCALER_PATH}")
    print(f"💾 Metadatos guardados en: {META_PATH}")

    # 7. Una prediccion de ejemplo
    y_pred = model.predict(X_test[:5], verbose=0).flatten()
    print("\n── Ejemplo de Predicciones ───────────────────────────\n")
    print(f"   {'Real (S/)':>12} | {'Predicho (S/)':>12} | {'Diferencia (S/)'}")
    print("   " + "-" * 50)
    for real, pred in zip(y_test[:5], y_pred):
        print(f"   {real:>12.2f} | {pred:>12.2f} | {abs(real-pred):>12.2f}")

    print("\n✅ PR #5 completado — Sistema de Radar de Precios Finalizado.\n")


if __name__ == "__main__":
    main()
