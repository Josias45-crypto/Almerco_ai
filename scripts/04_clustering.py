"""
============================================================
PR #4 – Agrupación No Supervisada (Clustering)
         K-Means sobre Matriz TF-IDF
============================================================
Autor  : Radar de Precios – Grupo Almerco
Fecha  : 2026-03-11

OBJETIVO
--------
Usar la matriz TF-IDF del PR #3 como entrada a un algoritmo de
clustering K-Means para que la máquina descubra automáticamente
qué productos son variaciones del mismo artículo físico, aunque
tengan nombres distintos.

FUNDAMENTO MATEMÁTICO
---------------------

1. K-MEANS – FUNCIÓN OBJETIVO
   Minimizar la suma de distancias euclidianas cuadradas (WCSS) de
   cada punto a su centroide más cercano:

       J = Σₖ Σᵢ∈Cₖ ||xᵢ - μₖ||²

   Donde:
       xᵢ = vector TF-IDF del producto i
       μₖ = centroide del clúster k (media de sus vectores)
       Cₖ = conjunto de productos asignados al clúster k

2. ALGORITMO DE LLOYD (iteración K-Means)
   Repetir hasta convergencia:
     a) ASIGNACIÓN  : cₖ = argmin_k ||xᵢ - μₖ||²
     b) ACTUALIZACIÓN: μₖ = (1/|Cₖ|) Σᵢ∈Cₖ xᵢ

3. ELBOW METHOD – ELEGIR K ÓPTIMO
   Graficar WCSS (inercia) vs K.  El "codo" de la curva indica el K
   donde añadir más clusters deja de reducir significativamente el WCSS.

4. SILHOUETTE SCORE – VALIDAR LA CALIDAD
   Para cada punto i:
       a(i) = distancia media al resto de puntos en el mismo clúster
       b(i) = distancia media mínima a puntos de otro clúster

       s(i) = (b(i) - a(i)) / max(a(i), b(i))   ∈ [-1, 1]

   Silhouette score global = media de s(i).
   → Valores cercanos a 1 indican clústeres densos y bien separados.

USO
---
    python scripts/04_clustering.py

ENTRADAS
--------
    data/productos_limpios.csv         (PR #1)
    outputs/matriz_tfidf.npz           (PR #3)

SALIDAS
-------
    data/productos_con_clusters.csv    ← Dataset con columna cluster_id
    outputs/04_elbow_method.png        ← Gráfico del Elbow Method
    outputs/04_silhouette_scores.png   ← Silhouette score por K
============================================================
"""

import os
import sys
import warnings
import joblib

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.sparse import load_npz
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore", category=UserWarning)

# ─────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────
INPUT_CSV   = "data/productos_limpios.csv"
INPUT_NPZ   = "outputs/matriz_tfidf.npz"
OUTPUT_CSV  = "data/productos_con_clusters.csv"
SVD_PATH    = "models/svd_reducer.joblib"
KMEANS_PATH = "models/kmeans_model.joblib"
OUTPUT_DIR  = "outputs"

K_MIN, K_MAX  = 2, 20       # rango de K a evaluar en el Elbow Method
K_DEFAULT     = 8            # usado si el elbow no es claro
RANDOM_STATE  = 42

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

def reducir_dimensionalidad(matriz, n_componentes: int = 100):
    """
    Aplica Truncated SVD (equivalente a PCA para matrices dispersas)
    para reducir la dimensión de la matriz TF-IDF.

    Por qué reducir:
    - K-Means en alta dimensión sufre la "maldición de la dimensionalidad":
      las distancias euclidianas pierden significado.
    - SVD proyecta a un espacio de menor dimensión (espacio semántico latente)
      preservando la mayor varianza.

    Descomposición SVD:
        M ≈ U × Σ × Vᵀ
    Usamos las primeras `n_componentes` columnas de U × Σ.

    Parámetros
    ----------
    matriz        : scipy.sparse.csr_matrix   Matriz TF-IDF dispersa.
    n_componentes : int                       Dimensiones objetivo.

    Retorna
    -------
    np.ndarray de forma (n_productos, n_componentes), L2-normalizado.
    """
    n_comp_real = min(n_componentes, matriz.shape[1] - 1, matriz.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_comp_real, random_state=RANDOM_STATE)
    matriz_reducida = svd.fit_transform(matriz)
    varianza_explicada = svd.explained_variance_ratio_.sum()
    print(f"   SVD: {n_comp_real} componentes explican {varianza_explicada*100:.1f}% de la varianza")

    # L2-normalizar para que la distancia euclidiana ≈ distancia coseno
    return normalize(matriz_reducida, norm="l2"), svd


def calcular_elbow(X: np.ndarray) -> tuple[list, list]:
    """
    Calcula la inercia (WCSS) y el silhouette score para K ∈ [K_MIN, K_MAX].

    WCSS (Within-Cluster Sum of Squares):
        J(K) = Σₖ Σᵢ∈Cₖ ||xᵢ - μₖ||²

    Un K óptimo es aquel donde la curva J(K) forma un "codo":
    disminución de J grande antes del K, pequeña después.

    Parámetros
    ----------
    X : np.ndarray   Matriz reducida y normalizada (n × d).

    Retorna
    -------
    (inercias, silhouettes) : listas paralelas indexadas por K.
    """
    inercias    = []
    silhouettes = []
    ks          = range(K_MIN, K_MAX + 1)

    print(f"\n   Evaluando K = {K_MIN} … {K_MAX}:")
    for k in ks:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X)
        inercias.append(km.inertia_)

        # Silhouette score requiere al menos 2 clústeres
        sil = silhouette_score(X, labels, sample_size=min(300, len(X)))
        silhouettes.append(sil)
        print(f"     K={k:>2}  WCSS={km.inertia_:>10.2f}  Silhouette={sil:.4f}")

    return list(ks), inercias, silhouettes


def elegir_k_optimo(ks: list, inercias: list, silhouettes: list) -> int:
    """
    Determina el K óptimo usando la primera diferencia de la inercia.
    El "codo" es el punto donde la segunda derivada (cambio del cambio)
    es máxima, equivalente a donde la reducción de WCSS deja de ser
    significativa.

    Método numérico:
        Δ¹J(k) = J(k-1) - J(k)               1ª diferencia
        Δ²J(k) = Δ¹J(k-1) - Δ¹J(k)          2ª diferencia (curvatura)
        k* = argmax Δ²J(k)

    Retorna k* (int).
    """
    diff1 = np.diff(inercias)           # 1ª diferencia: reducción entre K y K+1
    diff2 = np.diff(diff1)              # 2ª diferencia: aceleración de la reducción
    codo_idx = np.argmax(diff2) + 1     # +1 porque diff2 tiene 2 menos que ks
    k_optimo = ks[codo_idx]
    print(f"\n   🔍 K óptimo por 2ª diferencia de WCSS: K = {k_optimo}")
    print(f"   🔍 K de máximo Silhouette Score       : K = {ks[silhouettes.index(max(silhouettes))]}")
    return k_optimo


def graficar_elbow_silhouette(ks, inercias, silhouettes, k_opt):
    """Genera gráfico con Elbow Method y Silhouette Score en dos ejes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(PALETA["fondo"])

    for ax in [ax1, ax2]:
        ax.set_facecolor(PALETA["panel"])

    # ── Elbow Method ──
    ax1.plot(ks, inercias, "o-", color=PALETA["acento"], linewidth=2.5, ms=7, label="WCSS (Inercia)")
    ax1.axvline(x=k_opt, color=PALETA["media"], linewidth=2.5, linestyle="--",
                label=f"K óptimo = {k_opt}")
    ax1.set_title("Elbow Method — WCSS vs K", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Número de Clústeres (K)")
    ax1.set_ylabel("WCSS — Σ ||xᵢ - μₖ||²")
    ax1.legend()
    ax1.tick_params(labelsize=9)

    # ── Silhouette Score ──
    colors = [PALETA["media"] if k == k_opt else PALETA["line"] for k in ks]
    ax2.bar(ks, silhouettes, color=colors, alpha=0.85, edgecolor=PALETA["grid"])
    ax2.axvline(x=k_opt, color=PALETA["media"], linewidth=2.5, linestyle="--",
                label=f"K óptimo = {k_opt}")
    ax2.set_title("Silhouette Score vs K", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Número de Clústeres (K)")
    ax2.set_ylabel("Silhouette Score  s(i) ∈ [-1, 1]")
    ax2.legend()
    ax2.tick_params(labelsize=9)

    plt.suptitle("📊 Selección de K Óptimo — Radar de Precios · Grupo Almerco",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/04_elbow_silhouette.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 Guardado: {path}")


def entrenar_kmeans_final(X: np.ndarray, k: int) -> np.ndarray:
    """
    Entrena K-Means con el K óptimo y retorna las etiquetas de clúster.

    Algoritmo de Lloyd (implementado en sklearn):
    1. Inicialización: k-means++ (inicializa centroides maximizando distancia)
    2. Asignación    : cada punto al centroide más cercano
    3. Actualización : centroide ← media de su clúster
    4. Repetir 2-3 hasta convergencia (cambio de etiquetas = 0)

    Parámetros
    ----------
    X : np.ndarray   Datos de entrada (n × d).
    k : int          Número de clústeres.

    Retorna
    -------
    np.ndarray de etiquetas (cluster_id) de forma (n,).
    """
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10, max_iter=300)
    labels = km.fit_predict(X)
    inercia_final = km.inertia_
    print(f"\n   K-Means final: K={k}, Inercia={inercia_final:.2f}, "
          f"Iteraciones={km.n_iter_}")
    return labels, km


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    # 1. Verificar entradas
    for path in [INPUT_CSV, INPUT_NPZ]:
        if not os.path.exists(path):
            print(f"❌ No se encontró '{path}'. Revisa PRs anteriores.")
            sys.exit(1)

    # 2. Cargar datos
    print(f"📥 Cargando dataset : {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV, encoding="utf-8")
    print(f"📥 Cargando matriz  : {INPUT_NPZ}")
    matriz = load_npz(INPUT_NPZ)
    print(f"   Matriz TF-IDF: {matriz.shape[0]} productos × {matriz.shape[1]} términos\n")

    # 3. Reducción de dimensionalidad (SVD)
    print("🔬 Reduciendo dimensionalidad con SVD (Latent Semantic Analysis) …")
    X, svd_model = reducir_dimensionalidad(matriz, n_componentes=100)

    # 4. Elbow Method + Silhouette Score para elegir K
    print("\n📊 Calculando Elbow Method y Silhouette Score …")
    ks, inercias, silhouettes = calcular_elbow(X)
    k_opt = elegir_k_optimo(ks, inercias, silhouettes)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    graficar_elbow_silhouette(ks, inercias, silhouettes, k_opt)

    # 5. Entrenar K-Means final
    print(f"\n🤖 Entrenando K-Means con K = {k_opt} …")
    labels, km = entrenar_kmeans_final(X, k=k_opt)

    # 6. Agregar cluster_id al DataFrame
    df["cluster_id"] = labels

    # 7. Guardar Modelos (SVD y K-Means) para inferencia
    os.makedirs("models", exist_ok=True)
    joblib.dump(svd_model, SVD_PATH)
    joblib.dump(km, KMEANS_PATH)
    print(f"💾 Reductor SVD guardado : {SVD_PATH}")
    print(f"💾 Modelo KMeans guardado: {KMEANS_PATH}")

    # Estadísticos por clúster
    print("\n── Resumen de Clústeres ─────────────────────────────────────────\n")
    print(f"  {'cluster_id':>10} {'n_productos':>12} {'categorias_dominantes'}")
    print("  " + "-" * 60)
    for cid, grp in df.groupby("cluster_id"):
        cats = grp["categoria"].value_counts().head(2).to_dict()
        cats_str = ", ".join([f"{k}({v})" for k, v in cats.items()])
        print(f"  {cid:>10} {len(grp):>12}   {cats_str}")

    # 7. Demo: mostrar variaciones agrupadas (ej. Monitores)
    print("\n── Ejemplo: Variantes del mismo producto agrupadas bajo el mismo cluster_id ──\n")
    cat_demo = "Monitores"
    df_demo = df[df["categoria"] == cat_demo][["nombre", "precio", "cluster_id"]]
    print(df_demo.sort_values("cluster_id").head(15).to_string(index=False))

    # 8. Exportar CSV con cluster_id
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\n💾 Dataset con clusters guardado: {OUTPUT_CSV}")
    print("✅ PR #4 completado — Agrupación no supervisada lista para PR #5.\n")


if __name__ == "__main__":
    main()
