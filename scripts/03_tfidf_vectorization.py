"""
============================================================
PR #3 – Vectorización TF-IDF de Nombres de Productos
         (Texto como Álgebra Lineal)
============================================================
Autor  : Radar de Precios – Grupo Almerco
Fecha  : 2026-03-11

OBJETIVO
--------
Convertir la columna "nombre" del dataset en una MATRIZ NUMÉRICA
(TF-IDF) que permite comparar productos textualmente distintos
pero que se refieren al mismo artículo físico.

FUNDAMENTO MATEMÁTICO
---------------------

1. TOKENIZACIÓN (NLTK)
   Dividir cada nombre en tokens (palabras / n-gramas).
   Ejemplo:
       "Monitor LG 24 pulgadas IPS" → ["monitor", "lg", "24", "pulgadas", "ips"]

2. STOPWORDS
   Eliminar palabras vacías ("de", "el", "y", "para"…) que no aportan
   significado al producto.

3. TF – Term Frequency
       TF(t, d) = (nº veces que aparece t en d) / (nº total palabras en d)
   Mide qué tan relevante es un término DENTRO del documento.

4. IDF – Inverse Document Frequency
       IDF(t) = log( N / df(t) )
   Donde:
       N    = número total de productos (documentos)
       df(t)= número de productos que contienen el término t
   Penaliza términos muy frecuentes en todos los productos (poca información).

5. TF-IDF
       TF-IDF(t, d) = TF(t, d) × IDF(t)
   Peso final del término t en el documento d.  Términos que son
   frecuentes en el documento pero raros globalmente → peso alto.

6. SIMILITUD COSENO
   Cada producto queda representado como un VECTOR en un espacio de R^V
   (V = tamaño del vocabulario).  La similitud entre dos productos A y B:

       cos(θ) = (A · B) / (||A|| × ||B||)

   → cos(θ) ≈ 1.0 : mismos productos (ángulo ≈ 0°)
   → cos(θ) ≈ 0.0 : productos completamente distintos (ángulo ≈ 90°)

   EJEMPLO CONCRETO:
       "Monitor LG 24 pulgadas IPS"  → vector A
       "LG 24 IPS Full HD"           → vector B
       cos(A, B) ≈ 0.72  → MISMO PRODUCTO (supera umbral 0.5)

USO
---
    python scripts/03_tfidf_vectorization.py

ENTRADAS
--------
    data/productos_limpios.csv

SALIDAS
-------
    outputs/matriz_tfidf.npz         ← Matriz dispersa TF-IDF serializada
    outputs/vocabulario.txt          ← Vocabulario construido
    outputs/similitudes_ejemplo.csv  ← Pares de productos similares (demo)
============================================================
"""

import os
import sys
import string

import nltk
import numpy as np
import pandas as pd
import joblib
from scipy.sparse import save_npz
from scipy.sparse.linalg import norm as sparse_norm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────
INPUT_PATH      = "data/productos_limpios.csv"
OUTPUT_DIR      = "outputs"
NPZ_PATH        = f"{OUTPUT_DIR}/matriz_tfidf.npz"
VECTORIZER_PATH = f"models/tfidf_vectorizer.joblib"
VOCAB_PATH      = f"{OUTPUT_DIR}/vocabulario.txt"
SIM_PATH        = f"{OUTPUT_DIR}/similitudes_ejemplo.csv"

COL_NOMBRE  = "nombre"
COL_CAT     = "categoria"
UMBRAL_SIM  = 0.50          # similitud coseno mínima para "mismo producto"
MAX_PARES   = 30            # pares a incluir en el CSV de demostración


# ─────────────────────────────────────────────────────────────
# NLTK – Descargar recursos necesarios
# ─────────────────────────────────────────────────────────────
def descargar_nltk():
    """Descarga recursos NLTK si no están disponibles."""
    recursos = ["punkt_tab", "stopwords"]
    for recurso in recursos:
        try:
            nltk.data.find(f"tokenizers/{recurso}" if "punkt" in recurso
                           else f"corpora/{recurso}")
        except LookupError:
            print(f"  ↓ Descargando NLTK: {recurso} …")
            nltk.download(recurso, quiet=True)


# ─────────────────────────────────────────────────────────────
# FUNCIONES
# ─────────────────────────────────────────────────────────────

def preprocesar_texto(texto: str, stopwords_es: set) -> str:
    """
    Preprocesa un nombre de producto aplicando:
      1. Minúsculas
      2. Eliminación de puntuación
      3. Tokenización con NLTK word_tokenize
      4. Eliminación de stopwords en español e inglés
      5. Filtro: mantener solo tokens con longitud ≥ 2

    Parámetros
    ----------
    texto        : str   Nombre original del producto.
    stopwords_es : set   Conjunto de stopwords en español + inglés.

    Retorna
    -------
    str : Texto preprocesado listo para TF-IDF.
    """
    texto = texto.lower()

    # Eliminar puntuación
    texto = texto.translate(str.maketrans("", "", string.punctuation))

    # Tokenizar con NLTK
    tokens = nltk.word_tokenize(texto, language="spanish")

    # Filtrar stopwords y tokens muy cortos
    tokens_limpios = [t for t in tokens if t not in stopwords_es and len(t) >= 2]

    return " ".join(tokens_limpios)


def construir_matriz_tfidf(textos: list[str]) -> tuple:
    """
    Construye la matriz TF-IDF usando scikit-learn (internamente usa las
    fórmulas de SciPy/NumPy), con parámetros documentados:

        TF(t, d)     = count(t, d) / total_terms(d)
        IDF(t)       = log((1 + N) / (1 + df(t))) + 1   ← suavizado sklearn
        TF-IDF(t, d) = TF(t, d) × IDF(t)

    El resultado se L2-normaliza: ||vector|| = 1
    Esto hace que la similitud coseno sea solo el producto punto.

    Parámetros
    ----------
    textos : list de str   Nombres de productos preprocesados.

    Retorna
    -------
    (matriz, vectorizador) : tuple
        matriz       : scipy.sparse.csr_matrix  forma (n_productos, n_términos)
        vectorizador : TfidfVectorizer ajustado
    """
    vectorizador = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),     # unigramas + bigramas para capturar "16 gb", "full hd"
        min_df=2,               # ignorar términos que aparecen en < 2 productos
        max_df=0.85,            # ignorar términos ultra-frecuentes (>85% de docs)
        sublinear_tf=True,      # aplicar TF = 1 + log(TF) para suavizar frecuencias altas
        norm="l2",              # normalización L2 → ||vector|| = 1
    )
    matriz = vectorizador.fit_transform(textos)
    return matriz, vectorizador


def calcular_similitud_coseno_manual(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Calcula la similitud coseno entre dos vectores densos manualmente
    para demostrar la fórmula matemática:

        cos(θ) = (A · B) / (||A|| × ||B||)

    Donde:
        A · B   = producto punto (suma de productos elemento a elemento)
        ||A||   = norma euclidiana = sqrt(Σ aᵢ²)

    Parámetros
    ----------
    vec_a, vec_b : np.ndarray   Vectores TF-IDF densos.

    Retorna
    -------
    float : similitud coseno en [0, 1]
    """
    producto_punto   = np.dot(vec_a, vec_b)          # A · B
    norma_a          = np.linalg.norm(vec_a)          # ||A||
    norma_b          = np.linalg.norm(vec_b)          # ||B||

    if norma_a == 0 or norma_b == 0:
        return 0.0                                    # vector nulo → sin similitud

    return float(producto_punto / (norma_a * norma_b))


def encontrar_pares_similares(
    df: pd.DataFrame,
    matriz,
    umbral: float = UMBRAL_SIM,
    max_pares: int = MAX_PARES,
) -> pd.DataFrame:
    """
    Calcula la similitud coseno entre todos los pares de productos y
    retorna los que superan el umbral (posibles duplicados / variantes).

    Usa la matriz de similitud completa:
        S = M × Mᵀ   (producto punto entre filas, ya normalizadas L2)

    Parámetros
    ----------
    df        : DataFrame con columna 'nombre' y 'categoria'
    matriz    : Matriz TF-IDF sparse (n × V)
    umbral    : Similitud mínima para considerarse el mismo producto
    max_pares : Número máximo de pares a retornar

    Retorna
    -------
    DataFrame con columnas: nombre_a, nombre_b, categoria_a, categoria_b, similitud
    """
    # Calcular matriz de similitudes (n × n) por bloques para no saturar RAM
    sim_matrix = cosine_similarity(matriz, dense_output=True)

    pares = []
    n = sim_matrix.shape[0]

    for i in range(n):
        for j in range(i + 1, n):      # triángulo superior (evitar duplicados)
            sim = sim_matrix[i, j]
            if sim >= umbral:
                pares.append({
                    "nombre_a":    df[COL_NOMBRE].iloc[i],
                    "nombre_b":    df[COL_NOMBRE].iloc[j],
                    "categoria_a": df[COL_CAT].iloc[i],
                    "categoria_b": df[COL_CAT].iloc[j],
                    "similitud":   round(float(sim), 4),
                })
            if len(pares) >= max_pares * 10:
                break
        if len(pares) >= max_pares * 10:
            break

    df_pares = (
        pd.DataFrame(pares)
        .sort_values("similitud", ascending=False)
        .head(max_pares)
        .reset_index(drop=True)
    )
    return df_pares


def demostrar_similitud_manual(df: pd.DataFrame, matriz, vectorizador, n: int = 3):
    """
    Muestra N ejemplos concretos de similitud coseno calculada manualmente
    (con la fórmula explícita) para documentar el proceso matemático.
    """
    print("\n── Demo: Similitud Coseno Manual (fórmula A·B / ||A||×||B||) ──────\n")

    sim_matrix = cosine_similarity(matriz, dense_output=True)
    np.fill_diagonal(sim_matrix, 0)     # excluir auto-similitud

    # Tomar los N pares de mayor similitud de forma determinista
    indices = np.unravel_index(
        np.argsort(sim_matrix, axis=None)[::-1][:n * 2], sim_matrix.shape
    )
    vistos = set()
    count  = 0

    for i, j in zip(indices[0], indices[1]):
        par = frozenset([i, j])
        if par in vistos or i == j:
            continue
        vistos.add(par)

        # Vectores densos
        vec_a = matriz[i].toarray().flatten()
        vec_b = matriz[j].toarray().flatten()

        sim_manual = calcular_similitud_coseno_manual(vec_a, vec_b)
        sim_sklearn = sim_matrix[i, j]

        print(f"  Producto A : {df[COL_NOMBRE].iloc[i]}")
        print(f"  Producto B : {df[COL_NOMBRE].iloc[j]}")
        print(f"  cos(θ) manual  = A·B / (||A||×||B||) = {sim_manual:.6f}")
        print(f"  cos(θ) sklearn = {sim_sklearn:.6f}  {'✅ coincide' if abs(sim_manual - sim_sklearn) < 1e-4 else '⚠️ diferencia'}")
        print(f"  {'→ POSIBLE MISMO PRODUCTO' if sim_manual >= UMBRAL_SIM else '→ Productos distintos'}\n")

        count += 1
        if count >= n:
            break


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    # 1. Verificar dataset
    if not os.path.exists(INPUT_PATH):
        print(f"❌ No se encontró '{INPUT_PATH}'.")
        print("   Ejecuta primero: python scripts/01_outlier_cleaning.py")
        sys.exit(1)

    # 2. Descargar recursos NLTK
    print("📦 Verificando recursos NLTK …")
    descargar_nltk()

    from nltk.corpus import stopwords

    stopwords_es = set(stopwords.words("spanish")) | set(stopwords.words("english"))
    print(f"   Stopwords cargadas: {len(stopwords_es)} términos\n")

    # 3. Cargar dataset
    print(f"📥 Cargando dataset: {INPUT_PATH} …")
    df = pd.read_csv(INPUT_PATH, encoding="utf-8")
    print(f"   {len(df)} productos · {df[COL_CAT].nunique()} categorías\n")

    # 4. Preprocesar nombres
    print("🔤 Preprocesando nombres (tokenización + stopwords) …")
    df["nombre_preprocesado"] = df[COL_NOMBRE].apply(
        lambda x: preprocesar_texto(str(x), stopwords_es)
    )

    # Muestra 5 ejemplos del preprocesamiento
    print("\n   Ejemplos de preprocesamiento:")
    print(f"   {'ORIGINAL':<50} → {'PREPROCESADO'}")
    print("   " + "-" * 70)
    for _, row in df.head(5).iterrows():
        print(f"   {row[COL_NOMBRE]:<50} → {row['nombre_preprocesado']}")

    # 5. Construir Matriz TF-IDF
    print("\n📐 Construyendo Matriz TF-IDF …")
    textos = df["nombre_preprocesado"].tolist()
    matriz, vectorizador = construir_matriz_tfidf(textos)

    vocab = vectorizador.get_feature_names_out()
    print(f"   Forma de la matriz : {matriz.shape[0]} productos × {matriz.shape[1]} términos")
    print(f"   Densidad           : {matriz.nnz / (matriz.shape[0] * matriz.shape[1]) * 100:.2f} %")
    print(f"   Vocabulario (top 20): {', '.join(vocab[:20])}")

    # 6. Demostración matemática de similitud coseno
    demostrar_similitud_manual(df, matriz, vectorizador, n=3)

    # 7. Exportar Matriz TF-IDF y Vectorizador
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs("models", exist_ok=True)
    save_npz(NPZ_PATH, matriz)
    joblib.dump(vectorizador, VECTORIZER_PATH)
    print(f"💾 Matriz TF-IDF guardada    : {NPZ_PATH}")
    print(f"💾 Vectorizador TF-IDF guardado: {VECTORIZER_PATH}")

    # 8. Exportar vocabulario
    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        for term in vocab:
            f.write(term + "\n")
    print(f"💾 Vocabulario guardado  : {VOCAB_PATH}  ({len(vocab)} términos)")

    # 9. Encontrar y exportar pares similares (demo para el PR)
    print(f"\n🔍 Buscando pares similares (umbral coseno ≥ {UMBRAL_SIM}) …")
    df_pares = encontrar_pares_similares(df, matriz)
    df_pares.to_csv(SIM_PATH, index=False, encoding="utf-8")
    print(f"💾 Pares similares guardados: {SIM_PATH}  ({len(df_pares)} pares)\n")

    print("✅ PR #3 completado — Matriz TF-IDF lista para el Clustering del PR #4.\n")


if __name__ == "__main__":
    main()
