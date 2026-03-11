"""
============================================================
PR #1 – Limpieza Estadística de Outliers por Categoría
============================================================
Autor  : Radar de Precios – Grupo Almerco
Fecha  : 2026-03-11

OBJETIVO
--------
Cargar el dataset de productos tecnológicos y eliminar automáticamente
cualquier fila cuyo precio se aleje más de 3 desviaciones estándar (σ)
de la media (μ) de su categoría.

FUNDAMENTO MATEMÁTICO
---------------------
Para cada categoría se calculan dos estadísticos:

  Media:
      μ = (1/N) * Σ xᵢ      para i = 1..N

  Desviación estándar (poblacional):
      σ = √[ (1/N) * Σ(xᵢ - μ)² ]

La "Regla Empírica" (o Regla 68-95-99.7) establece que, en una
distribución normal, el 99.73 % de los datos cae dentro del intervalo
[μ - 3σ, μ + 3σ].  Cualquier precio fuera de ese rango se considera
un outlier estadístico y se elimina.

  Condición de retención:
      |precio - μ| ≤ 3σ
      ⟺  (precio - μ) / σ ∈ [-3, 3]     (z-score ∈ [-3, 3])

USO
---
    python scripts/01_outlier_cleaning.py

ENTRADAS
--------
    data/productos_tecnologicos.csv

SALIDAS
-------
    data/productos_limpios.csv  →  Dataset sin outliers
    (stdout)                    →  Reporte estadístico por categoría
============================================================
"""

import numpy as np
import pandas as pd
import os
import sys

# ─────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────
INPUT_PATH  = "data/productos_tecnologicos.csv"
OUTPUT_PATH = "data/productos_limpios.csv"
UMBRAL_Z    = 3.0          # desviaciones estándar máximas permitidas
COL_PRECIO  = "precio"
COL_CAT     = "categoria"


# ─────────────────────────────────────────────────────────────
# FUNCIONES
# ─────────────────────────────────────────────────────────────

def calcular_estadisticos(serie: pd.Series) -> dict:
    """
    Calcula media (μ) y desviación estándar poblacional (σ) de una
    serie numérica usando NumPy, siguiendo la fórmula formal:

        σ = √[ Σ(xᵢ - μ)² / N ]

    Parámetros
    ----------
    serie : pd.Series
        Precios de una categoría específica.

    Retorna
    -------
    dict con claves 'mu' (float) y 'sigma' (float).
    """
    valores = serie.to_numpy()                      # array NumPy
    mu      = np.mean(valores)                      # μ = Σxᵢ / N
    # ddof=0 → división por N (poblacional), no N-1 (muestral)
    sigma   = np.std(valores, ddof=0)               # σ = √[Σ(xᵢ-μ)²/N]
    return {"mu": mu, "sigma": sigma}


def calcular_zscore(precio: float, mu: float, sigma: float) -> float:
    """
    Calcula el z-score de un precio respecto a su categoría:

        z = (precio - μ) / σ

    Un |z| > 3 indica que el precio está a más de 3 desviaciones
    estándar de la media → outlier.

    Parámetros
    ----------
    precio : float
    mu     : float   Media de la categoría.
    sigma  : float   Desviación estándar de la categoría.

    Retorna
    -------
    float : z-score del precio.
    """
    if sigma == 0:
        # Si σ = 0 todos los precios son iguales → z = 0 para todos
        return 0.0
    return (precio - mu) / sigma


def limpiar_outliers(df: pd.DataFrame, umbral_z: float = UMBRAL_Z) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Elimina filas cuyo precio supere `umbral_z` desviaciones estándar
    respecto a la media de su categoría.

    Algoritmo
    ---------
    1. Agrupar por categoría.
    2. Calcular μ y σ de cada grupo usando groupby + transform.
       transform() propaga el estadístico de cada grupo a TODAS las
       filas del grupo, generando columnas vectorizadas 'mu' y 'sigma'.
    3. Calcular el z-score de cada precio: z = (precio - μ) / σ.
    4. Retener solo las filas con |z| ≤ umbral_z.

    Parámetros
    ----------
    df        : pd.DataFrame  Dataset completo.
    umbral_z  : float         Umbral de z-score (por defecto 3.0).

    Retorna
    -------
    (df_limpio, df_outliers) : tuple de DataFrames.
    """
    df = df.copy()

    # ── Paso 1: calcular μ y σ por categoría como columnas vectorizadas ──
    # np.mean y np.std (ddof=0) se aplican a cada grupo y se "expanden"
    # a cada fila correspondiente mediante transform.
    df["mu"]    = df.groupby(COL_CAT)[COL_PRECIO].transform(lambda s: np.mean(s))
    df["sigma"] = df.groupby(COL_CAT)[COL_PRECIO].transform(lambda s: np.std(s, ddof=0))

    # ── Paso 2: z-score para cada fila ──
    #   z = (precio - μ) / σ
    # Donde σ == 0 (todos los precios iguales), z = 0 (no es outlier).
    df["z_score"] = df.apply(
        lambda row: calcular_zscore(row[COL_PRECIO], row["mu"], row["sigma"]),
        axis=1,
    )

    # ── Paso 3: separar outliers y datos válidos ──
    mascara_validos = df["z_score"].abs() <= umbral_z
    df_outliers     = df[~mascara_validos].copy()
    df_limpio       = df[mascara_validos].drop(columns=["mu", "sigma", "z_score"])

    return df_limpio, df_outliers


def imprimir_reporte(df_original: pd.DataFrame,
                     df_limpio: pd.DataFrame,
                     df_outliers: pd.DataFrame) -> None:
    """
    Imprime un reporte estadístico en consola mostrando:
    - μ y σ por categoría (antes de limpiar)
    - Cantidad de outliers detectados por categoría
    - Resumen general
    """
    print("\n" + "=" * 65)
    print("  REPORTE DE LIMPIEZA ESTADÍSTICA DE OUTLIERS")
    print("  PR #1 – Radar de Precios | Grupo Almerco")
    print("=" * 65)

    print(f"\n📂 Dataset original : {len(df_original):>5} filas")
    print(f"✅ Dataset limpio   : {len(df_limpio):>5} filas")
    print(f"🗑️  Outliers eliminados: {len(df_outliers):>4} filas")

    print("\n─── Estadísticos por Categoría (dataset original) ─────────\n")
    print(f"  {'Categoría':<15} {'N':>5} {'μ (media)':>12} {'σ (desv. est.)':>14} "
          f"{'Límite Inf':>11} {'Límite Sup':>11} {'Outliers':>9}")
    print("  " + "-" * 82)

    for cat, grp in df_original.groupby(COL_CAT):
        stats    = calcular_estadisticos(grp[COL_PRECIO])
        mu       = stats["mu"]
        sigma    = stats["sigma"]
        lim_inf  = mu - 3 * sigma
        lim_sup  = mu + 3 * sigma
        n_out    = len(df_outliers[df_outliers[COL_CAT] == cat])
        print(f"  {cat:<15} {len(grp):>5} {mu:>12.2f} {sigma:>14.2f} "
              f"{lim_inf:>11.2f} {lim_sup:>11.2f} {n_out:>9}")

    print()
    if len(df_outliers) > 0:
        print("─── Detalle de Outliers Eliminados ────────────────────────\n")
        cols_mostrar = ["nombre", "precio", "marca", COL_CAT, "z_score"]
        print(df_outliers[cols_mostrar].to_string(index=False))
    print("\n" + "=" * 65 + "\n")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    # 1. Verificar que existe el dataset
    if not os.path.exists(INPUT_PATH):
        print(f"❌ No se encontró el dataset en '{INPUT_PATH}'.")
        print("   Ejecuta primero: python scripts/generate_dataset.py")
        sys.exit(1)

    # 2. Cargar CSV
    print(f"📥 Cargando dataset: {INPUT_PATH} …")
    df_original = pd.read_csv(INPUT_PATH, encoding="utf-8")

    # Validar columnas requeridas
    cols_requeridas = {COL_PRECIO, COL_CAT, "nombre", "marca"}
    faltantes = cols_requeridas - set(df_original.columns)
    if faltantes:
        print(f"❌ Faltan columnas en el CSV: {faltantes}")
        sys.exit(1)

    # 3. Limpiar outliers
    print(f"🔍 Aplicando filtro z-score (umbral = ±{UMBRAL_Z}σ) …")
    df_limpio, df_outliers = limpiar_outliers(df_original, umbral_z=UMBRAL_Z)

    # 4. Imprimir reporte
    imprimir_reporte(df_original, df_limpio, df_outliers)

    # 5. Guardar CSV limpio
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df_limpio.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"💾 Dataset limpio guardado en: {OUTPUT_PATH}\n")


if __name__ == "__main__":
    main()
