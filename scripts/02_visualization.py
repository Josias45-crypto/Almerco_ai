"""
============================================================
PR #2 – Visualización de la Distribución de Precios
         (Campana de Gauss / Boxplots / Histogramas)
============================================================
Autor  : Radar de Precios – Grupo Almerco
Fecha  : 2026-03-11

OBJETIVO
--------
Generar visualizaciones estadísticas para que el gerente de ventas
pueda ver dónde está el mercado para cada categoría de productos.

GRÁFICOS GENERADOS
------------------
1. Boxplot comparativo de TODAS las categorías → muestra rango,
   mediana y outliers residuales visualmente.

2. Histograma + Curva KDE para "Laptops" → distribución completa
   con línea roja vertical en μ (precio promedio exacto del mercado).

3. Histograma + Curva KDE para "Monitores" → ídem.

FUNDAMENTO MATEMÁTICO VISUALIZADO
----------------------------------
La Campana de Gauss (distribución normal) tiene la forma:

        f(x) = (1 / (σ√(2π))) * exp(-(x-μ)²/(2σ²))

La línea roja vertical marca exactamente μ (media del mercado),
punto de máximo de la campana.  Las líneas punteadas en μ ± σ
y μ ± 2σ delimitan el 68 % y el 95 % del mercado respectivamente.

USO
---
    python scripts/02_visualization.py

ENTRADAS
--------
    data/productos_limpios.csv   (output del PR #1)

SALIDAS
-------
    outputs/01_boxplot_todas_categorias.png
    outputs/02_histograma_laptops.png
    outputs/03_histograma_monitores.png
============================================================
"""

import os
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import norm  # Para superponer la curva normal teórica

# ─────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────
INPUT_PATH  = "data/productos_limpios.csv"
OUTPUT_DIR  = "outputs"
COL_PRECIO  = "precio"
COL_CAT     = "categoria"

# Paleta de colores del proyecto (tema oscuro profesional)
PALETA = {
    "fondo":       "#0F1117",
    "panel":       "#1A1D2E",
    "acento":      "#7C3AED",   # violeta
    "acento2":     "#06B6D4",   # cyan
    "media":       "#EF4444",   # rojo → línea de precio promedio
    "sigma1":      "#F59E0B",   # amarillo → μ ± 1σ
    "sigma2":      "#10B981",   # verde → μ ± 2σ
    "texto":       "#E2E8F0",
    "grid":        "#2D3748",
}

CATEGORIAS_DESTACADAS = ["Laptops", "Monitores"]

sns.set_theme(style="darkgrid")
plt.rcParams.update({
    "figure.facecolor":  PALETA["fondo"],
    "axes.facecolor":    PALETA["panel"],
    "axes.edgecolor":    PALETA["grid"],
    "axes.labelcolor":   PALETA["texto"],
    "xtick.color":       PALETA["texto"],
    "ytick.color":       PALETA["texto"],
    "text.color":        PALETA["texto"],
    "grid.color":        PALETA["grid"],
    "grid.alpha":        0.4,
    "font.family":       "DejaVu Sans",
})


# ─────────────────────────────────────────────────────────────
# FUNCIONES
# ─────────────────────────────────────────────────────────────

def estadisticos_categoria(serie: pd.Series) -> dict:
    """
    Calcula μ, σ y el intervalo de confianza del 99.73 % para una serie
    de precios.

    Retorna
    -------
    dict con 'mu', 'sigma', 'lim_inf', 'lim_sup'
    """
    valores = serie.to_numpy()
    mu      = np.mean(valores)
    sigma   = np.std(valores, ddof=0)       # σ poblacional
    return {
        "mu":      mu,
        "sigma":   sigma,
        "lim_inf": mu - 3 * sigma,          # 99.73 % inferior
        "lim_sup": mu + 3 * sigma,          # 99.73 % superior
    }


def graficar_boxplot_todas(df: pd.DataFrame, ruta_salida: str) -> None:
    """
    Genera un Boxplot horizontal para todas las categorías en un mismo
    gráfico, permitiendo comparar la dispersión de precios entre ellas.

    Un Boxplot muestra:
    - Caja (IQR): del percentil 25 al 75 (el 50% central del mercado)
    - Línea central: mediana (P50)
    - Bigotes: hasta 1.5×IQR
    - Puntos fuera de bigotes: outliers residuales
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor(PALETA["fondo"])
    ax.set_facecolor(PALETA["panel"])

    # Orden de categorías por mediana de precio (descendente)
    orden = (
        df.groupby(COL_CAT)[COL_PRECIO]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    sns.boxplot(
        data=df,
        x=COL_PRECIO,
        y=COL_CAT,
        order=orden,
        palette="cool",
        linewidth=1.5,
        fliersize=4,
        ax=ax,
    )

    # Agregar línea vertical punteada en la media GLOBAL
    media_global = df[COL_PRECIO].mean()
    ax.axvline(
        x=media_global,
        color=PALETA["media"],
        linewidth=2,
        linestyle="--",
        label=f"Media global: S/ {media_global:.2f}",
    )

    # Marcar la media de cada categoría con un triángulo rojo
    for i, cat in enumerate(orden):
        mu_cat = df[df[COL_CAT] == cat][COL_PRECIO].mean()
        ax.plot(mu_cat, i, marker="D", color=PALETA["media"], ms=6, zorder=5)

    # Etiquetas y título
    ax.set_title(
        "📦 Distribución de Precios por Categoría\n"
        "Radar de Precios — Grupo Almerco",
        fontsize=16, fontweight="bold", pad=20, color=PALETA["texto"],
    )
    ax.set_xlabel("Precio (S/)", fontsize=12, labelpad=10)
    ax.set_ylabel("Categoría", fontsize=12, labelpad=10)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"S/ {x:,.0f}"))
    ax.legend(fontsize=10, loc="lower right")
    ax.tick_params(labelsize=10)

    plt.tight_layout()
    plt.savefig(ruta_salida, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 Guardado: {ruta_salida}")


def graficar_histograma_categoria(
    df: pd.DataFrame,
    categoria: str,
    ruta_salida: str,
) -> None:
    """
    Genera un Histograma + KDE + Curva Normal teórica para una categoría,
    con líneas verticales en μ, μ±σ y μ±2σ.

    VISUALIZA la Campana de Gauss:
        f(x) = (1 / (σ√(2π))) × exp(-(x-μ)²/(2σ²))

    Parámetros
    ----------
    df         : DataFrame con datos limpios
    categoria  : Nombre de la categoría a graficar
    ruta_salida: Ruta de la imagen PNG
    """
    datos = df[df[COL_CAT] == categoria][COL_PRECIO].dropna()
    est   = estadisticos_categoria(datos)
    mu, sigma = est["mu"], est["sigma"]

    fig, ax = plt.subplots(figsize=(13, 6))
    fig.patch.set_facecolor(PALETA["fondo"])
    ax.set_facecolor(PALETA["panel"])

    # ── Histograma de frecuencias ──
    n_bins = max(15, len(datos) // 6)
    sns.histplot(
        datos,
        bins=n_bins,
        kde=False,
        color=PALETA["acento"],
        alpha=0.65,
        stat="density",
        ax=ax,
        label="Frecuencia real (histograma)",
    )

    # ── Curva KDE (densidad kernel) ──
    sns.kdeplot(
        datos,
        color=PALETA["acento2"],
        linewidth=2.5,
        ax=ax,
        label="Densidad KDE (distribución real)",
    )

    # ── Curva Normal teórica superpuesta ──
    x_range = np.linspace(datos.min() - sigma, datos.max() + sigma, 500)
    y_normal = norm.pdf(x_range, loc=mu, scale=sigma)
    ax.plot(
        x_range, y_normal,
        color="#FBBF24", linewidth=2, linestyle="-.",
        label=f"Normal teórica N(μ={mu:.0f}, σ={sigma:.0f})",
    )

    # ── Línea roja: PRECIO PROMEDIO DEL MERCADO (μ) ──
    ax.axvline(
        x=mu,
        color=PALETA["media"],
        linewidth=3,
        linestyle="-",
        label=f"μ = S/ {mu:,.2f}  ← Precio promedio del mercado",
    )

    # ── Bandas μ ± 1σ (68 % del mercado) ──
    for sign, lbl in [(1, f"μ+σ = S/ {mu+sigma:,.0f}"), (-1, f"μ-σ = S/ {mu-sigma:,.0f}")]:
        ax.axvline(
            x=mu + sign * sigma,
            color=PALETA["sigma1"],
            linewidth=1.5,
            linestyle="--",
            label=lbl if sign == 1 else None,
        )
    ax.axvspan(mu - sigma, mu + sigma, alpha=0.08, color=PALETA["sigma1"],
               label="μ ± 1σ  (68 % del mercado)")

    # ── Bandas μ ± 2σ (95 % del mercado) ──
    for sign in [2, -2]:
        ax.axvline(
            x=mu + sign * sigma,
            color=PALETA["sigma2"],
            linewidth=1.2,
            linestyle=":",
        )
    ax.axvspan(mu - 2*sigma, mu - sigma,  alpha=0.05, color=PALETA["sigma2"])
    ax.axvspan(mu + sigma,   mu + 2*sigma, alpha=0.05, color=PALETA["sigma2"],
               label="μ ± 2σ  (95 % del mercado)")

    # ── Anotación con estadísticos ──
    stats_text = (
        f"Estadísticos ({categoria})\n"
        f"──────────────────────\n"
        f"  n     = {len(datos)}\n"
        f"  μ     = S/ {mu:,.2f}\n"
        f"  σ     = S/ {sigma:,.2f}\n"
        f"  mín   = S/ {datos.min():,.2f}\n"
        f"  máx   = S/ {datos.max():,.2f}\n"
        f"  CV    = {(sigma/mu)*100:.1f} %"
    )
    ax.text(
        0.98, 0.97, stats_text,
        transform=ax.transAxes,
        fontsize=9, verticalalignment="top", horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=PALETA["panel"],
                  edgecolor=PALETA["acento"], linewidth=1.5, alpha=0.9),
        color=PALETA["texto"], fontfamily="monospace",
    )

    # ── Título y etiquetas ──
    ax.set_title(
        f"📊 Distribución de Precios — {categoria}\n"
        f"Campana de Gauss · Radar de Precios · Grupo Almerco",
        fontsize=15, fontweight="bold", pad=18, color=PALETA["texto"],
    )
    ax.set_xlabel("Precio (S/)", fontsize=12, labelpad=10)
    ax.set_ylabel("Densidad de probabilidad", fontsize=12, labelpad=10)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"S/ {x:,.0f}"))
    ax.legend(fontsize=9, loc="upper left", framealpha=0.8)
    ax.tick_params(labelsize=9)

    plt.tight_layout()
    plt.savefig(ruta_salida, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 Guardado: {ruta_salida}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    # 1. Verificar dataset limpio
    if not os.path.exists(INPUT_PATH):
        print(f"❌ No se encontró '{INPUT_PATH}'.")
        print("   Ejecuta primero: python scripts/01_outlier_cleaning.py")
        sys.exit(1)

    # 2. Cargar datos
    print(f"📥 Cargando dataset limpio: {INPUT_PATH} …")
    df = pd.read_csv(INPUT_PATH, encoding="utf-8")
    print(f"   {len(df)} filas · {df[COL_CAT].nunique()} categorías\n")

    # 3. Crear carpeta de outputs
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 4. Boxplot comparativo de todas las categorías
    print("📦 Generando Boxplot comparativo …")
    graficar_boxplot_todas(
        df,
        ruta_salida=f"{OUTPUT_DIR}/01_boxplot_todas_categorias.png",
    )

    # 5. Histogramas con campana de Gauss para categorías destacadas
    for cat in CATEGORIAS_DESTACADAS:
        if cat not in df[COL_CAT].unique():
            print(f"⚠️  Categoría '{cat}' no encontrada en el dataset.")
            continue
        print(f"📊 Generando histograma para '{cat}' …")
        nombre_archivo = cat.lower().replace(" ", "_")
        graficar_histograma_categoria(
            df,
            categoria=cat,
            ruta_salida=f"{OUTPUT_DIR}/0{CATEGORIAS_DESTACADAS.index(cat)+2}_histograma_{nombre_archivo}.png",
        )

    print(f"\n✅ Todos los gráficos guardados en '{OUTPUT_DIR}/'")
    print("   → Abre las imágenes PNG para ver la distribución del mercado.\n")


if __name__ == "__main__":
    main()
