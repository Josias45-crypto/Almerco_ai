"""
generate_dataset.py
-------------------
Script auxiliar que genera el dataset sintético de productos tecnológicos.
Simula ~500 filas realistas incluyendo outliers intencionales para demostrar
la limpieza estadística del PR #1.

Columnas del CSV:
  - nombre    : Nombre del producto (con variaciones para el PR #3)
  - precio    : Precio en soles (S/), con outliers artificiales
  - marca     : Marca del producto
  - categoria : Laptops | Monitores | Auriculares | Teclados | Ratones
"""

import numpy as np
import pandas as pd
import random

# ─────────────────────────────────────────────
# Semilla para reproducibilidad
# ─────────────────────────────────────────────
np.random.seed(42)
random.seed(42)

# ─────────────────────────────────────────────
# Definición de productos por categoría
# Cada categoría tiene: media de precio (μ), desviación estándar (σ),
# marcas comunes y plantillas de nombres (con variaciones de escritura
# para que el PR #3 pueda demostrar el emparejamiento por texto).
# ─────────────────────────────────────────────
CATEGORIAS = {
    "Laptops": {
        "mu": 3200,       # precio medio en S/
        "sigma": 600,     # dispersión esperada
        "marcas": ["Lenovo", "HP", "Dell", "Asus", "Acer", "Apple"],
        "plantillas": [
            "{marca} IdeaPad 15 i5 8GB",
            "{marca} IdeaPad 15 Core i5",
            "{marca} Laptop 15.6 i5 8GB RAM",
            "{marca} Notebook 15 pulgadas i5",
            "{marca} Laptop i7 16GB SSD 512",
            "{marca} Laptop i7 16 GB 512 SSD",
            "{marca} Gaming Laptop RTX3050",
            "{marca} Laptop Gaming RTX 3050",
        ],
    },
    "Monitores": {
        "mu": 800,
        "sigma": 150,
        "marcas": ["LG", "Samsung", "AOC", "BenQ", "ViewSonic", "Dell"],
        "plantillas": [
            "{marca} Monitor 24 pulgadas IPS",
            "Monitor {marca} 24 IPS Full HD",
            "{marca} 24 FHD IPS 75Hz",
            "{marca} Monitor 27 4K UHD",
            "Monitor {marca} 27 pulgadas 4K",
            "{marca} 27 UHD 60Hz",
            "{marca} Monitor Curvo 32 144Hz",
            "{marca} 32 Curvo 144 Hz Gaming",
        ],
    },
    "Auriculares": {
        "mu": 250,
        "sigma": 80,
        "marcas": ["Sony", "JBL", "Bose", "Sennheiser", "Logitech", "Jabra"],
        "plantillas": [
            "{marca} Auriculares Inalámbricos BT",
            "{marca} Headphones Wireless Bluetooth",
            "{marca} Audífonos Over-Ear Noise Cancelling",
            "{marca} Headset Gaming 7.1 Surround",
            "{marca} Auriculares Gaming 7.1",
        ],
    },
    "Teclados": {
        "mu": 180,
        "sigma": 60,
        "marcas": ["Logitech", "Razer", "Corsair", "HyperX", "Redragon"],
        "plantillas": [
            "{marca} Teclado Mecánico RGB",
            "{marca} Mechanical Keyboard RGB",
            "{marca} Teclado Gaming Mecánico Switch Blue",
            "{marca} Teclado Inalámbrico Compacto",
            "{marca} Wireless Compact Keyboard",
        ],
    },
    "Ratones": {
        "mu": 120,
        "sigma": 40,
        "marcas": ["Logitech", "Razer", "SteelSeries", "Roccat", "Corsair"],
        "plantillas": [
            "{marca} Mouse Gaming 16000 DPI",
            "{marca} Ratón Gaming 16K DPI RGB",
            "{marca} Mouse Inalámbrico Ergonómico",
            "{marca} Wireless Mouse Ergonomic",
            "{marca} Mouse Óptico USB 1000 DPI",
        ],
    },
}

# Número de productos normales por categoría
N_NORMALES = 90
# Número de outliers por categoría (precios absurdos)
N_OUTLIERS = 5

filas = []

for categoria, cfg in CATEGORIAS.items():
    mu    = cfg["mu"]
    sigma = cfg["sigma"]
    marcas = cfg["marcas"]
    plantillas = cfg["plantillas"]

    # ── Productos con precios realistas (distribución normal) ──
    for _ in range(N_NORMALES):
        marca = random.choice(marcas)
        nombre = random.choice(plantillas).format(marca=marca)
        # Precio truncado a [μ - 2.5σ, μ + 2.5σ] para datos "normales"
        precio = np.clip(
            np.random.normal(mu, sigma),
            mu - 2.5 * sigma,
            mu + 2.5 * sigma,
        )
        filas.append({
            "nombre": nombre,
            "precio": round(precio, 2),
            "marca": marca,
            "categoria": categoria,
        })

    # ── Outliers intencionales (precios absurdos) ──
    # 3 outliers muy baratos (ej. ingresados con error)
    for _ in range(3):
        marca = random.choice(marcas)
        nombre = random.choice(plantillas).format(marca=marca)
        precio_outlier = round(random.uniform(0.5, 5.0), 2)  # casi gratis
        filas.append({
            "nombre": nombre,
            "precio": precio_outlier,
            "marca": marca,
            "categoria": categoria,
        })

    # 2 outliers muy caros
    for _ in range(2):
        marca = random.choice(marcas)
        nombre = random.choice(plantillas).format(marca=marca)
        precio_outlier = round(mu + random.uniform(8 * sigma, 12 * sigma), 2)
        filas.append({
            "nombre": nombre,
            "precio": precio_outlier,
            "marca": marca,
            "categoria": categoria,
        })

# ─────────────────────────────────────────────
# Mezclar filas y guardar CSV
# ─────────────────────────────────────────────
df = pd.DataFrame(filas).sample(frac=1, random_state=42).reset_index(drop=True)

output_path = "data/productos_tecnologicos.csv"
df.to_csv(output_path, index=False, encoding="utf-8")

print(f"✅ Dataset generado: {output_path}")
print(f"   Total filas     : {len(df)}")
print(f"   Columnas        : {list(df.columns)}")
print(f"\n   Distribución por categoría:")
print(df.groupby("categoria")["precio"].agg(["count", "mean", "std"]).round(2))
print(f"\n   Ejemplo de outliers generados:")
print(df[df["precio"] < 10].to_string(index=False))
