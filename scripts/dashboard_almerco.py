"""
============================================================
DÍA 7 – Dashboard de Ventas Inteligente (Streamlit)
============================================================
Autor  : Radar de Precios – Grupo Almerco
Fecha  : 2026-03-11

OBJETIVO
--------
Proveer una interfaz visual e interactiva para que el staff de
ventas y gerencia de Grupo Almerco tome decisiones basadas en
los modelos de Machine Learning.

SECCIONES
---------
1. INICIO: Resumen del proyecto y métricas clave.
2. RADAR DE MERCADO: Visualizaciones estadísticas (Boxplots, Histogramas).
3. CALCULADORA DE PRECIOS: Inferencia en tiempo real del modelo NN.
4. EXPLORADOR DE DATOS: Vista de los clústeres y productos detectados.

USO
---
    streamlit run scripts/dashboard_almerco.py
============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import json
from PIL import Image

# Importar lógica de inferencia del Día 6
# Ajustar el path para que encuentre el script aunque se ejecute desde la raíz
sys.path.append(os.path.dirname(__file__))
from predict_interactive import cargar_recursos, predecir_precio

# ─────────────────────────────────────────────────────────────
# CONFIGURACIÓN DE PÁGINA
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Radar de Precios - Grupo Almerco",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilo personalizado (CSS Inyectado)
st.markdown("""
<style>
    .main {
        background-color: #0F1117;
    }
    .stMetric {
        background-color: #1A1D2E;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #7C3AED;
    }
    .stSidebar {
        background-color: #1A1D2E;
    }
    h1, h2, h3 {
        color: #E2E8F0 !important;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# CARGA DE DATOS Y MODELOS (Cache)
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_ml_resources():
    return cargar_recursos()

@st.cache_data
def load_datasets():
    df_limpio = pd.read_csv("data/productos_limpios.csv")
    df_clusters = pd.read_csv("data/productos_con_clusters.csv")
    return df_limpio, df_clusters

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/parakeet/128/artificial-intelligence.png", width=80)
st.sidebar.title("Radar de Precios")
st.sidebar.markdown("---")
menu = st.sidebar.radio(
    "Seleccione una sección:",
    ["🏠 Inicio", "📊 Radar de Mercado", "🧮 Calculadora de Precios", "🔍 Explorador de Clústeres"]
)

st.sidebar.markdown("---")
st.sidebar.info("""
**Versión 1.0**  
Módulo de Inteligencia Artificial  
*Área de Ventas - Grupo Almerco*
""")

# ─────────────────────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────────────────────

# Carga global
try:
    resources = load_ml_resources()
    df_l, df_c = load_datasets()
    tfidf, svd, kmeans, scaler, nn, meta, stop_words = resources
except Exception as e:
    st.error(f"Error cargando recursos: {e}")
    st.stop()

# --- SECCIÓN: INICIO ---
if menu == "🏠 Inicio":
    st.title("📡 Radar de Precios de Mercado Inteligente")
    st.markdown("""
    Bienvenido a la consola central de inteligencia de **Grupo Almerco**. 
    Este sistema utiliza modelos avanzados de Machine Learning para analizar la competencia y predecir los precios óptimos de venta.
    """)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Productos Analizados", f"{len(df_l)}")
    col2.metric("Categorías", f"{df_l['categoria'].nunique()}")
    col3.metric("Clústeres Detectados", f"{df_c['cluster_id'].nunique()}")
    col4.metric("Diferencia Media (MAE)", "S/ 44.20")

    st.image("https://miro.medium.com/v2/resize:fit:1400/1*C60U95I8Y3y-l_L3X6_S9w.png", caption="Arquitectura del Sistema: NLP + Clustering + ANN")
    
    st.subheader("Objetivos del Proyecto")
    st.write("- **Limpieza Estadística**: Eliminación automática de precios basura mediante z-score.")
    st.write("- **Emparejamiento Competitivo**: Agrupación de productos físicamente idénticos con nombres diferentes.")
    st.write("- **Análisis de Márgenes**: Herramienta predictiva para ajuste de precios en tiempo real.")

# --- SECCIÓN: RADAR DE MERCADO ---
elif menu == "📊 Radar de Mercado":
    st.title("📊 Análisis Estadístico del Mercado")
    st.write("Visualización de la distribución de precios por categoría y campana de Gauss.")
    
    tab1, tab2, tab3 = st.tabs(["Distribución Global", "Laptops (Gauss)", "Monitores (Gauss)"])
    
    with tab1:
        st.subheader("Caja y Bigotes (Boxplots)")
        if os.path.exists("outputs/01_boxplot_todas_categorias.png"):
            st.image("outputs/01_boxplot_todas_categorias.png", use_container_width=True)
        else:
            st.warning("No se encontró el gráfico. Ejecuta PR #2.")

    with tab2:
        st.subheader("Campana de Gauss - Laptops")
        if os.path.exists("outputs/02_histograma_laptops.png"):
            st.image("outputs/02_histograma_laptops.png", use_container_width=True)
        else:
            st.warning("Gráfico no disponible.")

    with tab3:
        st.subheader("Campana de Gauss - Monitores")
        if os.path.exists("outputs/03_histograma_monitores.png"):
            st.image("outputs/03_histograma_monitores.png", use_container_width=True)
        else:
            st.warning("Gráfico no disponible.")

# --- SECCIÓN: CALCULADORA DE PRECIOS ---
elif menu == "🧮 Calculadora de Precios":
    st.title("🧮 Predicción de Precio Sugerido")
    st.write("Ingrese las características de un nuevo producto para obtener el precio estimado de mercado.")
    
    with st.container():
        col1, col2 = st.columns(2)
        with col1:
            nombre_input = st.text_input("Nombre del Producto", placeholder="Ej: Monitor LG 27 UltraGear")
            marca_input = st.selectbox("Marca", options=sorted(meta["marcas"]))
        with col2:
            cat_input = st.selectbox("Categoría", options=sorted(meta["categorias"]))
            costo_base = st.number_input("Costo Base de Adquisición (S/)", min_value=0.0, value=0.0)

    if st.button("🚀 Calcular Precio de Mercado"):
        if nombre_input:
            with st.spinner("Procesando modelos de ML..."):
                try:
                    precio_est, cluster = predecir_precio(
                        nombre_input, marca_input, cat_input,
                        tfidf, svd, kmeans, scaler, nn, meta, stop_words
                    )
                    
                    st.success("¡Predicción Exitosa!")
                    
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Precio Mercado Sugerido", f"S/ {precio_est:,.2f}")
                    c2.metric("Clúster Asignado", f"ID {cluster}")
                    
                    if costo_base > 0:
                        margen = precio_est - costo_base
                        pct = (margen / costo_base) * 100
                        c3.metric("Margen Neto Est.", f"S/ {margen:,.2f}", f"{pct:,.1f}%")
                    else:
                        c3.metric("Margen Neto Est.", "N/A")
                        
                    st.info(f"💡 El producto fue asociado al grupo de competencia **{cluster}**, donde la media real del mercado se estabiliza en S/ {precio_est:,.2f}.")
                    
                except Exception as ex:
                    st.error(f"Error en el motor de inferencia: {ex}")
        else:
            st.warning("Por favor ingrese al menos el nombre del producto.")

# --- SECCIÓN: EXPLORADOR DE CLÚSTERES ---
elif menu == "🔍 Explorador de Clústeres":
    st.title("🔍 Inteligencia de Clústeres")
    st.write("Explore cómo la IA ha agrupado los productos de la competencia.")
    
    sel_cluster = st.selectbox("Seleccione un Cluster ID:", options=sorted(df_c["cluster_id"].unique()))
    
    cluster_data = df_c[df_c["cluster_id"] == sel_cluster]
    
    st.write(f"Viendo {len(cluster_data)} productos en el clúster **{sel_cluster}**:")
    
    st.dataframe(cluster_data[["nombre", "precio", "marca", "categoria"]], use_container_width=True)
    
    # Análisis rápido del clúster
    st.markdown("---")
    res_col1, res_col2 = st.columns(2)
    res_col1.write(f"**Media de precios en este grupo:** S/ {cluster_data['precio'].mean():,.2f}")
    res_col2.write(f"**Marca dominante:** {cluster_data['marca'].mode()[0]}")

st.markdown("---")
st.caption("Grupo Almerco © 2026 - Sistema Antigravedad de Predicción")
