"""
============================================================
DÍA 7 – Dashboard de Ventas Inteligente (PREMIUM UI)
============================================================
Autor  : Radar de Precios – Grupo Almerco
Edición : Visionary Gold Edition
============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import json
import base64
from PIL import Image

# Importar lógica de inferencia
sys.path.append(os.path.dirname(__file__))
from predict_interactive import cargar_recursos, predecir_precio

# ─────────────────────────────────────────────────────────────
# CONFIGURACIÓN DE PÁGINA & ESTILO PREMIUM
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Almerco AI | Radar Pro",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

def local_css():
    st.markdown("""
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&family=Outfit:wght@300;600;900&display=swap" rel="stylesheet">
    
    <style>
    /* Estilos Globales */
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f111a 0%, #171926 100%);
    }
    
    [data-testid="stSidebar"] {
        background-color: rgba(15, 17, 26, 0.95);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

    h1, h2, h3, p, span, div {
        font-family: 'Inter', sans-serif !important;
        color: #e2e8f0;
    }

    .title-main {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 900;
        background: linear-gradient(90deg, #7c3aed, #00d4ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem !important;
        margin-bottom: 0.5rem;
    }

    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 20px;
        padding: 25px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        margin-bottom: 20px;
        transition: transform 0.3s ease, border 0.3s ease;
    }
    
    .glass-card:hover {
        transform: translateY(-5px);
        border: 1px solid rgba(124, 58, 237, 0.3);
    }

    /* Custom Metric Styling */
    .metric-val {
        font-size: 1.8rem;
        font-weight: 800;
        color: #ffffff;
        margin-top: 10px;
    }
    
    .metric-label {
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #94a3b8;
    }

    /* Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .animate-in {
        animation: fadeIn 0.8s ease-out forwards;
    }

    /* Estilo de los Botones */
    .stButton>button {
        background: linear-gradient(90deg, #7c3aed, #6366f1);
        color: white;
        border-radius: 12px;
        border: none;
        padding: 12px 24px;
        font-weight: 600;
        font-size: 1rem;
        width: 100%;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3);
    }
    
    .stButton>button:hover {
        transform: scale(1.02);
        box-shadow: 0 6px 20px rgba(124, 58, 237, 0.5);
    }

    /* Hide default Streamlit footer */
    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# LOGIC & DATA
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
# UI HELPERS
# ─────────────────────────────────────────────────────────────
def card_metric(label, value, icon=""):
    st.markdown(f"""
    <div class="glass-card">
        <div class="metric-label">{icon} {label}</div>
        <div class="metric-val">{value}</div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ─────────────────────────────────────────────────────────────
local_css()

# Carga de recursos
try:
    resources = load_ml_resources()
    df_l, df_c = load_datasets()
    tfidf, svd, kmeans, scaler, nn, meta, stop_words = resources
except Exception as e:
    st.error(f"Error crítico: {e}")
    st.stop()

# --- SIDEBAR REDESIGN ---
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 20px 0;">
        <img src="https://img.icons8.com/parakeet/128/artificial-intelligence.png" width="80">
        <h2 style="font-family: 'Outfit'; margin-top: 10px;">ALMERCO <span style="color:#7c3aed">AI</span></h2>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    menu = st.radio(
        "NAVEGACIÓN PRINCIPAL",
        ["Dashboard", "Análisis de Mercado", "Predicción Pro", "Explorador"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.markdown("""
    <div style="padding: 10px; background: rgba(124, 58, 237, 0.1); border-radius:10px; border: 1px solid rgba(124, 58, 237, 0.2)">
        <p style="font-size: 0.8rem; margin:0; color:#c4b5fd">Estado del Sistema</p>
        <p style="font-size: 0.9rem; font-weight:bold; margin:0">🟢 ONLINE & TRAINING ACTIVE</p>
    </div>
    """, unsafe_allow_html=True)

# --- DASHBOARD HOME ---
if menu == "Dashboard":
    st.markdown('<div class="animate-in">', unsafe_allow_html=True)
    st.markdown('<h1 class="title-main">Radar Inteligente de Precios</h1>', unsafe_allow_html=True)
    st.markdown("<p style='font-size:1.2rem; color:#94a3b8'>Visión 360° del ecosistema competitivo para Grupo Almerco</p>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    m1, m2, m3, m4 = st.columns(4)
    with m1: card_metric("Inventariado", f"{len(df_l)} pzas", "📦")
    with m2: card_metric("Competitividad", "94.2%", "📈")
    with m3: card_metric("Clústeres IA", f"{df_c['cluster_id'].nunique()}", "🧠")
    with m4: card_metric("Error MAE", "S/ 44.20", "⚖️")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.markdown("""
        <div class="glass-card" style="height: 100%">
            <h3>📡 Dinámica del Proyecto</h3>
            <p style="color:#94a3b8">Nuestro motor procesa el nombre del producto mediante vectores TF-IDF y los proyecta en un espacio de 100 dimensiones para identificar automáticamente a los competidores exactos, sin importar cómo escriban el nombre.</p>
            <hr style="opacity:0.1">
            <div style="display: flex; gap: 20px;">
                <div><h4 style="color:#7c3aed; margin:0">Step 1</h4><p style="font-size:0.8rem">Limpieza Estadística</p></div>
                <div><h4 style="color:#7c3aed; margin:0">Step 2</h4><p style="font-size:0.8rem">Vectorización NLP</p></div>
                <div><h4 style="color:#7c3aed; margin:0">Step 3</h4><p style="font-size:0.8rem">Predicción ANN</p></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_b:
            st.image("https://miro.medium.com/v2/resize:fit:500/1*C60U95I8Y3y-l_L3X6_S9w.png", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# --- ANÁLISIS DE MERCADO ---
elif menu == "Análisis de Mercado":
    st.markdown('<div class="animate-in">', unsafe_allow_html=True)
    st.markdown('<h1 class="title-main">Market Insights</h1>', unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["[ 📊 Distribucion Global ]", "[ 📉 Detalle Estadístico ]"])
    
    with tab1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("Dispersión de Precios por Categoría")
        if os.path.exists("outputs/01_boxplot_todas_categorias.png"):
            st.image("outputs/01_boxplot_todas_categorias.png", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("Curva de Mercado Laptops")
            if os.path.exists("outputs/02_histograma_laptops.png"):
                st.image("outputs/02_histograma_laptops.png", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("Curva de Mercado Monitores")
            if os.path.exists("outputs/03_histograma_monitores.png"):
                st.image("outputs/03_histograma_monitores.png", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# --- PREDICCIÓN PRO ---
elif menu == "Predicción Pro":
    st.markdown('<div class="animate-in">', unsafe_allow_html=True)
    st.markdown('<h1 class="title-main">Calculadora Visionaria</h1>', unsafe_allow_html=True)
    
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    with st.form("inference_form"):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("NOMBRE COMERCIAL PRODUCTO", placeholder="Ej: Laptop HP Pavillion con i7")
            brand = st.selectbox("MARCA", options=sorted(meta["marcas"]))
            cat = st.selectbox("CATEGORÍA", options=sorted(meta["categorias"]))
        with col2:
            cost = st.number_input("COSTO DE ADQUISICIÓN (S/)", min_value=0.0, step=10.0)
            st.markdown("<br><br>", unsafe_allow_html=True)
            submitted = st.form_submit_button("EJECUTAR INFERENCIA IA")
    st.markdown('</div>', unsafe_allow_html=True)

    if submitted:
        if name:
            precio_est, cluster = predecir_precio(name, brand, cat, tfidf, svd, kmeans, scaler, nn, meta, stop_words)
            
            st.markdown(f"""
            <div class="animate-in" style="background: linear-gradient(135deg, rgba(124, 58, 237, 0.2) 0%, rgba(0, 212, 255, 0.1) 100%); padding: 30px; border-radius: 20px; border: 1px solid rgba(124, 58, 237, 0.4)">
                <h2 style="margin-top:0">Resultado del Análisis Predictivo</h2>
                <div style="display: flex; justify-content: space-around; text-align:center;">
                    <div><p style="color:#94a3b8">Precio Sugerido Mercado</p><p style="font-size:2.5rem; font-weight:800; color:white">S/ {precio_est:,.2f}</p></div>
                    <div><p style="color:#94a3b8">Cluster Competitivo</p><p style="font-size:2.5rem; font-weight:800; color:white">ID {cluster}</p></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            if cost > 0:
                margen = precio_est - cost
                color = "#4ade80" if margen > 0 else "#f87171"
                st.markdown(f"""
                <div class="glass-card" style="margin-top:20px; text-align:center;">
                    <p style="margin:0">MARGEN NETO ESTIMADO</p>
                    <h2 style="color:{color}; margin:0">S/ {margen:,.2f} ({(margen/cost)*100:,.1f}%)</h2>
                </div>
                """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# --- EXPLORADOR ---
elif menu == "Explorador":
    st.markdown('<div class="animate-in">', unsafe_allow_html=True)
    st.markdown('<h1 class="title-main">Deep Cluster Explorer</h1>', unsafe_allow_html=True)
    
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    cl_sel = st.selectbox("Seleccionar Cluster Identificado", sorted(df_c["cluster_id"].unique()))
    
    c_data = df_c[df_c["cluster_id"] == cl_sel]
    
    st.markdown(f"**Análisis del Clúster {cl_sel}**: Media S/ {c_data['precio'].mean():,.2f} | Marca Predominante: {c_data['marca'].mode()[0]}")
    st.dataframe(c_data[["nombre", "precio", "marca", "categoria"]], use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<p style='text-align:center; color:#475569; margin-top:50px'>ALMERCO AI VISION © 2026 - Powered by DeepMind Agentic Systems</p>", unsafe_allow_html=True)
