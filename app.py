"""
============================================================
ALMERCO AI - FLASK SERVER 
============================================================
Backend principal para servir la interfaz HTML personalizada
y gestionar la API de predicción de precios.
============================================================
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import sys
import os

# Asegurar que los scripts del proyecto sean importables
sys.path.append(os.path.join(os.getcwd(), 'scripts'))

from predict_interactive import cargar_recursos, predecir_precio

app = Flask(__name__)

# Cargar recursos de ML una sola vez al iniciar el servidor
try:
    resources = cargar_recursos()
    print("✅ Modelos cargados en el servidor Flask.")
except Exception as e:
    print(f"❌ Error fatal cargando modelos: {e}")
    sys.exit(1)

tfidf, svd, kmeans, scaler, nn, meta, stop_words = resources

# Cargar dataset de clusters para el explorador
try:
    df_clusters = pd.read_csv("data/productos_con_clusters.csv")
    print("✅ Dataset de clusters cargado.")
except Exception as e:
    print(f"⚠️ No se pudo cargar data/productos_con_clusters.csv: {e}")
    df_clusters = None

# ─────────────────────────────────────────────────────────────
# RUTAS DE LA APLICACIÓN
# ─────────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Sirve el dashboard principal."""
    return render_template('dashboard.html', 
                           page='dashboard',
                           categorias=meta['categorias'], 
                           marcas=meta['marcas'])

@app.route('/analitica')
def analitica():
    """Sirve la página de analítica con gráficos."""
    return render_template('dashboard.html', 
                           page='analitica')

@app.route('/explorador')
def explorador():
    """Sirve la página del explorador de clusters."""
    cluster_ids = sorted(df_clusters['cluster_id'].unique()) if df_clusters is not None else []
    return render_template('dashboard.html', 
                           page='explorador',
                           cluster_ids=cluster_ids)

@app.route('/api/cluster/<int:cluster_id>')
def get_cluster_data(cluster_id):
    """Retorna los productos de un cluster específico."""
    if df_clusters is None:
        return jsonify({'success': False, 'error': 'Dataset no cargado'}), 500
    
    products = df_clusters[df_clusters['cluster_id'] == cluster_id].copy()
    products['precio_fmt'] = products['precio'].apply(lambda x: f"S/ {x:,.2f}")
    
    return jsonify({
        'success': True,
        'products': products[['nombre', 'marca', 'categoria', 'precio_fmt']].to_dict(orient='records'),
        'stats': {
            'media': f"S/ {products['precio'].mean():,.2f}",
            'marca_top': products['marca'].mode()[0] if not products.empty else 'N/A',
            'count': len(products)
        }
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Endpoint de la API para recibir solicitudes de predicción.
    Espera un JSON con: nombre, marca, categoria.
    """
    data = request.json
    
    nombre = data.get('nombre')
    marca = data.get('marca')
    categoria = data.get('categoria')
    
    if not all([nombre, marca, categoria]):
        return jsonify({'success': False, 'error': 'Faltan campos obligatorios'}), 400
    
    try:
        precio, cluster = predecir_precio(
            nombre, marca, categoria,
            tfidf, svd, kmeans, scaler, nn, meta, stop_words
        )
        
        # Obtener competidores del mismo cluster
        competitors = []
        if df_clusters is not None:
            comp_df = df_clusters[df_clusters['cluster_id'] == cluster].copy()
            # No mostrar todas las columnas, solo las más relevantes (Top 5)
            competitors = comp_df[['nombre', 'marca', 'precio']].head(5).to_dict(orient='records')
            for c in competitors:
                c['precio_fmt'] = f"S/ {c['precio']:,.2f}"

        return jsonify({
            'success': True,
            'precio': round(float(precio), 2),
            'cluster': int(cluster) if cluster is not None else 0,
            'competitors': competitors
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ─────────────────────────────────────────────────────────────
# EJECUCIÓN
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # Usar puerto 5000 por defecto
    app.run(debug=True, port=5000)
