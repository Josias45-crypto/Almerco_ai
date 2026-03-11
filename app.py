"""
============================================================
ALMERCO AI - FLASK SERVER 
============================================================
Backend principal para servir la interfaz HTML personalizada
y gestionar la API de predicción de precios.
============================================================
"""

from flask import Flask, render_template, request, jsonify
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

# ─────────────────────────────────────────────────────────────
# RUTAS DE LA APLICACIÓN
# ─────────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Sirve el dashboard principal."""
    return render_template('dashboard.html', 
                           categorias=meta['categorias'], 
                           marcas=meta['marcas'])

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
        
        return jsonify({
            'success': True,
            'precio': round(float(precio), 2),
            'cluster': int(cluster)
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ─────────────────────────────────────────────────────────────
# EJECUCIÓN
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # Usar puerto 5000 por defecto
    app.run(debug=True, port=5000)
