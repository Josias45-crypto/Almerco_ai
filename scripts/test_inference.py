import sys
import os

# Moverse al directorio del proyecto si es necesario
sys.path.append(os.getcwd())

from scripts.predict_interactive import cargar_recursos, predecir_precio

def test_inference():
    resources = cargar_recursos()
    tfidf, svd, kmeans, scaler, nn, meta, stop_words = resources
    
    test_cases = [
        {"nombre": "Laptop Asus Zenbook 14 OLED", "marca": "Asus", "categoria": "Laptops"},
        {"nombre": "Monitor Gamer curvo Samsung Odyssey G5", "marca": "Samsung", "categoria": "Monitores"},
        {"nombre": "Teclado mecanico HyperX Alloy Origins", "marca": "HyperX", "categoria": "Teclados"}
    ]
    
    print("\n🧪 Iniciando Test de Inferencia Automatizado...")
    
    for case in test_cases:
        precio, cluster = predecir_precio(
            case["nombre"], case["marca"], case["categoria"],
            tfidf, svd, kmeans, scaler, nn, meta, stop_words
        )
        print(f"\n[TEST] {case['nombre']}")
        print(f"      Cluster Identificado: {cluster}")
        print(f"      Precio Estimado    : S/ {precio:,.2f}")

if __name__ == "__main__":
    test_inference()
