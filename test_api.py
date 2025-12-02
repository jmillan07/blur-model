"""
Script para probar la API de ofuscación
"""
import requests
import sys
from pathlib import Path

def test_api(image_path: str, api_url: str = "http://localhost:8000", threshold: float = 0.5):
    """Prueba la API con una imagen"""
    
    # Verificar que la imagen existe
    if not Path(image_path).exists():
        print(f"❌ Error: No se encuentra la imagen {image_path}")
        return
    
    print(f"🔄 Probando API en {api_url}")
    print(f"🎯 Threshold: {threshold} (menor=más sensible)")
    
    # Test health endpoint
    try:
        response = requests.get(f"{api_url}/health")
        print(f"✅ Health check: {response.json()}\n")
    except Exception as e:
        print(f"❌ Error en health check: {e}")
        return
    
    # Test debug mask endpoint
    print("🔍 Generando máscara de debug...")
    try:
        with open(image_path, "rb") as f:
            files = {"file": f}
            params = {"threshold": threshold}
            
            response = requests.post(
                f"{api_url}/debug-mask",
                files=files,
                params=params
            )
        
        if response.status_code == 200:
            debug_path = f"debug_mask_{Path(image_path).name}"
            with open(debug_path, "wb") as f:
                f.write(response.content)
            print(f"✅ Máscara de debug guardada en: {debug_path}")
            print("   (Muestra: Original | Máscara | Overlay)\n")
        else:
            print(f"⚠️  No se pudo generar debug mask: {response.status_code}\n")
            
    except Exception as e:
        print(f"⚠️  Error generando debug mask: {e}\n")
    
    # Test blur endpoint
    print("🎨 Aplicando blur...")
    try:
        with open(image_path, "rb") as f:
            files = {"file": f}
            params = {
                "blur_strength": 25,
                "threshold": threshold,
                "format": "jpeg"
            }
            
            response = requests.post(
                f"{api_url}/blur",
                files=files,
                params=params
            )
        
        if response.status_code == 200:
            output_path = f"blurred_{Path(image_path).name}"
            with open(output_path, "wb") as f:
                f.write(response.content)
            print(f"✅ Imagen procesada guardada en: {output_path}\n")
            
            print("💡 Tips:")
            print("   - Si se ofusca demasiado, aumenta el threshold (ej: 0.7)")
            print("   - Si no se ofusca suficiente, disminuye el threshold (ej: 0.3)")
            print("   - Revisa debug_mask para ver qué está detectando")
        else:
            print(f"❌ Error: {response.status_code} - {response.text}")
            
    except Exception as e:
        print(f"❌ Error procesando imagen: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python test_api.py <ruta_imagen> [threshold] [url_api]")
        print("\nEjemplos:")
        print("  python test_api.py test.jpg")
        print("  python test_api.py test.jpg 0.3")
        print("  python test_api.py test.jpg 0.5 https://mi-api.onrender.com")
        print("\nThreshold:")
        print("  - 0.3 = Más sensible (detecta más)")
        print("  - 0.5 = Balanceado (default)")
        print("  - 0.7 = Menos sensible (detecta menos)")
        sys.exit(1)
    
    image_path = sys.argv[1]
    threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    api_url = sys.argv[3] if len(sys.argv) > 3 else "http://localhost:8000"
    
    test_api(image_path, api_url, threshold)
