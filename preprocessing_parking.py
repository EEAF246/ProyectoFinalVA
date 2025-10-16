import cv2
import numpy as np
import matplotlib.pyplot as plt

# ============================================
# PASO 1: PRE-PROCESAMIENTO DE IMAGEN
# Para detectar líneas de estacionamiento
# ============================================

def load_image(image_path):
    """Carga la imagen del estacionamiento"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"No se pudo cargar la imagen desde {image_path}")
    # OpenCV carga en BGR, convertir a RGB para visualización correcta
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img, img_rgb

def preprocess_pipeline(image):
    """
    Pipeline completo de pre-procesamiento según la propuesta
    """
    # 1. Convertir a escala de grises
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 2. Aplicar Gaussian Blur para reducir ruido
    # Kernel de 5x5 (debe ser impar)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 3. Detección de bordes con Canny
    # Parámetros: imagen, umbral_bajo, umbral_alto
    edges = cv2.Canny(blurred, 50, 150)
    
    # 4. Threshold adaptativo (alternativa a Canny)
    # Útil para diferentes condiciones de iluminación
    adaptive_thresh = cv2.adaptiveThreshold(
        blurred, 255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 
        11, 2
    )
    
    return {
        'original': image,
        'gray': gray,
        'blurred': blurred,
        'edges': edges,
        'adaptive_thresh': adaptive_thresh
    }

def visualize_preprocessing(results):
    """
    Muestra todas las etapas del pre-procesamiento
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Pipeline de Pre-procesamiento - UDLAP Smart Parking', 
                 fontsize=16, fontweight='bold')
    
    # Original
    axes[0, 0].imshow(cv2.cvtColor(results['original'], cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('1. Imagen Original')
    axes[0, 0].axis('off')
    
    # Escala de grises
    axes[0, 1].imshow(results['gray'], cmap='gray')
    axes[0, 1].set_title('2. Escala de Grises')
    axes[0, 1].axis('off')
    
    # Blurred
    axes[0, 2].imshow(results['blurred'], cmap='gray')
    axes[0, 2].set_title('3. Gaussian Blur (suavizado)')
    axes[0, 2].axis('off')
    
    # Detección de bordes (Canny)
    axes[1, 0].imshow(results['edges'], cmap='gray')
    axes[1, 0].set_title('4. Detección de Bordes (Canny)')
    axes[1, 0].axis('off')
    
    # Threshold adaptativo
    axes[1, 1].imshow(results['adaptive_thresh'], cmap='gray')
    axes[1, 1].set_title('5. Threshold Adaptativo')
    axes[1, 1].axis('off')
    
    # Comparación final
    axes[1, 2].imshow(results['edges'], cmap='gray')
    axes[1, 2].set_title('Resultado: Líneas Detectadas')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.show()

def save_results(results, output_prefix='parking_processed'):
    """
    Guarda cada resultado en archivos separados
    """
    cv2.imwrite(f'{output_prefix}_gray.jpg', results['gray'])
    cv2.imwrite(f'{output_prefix}_blurred.jpg', results['blurred'])
    cv2.imwrite(f'{output_prefix}_edges.jpg', results['edges'])
    cv2.imwrite(f'{output_prefix}_adaptive_thresh.jpg', results['adaptive_thresh'])
    print(f"Resultados guardados con prefijo '{output_prefix}'")

# ============================================
# EJECUCIÓN PRINCIPAL
# ============================================

if __name__ == "__main__":
    # INSTRUCCIONES:
    # 1. Coloca una foto de un estacionamiento en la misma carpeta
    # 2. Cambia el nombre del archivo aquí abajo
    IMAGE_PATH = 'parking_lot.jpg'  # CAMBIA ESTE NOMBRE
    
    try:
        print("UDLAP Smart Parking - Pre-procesamiento")
        print("=" * 50)
        
        # Cargar imagen
        print(f"Cargando imagen: {IMAGE_PATH}")
        img, img_rgb = load_image(IMAGE_PATH)
        print(f"Imagen cargada: {img.shape[1]}x{img.shape[0]} pixels")
        
        # Aplicar pipeline de pre-procesamiento
        print("\nAplicando técnicas de pre-procesamiento...")
        results = preprocess_pipeline(img)
        print("Pre-procesamiento completado")
        
        # Guardar resultados
        print("\nGuardando resultados...")
        save_results(results)
        
        # Visualizar
        print("\nMostrando resultados...")
        visualize_preprocessing(results)
        
        print("\n" + "=" * 50)
        print("Proceso completado exitosamente")
        print("\nSIGUIENTE PASO:")
        print("   Con la imagen de bordes detectados, puedes:")
        print("   - Detectar líneas con Hough Transform")
        print("   - Definir regiones de interés (ROIs) manualmente")
        print("   - Identificar espacios de estacionamiento")
        
    except Exception as e:
        print(f"Error: {e}")
        print("\nAsegúrate de:")
        print("   1. Tener una imagen de estacionamiento")
        print("   2. Cambiar IMAGE_PATH con el nombre correcto")
        print("   3. Tener instalado: pip install opencv-python matplotlib numpy")