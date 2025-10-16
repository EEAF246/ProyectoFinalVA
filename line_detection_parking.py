import cv2
import numpy as np
import matplotlib.pyplot as plt

# ============================================
# PASO 2: DETECCIÓN DE LÍNEAS
# Usando Hough Line Transform
# ============================================

def load_image(image_path):
    """Carga la imagen del estacionamiento"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"No se pudo cargar la imagen desde {image_path}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img, img_rgb

def preprocess_for_lines(image):
    """
    Pre-procesamiento optimizado para detección de líneas
    """
    # Convertir a escala de grises
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Aplicar Gaussian Blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Detección de bordes con Canny
    edges = cv2.Canny(blurred, 50, 150)
    
    return gray, blurred, edges

def detect_lines_hough(edges, rho=1, theta=np.pi/180, threshold=100, 
                       min_line_length=50, max_line_gap=10):
    """
    Detecta líneas usando Probabilistic Hough Line Transform
    
    Parámetros:
        rho: Resolución en píxeles del acumulador (distancia)
        theta: Resolución en radianes del acumulador (ángulo)
        threshold: Umbral mínimo de votos para considerar una línea
        min_line_length: Longitud mínima de línea en píxeles
        max_line_gap: Máxima brecha permitida entre segmentos de línea
    
    Returns:
        lines: Array de líneas detectadas [[x1, y1, x2, y2], ...]
    """
    lines = cv2.HoughLinesP(
        edges,
        rho=rho,
        theta=theta,
        threshold=threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap
    )
    
    return lines

def filter_lines_by_angle(lines, angle_tolerance=15):
    """
    Filtra líneas por ángulo para obtener solo líneas horizontales y verticales
    (típicas en estacionamientos)
    
    Args:
        lines: Líneas detectadas
        angle_tolerance: Tolerancia en grados para considerar horizontal/vertical
    
    Returns:
        horizontal_lines, vertical_lines
    """
    if lines is None:
        return [], []
    
    horizontal_lines = []
    vertical_lines = []
    
    for line in lines:
        x1, y1, x2, y2 = line[0]
        
        # Calcular ángulo de la línea
        angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
        
        # Líneas horizontales (cerca de 0° o 180°)
        if angle < angle_tolerance or angle > (180 - angle_tolerance):
            horizontal_lines.append(line[0])
        
        # Líneas verticales (cerca de 90°)
        elif 90 - angle_tolerance < angle < 90 + angle_tolerance:
            vertical_lines.append(line[0])
    
    return horizontal_lines, vertical_lines

def draw_lines(image, lines, color=(0, 255, 0), thickness=2):
    """
    Dibuja líneas sobre la imagen
    
    Args:
        image: Imagen donde dibujar
        lines: Lista de líneas [[x1, y1, x2, y2], ...]
        color: Color RGB
        thickness: Grosor de línea
    """
    line_image = image.copy()
    
    if lines is not None and len(lines) > 0:
        for line in lines:
            if len(line) == 4:
                x1, y1, x2, y2 = line
                cv2.line(line_image, (x1, y1), (x2, y2), color, thickness)
    
    return line_image

def visualize_line_detection(original, edges, all_lines_img, filtered_lines_img, 
                             h_lines, v_lines):
    """
    Visualiza todo el proceso de detección de líneas
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Detección de Líneas - UDLAP Smart Parking', 
                 fontsize=16, fontweight='bold')
    
    # Fila 1
    axes[0, 0].imshow(original)
    axes[0, 0].set_title('1. Imagen Original')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(edges, cmap='gray')
    axes[0, 1].set_title('2. Bordes Detectados (Canny)')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(all_lines_img)
    axes[0, 2].set_title(f'3. Todas las Líneas Detectadas')
    axes[0, 2].axis('off')
    
    # Fila 2
    axes[1, 0].imshow(filtered_lines_img)
    axes[1, 0].set_title(f'4. Líneas Filtradas\n(H: {len(h_lines)}, V: {len(v_lines)})')
    axes[1, 0].axis('off')
    
    # Solo horizontales
    h_img = original.copy()
    if len(h_lines) > 0:
        h_img = draw_lines(h_img, h_lines, color=(255, 0, 0), thickness=3)
    axes[1, 1].imshow(h_img)
    axes[1, 1].set_title(f'5. Líneas Horizontales ({len(h_lines)})', color='red')
    axes[1, 1].axis('off')
    
    # Solo verticales
    v_img = original.copy()
    if len(v_lines) > 0:
        v_img = draw_lines(v_img, v_lines, color=(0, 0, 255), thickness=3)
    axes[1, 2].imshow(v_img)
    axes[1, 2].set_title(f'6. Líneas Verticales ({len(v_lines)})', color='blue')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.show()

def save_line_detection_results(original, all_lines_img, filtered_lines_img, prefix='lines'):
    """
    Guarda los resultados de detección de líneas
    """
    cv2.imwrite(f'{prefix}_all_detected.jpg', 
                cv2.cvtColor(all_lines_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(f'{prefix}_filtered.jpg', 
                cv2.cvtColor(filtered_lines_img, cv2.COLOR_RGB2BGR))
    print(f"✓ Imágenes guardadas con prefijo '{prefix}'")

# ============================================
# EJECUCIÓN PRINCIPAL
# ============================================

if __name__ == "__main__":
    # CONFIGURACIÓN
    IMAGE_PATH = 'parking_lot.jpg'  
    
    # Parámetros de Hough Transform (ajustables)
    HOUGH_THRESHOLD = 80        # Votos mínimos (↓ = más líneas, ↑ = menos líneas)
    MIN_LINE_LENGTH = 40        # Longitud mínima de línea en píxeles
    MAX_LINE_GAP = 15           # Brecha máxima entre segmentos
    ANGLE_TOLERANCE = 15        # Tolerancia para filtrar líneas (grados)
    
    print("🚗 UDLAP Smart Parking - Detección de Líneas")
    print("=" * 60)
    
    try:
        # Paso 1: Cargar imagen
        print(f"\n📸 Cargando imagen: {IMAGE_PATH}")
        img, img_rgb = load_image(IMAGE_PATH)
        print(f"✓ Imagen cargada: {img.shape[1]}x{img.shape[0]} pixels")
        
        # Paso 2: Pre-procesamiento
        print("\n🔄 Aplicando pre-procesamiento...")
        gray, blurred, edges = preprocess_for_lines(img)
        print("✓ Bordes detectados")
        
        # Paso 3: Detectar líneas con Hough Transform
        print(f"\n📏 Detectando líneas con Hough Transform...")
        print(f"  Parámetros:")
        print(f"    - Threshold: {HOUGH_THRESHOLD}")
        print(f"    - Min length: {MIN_LINE_LENGTH} px")
        print(f"    - Max gap: {MAX_LINE_GAP} px")
        
        lines = detect_lines_hough(
            edges, 
            threshold=HOUGH_THRESHOLD,
            min_line_length=MIN_LINE_LENGTH,
            max_line_gap=MAX_LINE_GAP
        )
        
        if lines is None:
            print("⚠️  No se detectaron líneas. Intenta ajustar los parámetros:")
            print("     - Disminuye HOUGH_THRESHOLD")
            print("     - Disminuye MIN_LINE_LENGTH")
            print("     - Aumenta MAX_LINE_GAP")
        else:
            print(f"✓ {len(lines)} líneas detectadas")
            
            # Paso 4: Filtrar líneas por ángulo
            print(f"\n🔍 Filtrando líneas (±{ANGLE_TOLERANCE}° de H/V)...")
            h_lines, v_lines = filter_lines_by_angle(lines, ANGLE_TOLERANCE)
            print(f"✓ Líneas horizontales: {len(h_lines)}")
            print(f"✓ Líneas verticales: {len(v_lines)}")
            
            # Paso 5: Dibujar líneas
            print("\n🎨 Generando visualizaciones...")
            all_lines_img = draw_lines(img_rgb, [line[0] for line in lines], 
                                      color=(0, 255, 0), thickness=2)
            
            # Dibujar líneas filtradas (rojas=horizontal, azules=vertical)
            filtered_img = img_rgb.copy()
            filtered_img = draw_lines(filtered_img, h_lines, 
                                     color=(255, 0, 0), thickness=2)
            filtered_img = draw_lines(filtered_img, v_lines, 
                                     color=(0, 0, 255), thickness=2)
            
            # Paso 6: Guardar resultados
            print("\n💾 Guardando resultados...")
            save_line_detection_results(img_rgb, all_lines_img, filtered_img)
            
            # Paso 7: Visualizar
            print("\n📊 Mostrando visualización completa...")
            visualize_line_detection(img_rgb, edges, all_lines_img, 
                                    filtered_img, h_lines, v_lines)
            
            print("\n" + "=" * 60)
            print("✓ Detección de líneas completada exitosamente")
            print("\n📝 SIGUIENTE PASO:")
            print("   Con las líneas detectadas puedes:")
            print("   - Definir ROIs (regiones de estacionamiento)")
            print("   - Calcular intersecciones para encontrar espacios")
            print("   - Proceder a detección de vehículos")
            print("\n💡 AJUSTE DE PARÁMETROS:")
            print("   Si las líneas no se detectan bien, modifica:")
            print("   - HOUGH_THRESHOLD (línea 202)")
            print("   - MIN_LINE_LENGTH (línea 203)")
            print("   - MAX_LINE_GAP (línea 204)")
            print("   - ANGLE_TOLERANCE (línea 205)")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Asegúrate de:")
        print("   1. Tener la imagen en la misma carpeta")
        print("   2. Cambiar IMAGE_PATH con el nombre correcto")
        print("   3. Que el venv esté activo: venv\\Scripts\\activate")