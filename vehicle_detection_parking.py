import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================
# PASO 3: DETECCIÓN DE VEHÍCULOS
# Usando YOLOv4-tiny
# ============================================

# URLs para descargar los archivos necesarios
YOLO_FILES = {
    'weights': 'https://github.com/AlexeyAB/darknet/releases/download/yolov4/yolov4-tiny.weights',
    'cfg': 'https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg',
    'names': 'https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names'
}

def download_yolo_files():
    """Descarga los archivos necesarios de YOLO si no existen"""
    import urllib.request
    
    files = {
        'yolov4-tiny.weights': YOLO_FILES['weights'],
        'yolov4-tiny.cfg': YOLO_FILES['cfg'],
        'coco.names': YOLO_FILES['names']
    }
    
    
    for filename, url in files.items():
        if not os.path.exists(filename):
            print(f"Descargando {filename}...")
            print(f"   URL: {url}")
            try:
                urllib.request.urlretrieve(url, filename)
                print(f"{filename} descargado\n")
            except Exception as e:
                print(f"Error descargando {filename}: {e}")
                return False
        else:
            print(f"{filename} encontrado")
    
    print("\nTodos los archivos de YOLO están listos\n")
    return True

def load_yolo_model():
    
    with open('coco.names', 'r') as f:
        classes = [line.strip() for line in f.readlines()]
    
    net = cv2.dnn.readNet('yolov4-tiny.weights', 'yolov4-tiny.cfg')
    
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    
    print("Modelo cargado exitosamente")
    print(f"   Clases detectables: {len(classes)}")
    
    return net, classes, output_layers

def detect_vehicles(image, net, classes, output_layers, confidence_threshold=0.5):
    
    height, width, channels = image.shape
    
    blob = cv2.dnn.blobFromImage(image, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    
    print("Detectando vehículos...")
    outs = net.forward(output_layers)
    
    class_ids = []
    confidences = []
    boxes = []
    
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            
            # Clases de vehículos en COCO: car (2), motorbike (3), bus (5), truck (7)
            vehicle_classes = [2, 3, 5, 7]
            
            if confidence > confidence_threshold and class_id in vehicle_classes:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)
    
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, confidence_threshold, 0.4)
    
    detections = []
    if len(indexes) > 0:
        for i in indexes.flatten():
            x, y, w, h = boxes[i]
            confidence = confidences[i]
            class_name = classes[class_ids[i]]
            detections.append((x, y, w, h, confidence, class_name))
    
    print(f"{len(detections)} vehículos detectados")
    
    return detections

def draw_detections(image, detections):
    
    img_boxes = image.copy()
    
    colors = {
        'car': (0, 255, 0),
        'truck': (255, 165, 0),
        'bus': (255, 0, 255),
        'motorbike': (0, 255, 255)
    }
    
    for (x, y, w, h, confidence, class_name) in detections:
        color = colors.get(class_name, (0, 255, 0))
        
        cv2.rectangle(img_boxes, (x, y), (x + w, y + h), color, 3)
        
        label = f"{class_name}: {confidence:.2f}"
        
        (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img_boxes, (x, y - label_h - 10), (x + label_w, y), color, -1)
        cv2.putText(img_boxes, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.6, (0, 0, 0), 2)
    
    return img_boxes

def visualize_vehicle_detection(original, detections_img, detections):
   
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle('Detección de Vehículos - UDLAP Smart Parking (YOLOv4-tiny)', 
                 fontsize=16, fontweight='bold')
    
    axes[0].imshow(original)
    axes[0].set_title('Imagen Original')
    axes[0].axis('off')
    
    axes[1].imshow(detections_img)
    axes[1].set_title(f'Vehículos Detectados: {len(detections)}')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.show()

def print_detection_summary(detections):
    
    if len(detections) == 0:
        print("\nNo se detectaron vehículos")
        return
    
    vehicle_types = {}
    for det in detections:
        vehicle_type = det[5]
        vehicle_types[vehicle_type] = vehicle_types.get(vehicle_type, 0) + 1
    
    print("\nRESUMEN DE DETECCIONES:")
    print("=" * 40)
    for vehicle_type, count in vehicle_types.items():
        print(f"   {vehicle_type.capitalize()}: {count}")
    print("=" * 40)
    print(f"   TOTAL: {len(detections)} vehículos")
    print()

# ============================================
# EJECUCIÓN PRINCIPAL
# ============================================

if __name__ == "__main__":
    IMAGE_PATH = 'parking_lot.jpg'
    CONFIDENCE_THRESHOLD = 0.7
    
    print("=" * 60)
    print("UDLAP SMART PARKING - DETECCIÓN DE VEHÍCULOS YOLO")
    print("=" * 60)
    
    try:
        if not download_yolo_files():
            exit(1)
        
        net, classes, output_layers = load_yolo_model()
        
        print(f"\nCargando imagen: {IMAGE_PATH}")
        img = cv2.imread(IMAGE_PATH)
        if img is None:
            raise ValueError(f"No se pudo cargar la imagen: {IMAGE_PATH}")
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        print(f"Imagen cargada: {img.shape[1]}x{img.shape[0]} pixels")
        
        print(f"\nIniciando detección (umbral: {CONFIDENCE_THRESHOLD})")
        detections = detect_vehicles(img, net, classes, output_layers, CONFIDENCE_THRESHOLD)
        
        print("\nDibujando detecciones...")
        img_with_boxes = draw_detections(img_rgb, detections)
        
        print("\nGuardando resultado...")
        cv2.imwrite('vehicles_detected.jpg', cv2.cvtColor(img_with_boxes, cv2.COLOR_RGB2BGR))
        print("Guardado como: vehicles_detected.jpg")
        
        print_detection_summary(detections)
        
        print("Mostrando visualización...")
        visualize_vehicle_detection(img_rgb, img_with_boxes, detections)
        
        print("\n" + "=" * 60)
        print("Detección completada exitosamente")
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()        