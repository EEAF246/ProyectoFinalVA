import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
import os

# ============================================
# SISTEMA COMPLETO - UDLAP SMART PARKING
# Pre-procesamiento + Líneas + YOLO
# ============================================

class SmartParkingSystem:
    
    def __init__(self, image_path, roi_file='parking_spots.json'):
        self.image_path = image_path
        self.roi_file = roi_file
        self.image = None
        self.image_rgb = None
        self.parking_spots = []
        self.detections = []
        self.yolo_net = None
        self.yolo_classes = None
        self.yolo_output_layers = None
        
    def load_image(self):
        
        print(f" Cargando imagen: {self.image_path}")
        self.image = cv2.imread(self.image_path)
        if self.image is None:
            raise ValueError(f"No se pudo cargar: {self.image_path}")
        self.image_rgb = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        print(f" Imagen cargada: {self.image.shape[1]}x{self.image.shape[0]} px")
    
    def preprocess_image(self):
        
        
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        
        edges = cv2.Canny(blurred, 50, 150)
        
        
        adaptive_thresh = cv2.adaptiveThreshold(
            blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11, 2
        )
        
        print(" Pre-procesamiento completado:")
        print("  - Escala de grises")
        print("  - Gaussian Blur (suavizado)")
        print("  - Detección de bordes (Canny)")
        print("  - Threshold adaptativo")
        
        # Guardar para visualización posterior
        self.preprocessed = {
            'gray': gray,
            'blurred': blurred,
            'edges': edges,
            'adaptive_thresh': adaptive_thresh
        }
        
        return self.preprocessed
    
    def load_yolo_model(self):
        """Detección de vehículos"""
        print("\n Cargando modelo YOLOv4-tiny...")
        
        # Verificar archivos
        required_files = ['yolov4-tiny.weights', 'yolov4-tiny.cfg', 'coco.names']
        for file in required_files:
            if not os.path.exists(file):
                raise FileNotFoundError(f"Falta el archivo: {file}\nEjecuta primero: python vehicle_detection_parking.py")
        
        with open('coco.names', 'r') as f:
            self.yolo_classes = [line.strip() for line in f.readlines()]
        
        self.yolo_net = cv2.dnn.readNet('yolov4-tiny.weights', 'yolov4-tiny.cfg')
        layer_names = self.yolo_net.getLayerNames()
        self.yolo_output_layers = [layer_names[i - 1] for i in self.yolo_net.getUnconnectedOutLayers()]
        
        print(" Modelo YOLO cargado")
    
    def detect_vehicles(self, confidence_threshold=0.5):
        """Detecta vehículos en la imagen"""
        print("\n Detectando vehículos...")
        
        height, width = self.image.shape[:2]
        blob = cv2.dnn.blobFromImage(self.image, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        self.yolo_net.setInput(blob)
        outs = self.yolo_net.forward(self.yolo_output_layers)
        
        class_ids = []
        confidences = []
        boxes = []
        
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                # Clases de vehículos: car (2), motorbike (3), bus (5), truck (7)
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
        
        self.detections = []
        if len(indexes) > 0:
            for i in indexes.flatten():
                x, y, w, h = boxes[i]
                self.detections.append({
                    'box': (x, y, w, h),
                    'confidence': confidences[i],
                    'class': self.yolo_classes[class_ids[i]]
                })
        
        print(f" {len(self.detections)} vehículos detectados")
    
    def define_parking_spots_manual(self):
        """Permite al usuario definir manualmente los espacios de estacionamiento"""
        print("\n  MODO INTERACTIVO: Definición de espacios")
        print("=" * 60)
        print("INSTRUCCIONES:")
        print("  1. Haz click en las 4 ESQUINAS de cada espacio (orden: arriba-izq, arriba-der, abajo-der, abajo-izq)")
        print("  2. Presiona 'n' para el siguiente espacio")
        print("  3. Presiona 's' para guardar y terminar")
        print("  4. Presiona 'r' para reiniciar el espacio actual")
        print("  5. Presiona 'q' para salir sin guardar")
        print("=" * 60)
        
        img_copy = self.image_rgb.copy()
        current_points = []
        all_spots = []
        spot_counter = 1
        
        def mouse_callback(event, x, y, flags, param):
            nonlocal current_points, img_copy
            
            if event == cv2.EVENT_LBUTTONDOWN:
                if len(current_points) < 4:
                    current_points.append((x, y))
                    # Dibujar punto
                    cv2.circle(img_copy, (x, y), 5, (255, 0, 0), -1)
                    # Dibujar línea si hay más de un punto
                    if len(current_points) > 1:
                        cv2.line(img_copy, current_points[-2], current_points[-1], (255, 0, 0), 2)
                    # Cerrar polígono si es el 4to punto
                    if len(current_points) == 4:
                        cv2.line(img_copy, current_points[-1], current_points[0], (255, 0, 0), 2)
                    
                    cv2.imshow('Definir Espacios', cv2.cvtColor(img_copy, cv2.COLOR_RGB2BGR))
        
        cv2.namedWindow('Definir Espacios')
        cv2.setMouseCallback('Definir Espacios', mouse_callback)
        cv2.imshow('Definir Espacios', cv2.cvtColor(img_copy, cv2.COLOR_RGB2BGR))
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            # n = siguiente espacio
            if key == ord('n'):
                if len(current_points) == 4:
                    all_spots.append({
                        'id': spot_counter,
                        'points': current_points.copy()
                    })
                    print(f"✓ Espacio {spot_counter} guardado")
                    spot_counter += 1
                    current_points = []
                else:
                    print("  Debes marcar 4 puntos antes de continuar")
            
            # r = reiniciar espacio actual
            elif key == ord('r'):
                current_points = []
                img_copy = self.image_rgb.copy()
                # Re-dibujar espacios guardados
                for spot in all_spots:
                    pts = np.array(spot['points'], np.int32)
                    cv2.polylines(img_copy, [pts], True, (0, 255, 0), 2)
                    # Número del espacio
                    center = np.mean(pts, axis=0).astype(int)
                    cv2.putText(img_copy, str(spot['id']), tuple(center), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow('Definir Espacios', cv2.cvtColor(img_copy, cv2.COLOR_RGB2BGR))
                print(" Espacio actual reiniciado")
            
            # s = guardar y terminar
            elif key == ord('s'):
                if len(current_points) == 4:
                    all_spots.append({
                        'id': spot_counter,
                        'points': current_points.copy()
                    })
                    print(f" Espacio {spot_counter} guardado")
                break
            
            # q = salir sin guardar
            elif key == ord('q'):
                print(" Saliendo sin guardar")
                cv2.destroyAllWindows()
                return
        
        cv2.destroyAllWindows()
        
        self.parking_spots = all_spots
        self.save_parking_spots()
        print(f"\n {len(self.parking_spots)} espacios definidos y guardados")
    
    def save_parking_spots(self):
        """Guarda las coordenadas de los espacios en un archivo JSON"""
        with open(self.roi_file, 'w') as f:
            json.dump(self.parking_spots, f, indent=2)
        print(f" Espacios guardados en: {self.roi_file}")
    
    def load_parking_spots(self):
        """Carga las coordenadas de los espacios desde archivo JSON"""
        if not os.path.exists(self.roi_file):
            print(f"  No se encontró {self.roi_file}")
            return False
        
        with open(self.roi_file, 'r') as f:
            self.parking_spots = json.load(f)
        
        print(f" {len(self.parking_spots)} espacios cargados desde {self.roi_file}")
        return True
    
    def check_spot_occupancy(self, spot_points):
        """
        Verifica si un espacio está ocupado
        Retorna True si hay un vehículo, False si está libre
        """
        
        polygon = np.array(spot_points, np.int32)
        
       
        for detection in self.detections:
            x, y, w, h = detection['box']
            
            vehicle_center = (x + w//2, y + h//2)
            
           
            result = cv2.pointPolygonTest(polygon, vehicle_center, False)
            if result >= 0: 
                return True
        
        return False
    
    def analyze_parking_availability(self):
        
        occupied = 0
        free = 0
        
        for spot in self.parking_spots:
            is_occupied = self.check_spot_occupancy(spot['points'])
            spot['occupied'] = is_occupied
            
            if is_occupied:
                occupied += 1
            else:
                free += 1
        
        print(f" Análisis completado:")
        print(f"  Libres: {free}")
        print(f"  Ocupados: {occupied}")
        print(f"  Total: {len(self.parking_spots)}")
    
    def visualize_results(self):
        
        img_result = self.image_rgb.copy()
        
        
        for spot in self.parking_spots:
            pts = np.array(spot['points'], np.int32)
            
            if spot['occupied']:
                color = (255, 0, 0) 
                label = "OCUPADO"
            else:
                color = (0, 255, 0)  
                label = "LIBRE"
            
           
            overlay = img_result.copy()
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.3, img_result, 0.7, 0, img_result)
            
            
            cv2.polylines(img_result, [pts], True, color, 3)
            
            
            center = np.mean(pts, axis=0).astype(int)
            cv2.putText(img_result, f"#{spot['id']}", tuple(center - [0, 15]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(img_result, label, tuple(center + [0, 15]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        
        for detection in self.detections:
            x, y, w, h = detection['box']
            cv2.rectangle(img_result, (x, y), (x + w, y + h), (0, 255, 255), 2)
        
        
        occupied = sum(1 for s in self.parking_spots if s['occupied'])
        free = len(self.parking_spots) - occupied
        
        stats_text = [
            f"Total: {len(self.parking_spots)} espacios",
            f"Libres: {free}",
            f"Ocupados: {occupied}"
        ]
        
        y_offset = 30
        for i, text in enumerate(stats_text):
            cv2.putText(img_result, text, (10, y_offset + i*30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(img_result, text, (10, y_offset + i*30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)
        
        
        fig = plt.figure(figsize=(20, 10))
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
        
        fig.suptitle('UDLAP Smart Parking - Sistema Completo', fontsize=16, fontweight='bold')
        
        # Fila 1: Pre-procesamiento
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(self.preprocessed['gray'], cmap='gray')
        ax1.set_title('1. Pre-procesamiento:\nEscala de Grises')
        ax1.axis('off')
        
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(self.preprocessed['edges'], cmap='gray')
        ax2.set_title('2. Pre-procesamiento:\nDetección de Bordes (Canny)')
        ax2.axis('off')
        
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(self.image_rgb)
        ax3.set_title('3. Imagen Original')
        ax3.axis('off')
        
        # Fila 2: Resultados
        ax4 = fig.add_subplot(gs[1, :])
        ax4.imshow(img_result)
        ax4.set_title(f'RESULTADO FINAL - Disponibilidad: {free} libres / {occupied} ocupados', 
                     fontsize=14, fontweight='bold', color='green' if free > 0 else 'red')
        ax4.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        # Guardar resultado
        cv2.imwrite('parking_availability.jpg', cv2.cvtColor(img_result, cv2.COLOR_RGB2BGR))
        print("\n💾 Resultado guardado: parking_availability.jpg")
        
        return img_result

# ============================================
# EJECUCIÓN PRINCIPAL
# ============================================

if __name__ == "__main__":
    IMAGE_PATH = 'parking_lot.jpg'
    ROI_FILE = 'parking_spots.json'
    
    print("=" * 60)
    print(" UDLAP SMART PARKING - SISTEMA COMPLETO")
    print("=" * 60)
    
    try:
        # Inicializar sistema
        system = SmartParkingSystem(IMAGE_PATH, ROI_FILE)
        
        # Paso 1: Cargar imagen
        system.load_image()
        
        # Paso 2: Pre-procesamiento (según propuesta)
        system.preprocess_image()
        
        # Paso 3: Cargar modelo YOLO
        system.load_yolo_model()
        
        # Paso 4: Detectar vehículos
        system.detect_vehicles(confidence_threshold=0.5)
        
        # Paso 5: Definir o cargar espacios de estacionamiento
        if not system.load_parking_spots():
            print("\n  No hay espacios definidos. Iniciando modo interactivo...")
            response = input("¿Deseas definir los espacios ahora? (s/n): ")
            if response.lower() == 's':
                system.define_parking_spots_manual()
            else:
                print(" No se pueden analizar espacios sin definirlos primero")
                exit(1)
        
        # Paso 5: Analizar disponibilidad
        system.analyze_parking_availability()
        
        # Paso 6: Visualizar resultados
        system.visualize_results()
        
        print("\n" + "=" * 60)
        print(" Sistema completado exitosamente")
        print("\n ARCHIVOS GENERADOS:")
        print(f"  - {ROI_FILE} (espacios definidos)")
        print("  - parking_availability.jpg (resultado visual)")
        print("\n PRÓXIMA EJECUCIÓN:")
        print("  Los espacios ya están guardados, solo ejecuta de nuevo")
        print("  para analizar la misma imagen u otra diferente")
        
    except Exception as e:
        print(f"\n Error: {e}")
        import traceback
        traceback.print_exc()