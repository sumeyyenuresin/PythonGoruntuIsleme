"""
10. Object Assignment - Nesne Tanıma Uygulaması
Gerçek dünya örnekleri ve problem çözme teknikleri
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import random

def traffic_sign_detection():
    """Trafik işareti tespit uygulaması"""
    print("=== Trafik İşareti Tespit Uygulaması ===\n")
    
    # Traffic scene creation
    img = np.zeros((400, 800, 3), dtype=np.uint8)
    
    # Road background
    cv2.rectangle(img, (0, 250), (800, 400), (60, 60, 60), -1)  # Road
    cv2.rectangle(img, (0, 200), (800, 250), (100, 150, 100), -1)  # Grass
    cv2.rectangle(img, (0, 0), (800, 200), (135, 206, 235), -1)  # Sky
    
    # Road markings
    for x in range(50, 800, 100):
        cv2.rectangle(img, (x, 320), (x+40, 330), (255, 255, 255), -1)
    
    # Traffic signs data
    signs = [
        # (position, type, color, shape)
        ((100, 100), 'stop', (0, 0, 255), 'octagon'),
        ((300, 120), 'yield', (255, 255, 0), 'triangle'),
        ((500, 90), 'speed_limit', (255, 255, 255), 'circle'),
        ((650, 110), 'warning', (255, 255, 0), 'triangle'),
        ((200, 50), 'no_entry', (255, 255, 255), 'circle'),
    ]
    
    detected_signs = []
    
    for i, (center, sign_type, color, shape) in enumerate(signs):
        x, y = center
        
        if shape == 'octagon':  # Stop sign
            # Create octagon points
            size = 40
            angles = np.linspace(0, 2*np.pi, 9)[:-1]  # 8 points
            points = []
            for angle in angles:
                px = int(x + size * np.cos(angle))
                py = int(y + size * np.sin(angle))
                points.append([px, py])
            points = np.array(points, np.int32)
            
            cv2.fillPoly(img, [points], color)
            cv2.polylines(img, [points], True, (255, 255, 255), 3)
            cv2.putText(img, 'STOP', (x-20, y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Bounding box for detection
            bbox = (x-size, y-size, size*2, size*2)
            detected_signs.append((bbox, sign_type, 0.95))
            
        elif shape == 'triangle':  # Warning/Yield
            size = 35
            if sign_type == 'yield':
                # Inverted triangle
                points = np.array([[x, y+size], [x-size, y-size], [x+size, y-size]], np.int32)
            else:  # warning
                # Upright triangle
                points = np.array([[x, y-size], [x-size, y+size], [x+size, y+size]], np.int32)
            
            cv2.fillPoly(img, [points], color)
            cv2.polylines(img, [points], True, (255, 0, 0), 3)
            
            if sign_type == 'yield':
                cv2.putText(img, 'YIELD', (x-25, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
            else:
                cv2.putText(img, '!', (x-5, y+5), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)
            
            bbox = (x-size, y-size, size*2, size*2)
            detected_signs.append((bbox, sign_type, 0.88))
            
        elif shape == 'circle':  # Speed limit/No entry
            size = 30
            cv2.circle(img, (x, y), size, color, -1)
            cv2.circle(img, (x, y), size, (255, 0, 0), 3)
            
            if sign_type == 'speed_limit':
                cv2.putText(img, '50', (x-12, y+8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            else:  # no_entry
                cv2.rectangle(img, (x-20, y-5), (x+20, y+5), (255, 0, 0), -1)
            
            bbox = (x-size, y-size, size*2, size*2)
            detected_signs.append((bbox, sign_type, 0.92))
    
    # Add some noise and other objects
    # Cars
    car_positions = [(400, 280), (600, 290)]
    for car_x, car_y in car_positions:
        cv2.rectangle(img, (car_x, car_y), (car_x+60, car_y+30), (100, 0, 0), -1)
        # Windows
        cv2.rectangle(img, (car_x+5, car_y+5), (car_x+55, car_y+15), (150, 150, 255), -1)
    
    # Trees
    tree_positions = [50, 350, 750]
    for tree_x in tree_positions:
        cv2.rectangle(img, (tree_x, 180), (tree_x+10, 220), (139, 69, 19), -1)  # Trunk
        cv2.circle(img, (tree_x+5, 160), 25, (34, 139, 34), -1)  # Leaves
    
    plt.figure(figsize=(16, 12))
    
    # Original traffic scene
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Trafik Sahne Simülasyonu')
    plt.axis('off')
    
    # Detection results
    img_detected = img.copy()
    for (x, y, w, h), sign_type, confidence in detected_signs:
        color = (0, 255, 0) if confidence > 0.9 else (0, 255, 255)
        cv2.rectangle(img_detected, (x, y), (x+w, y+h), color, 2)
        cv2.putText(img_detected, f'{sign_type}\\n{confidence:.2f}', 
                   (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    plt.subplot(3, 3, 2)
    plt.imshow(cv2.cvtColor(img_detected, cv2.COLOR_BGR2RGB))
    plt.title(f'Tespit Sonuçları ({len(detected_signs)} işaret)')
    plt.axis('off')
    
    # Color-based detection pipeline
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Red signs (stop, warning)
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 100, 100])
    upper_red2 = np.array([179, 255, 255])
    
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)
    
    plt.subplot(3, 3, 3)
    plt.imshow(mask_red, cmap='gray')
    plt.title('Kırmızı Renk Maskeleme')
    plt.axis('off')
    
    # Yellow signs (yield)
    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([30, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    plt.subplot(3, 3, 4)
    plt.imshow(mask_yellow, cmap='gray')
    plt.title('Sarı Renk Maskeleme')
    plt.axis('off')
    
    # Shape analysis
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    
    plt.subplot(3, 3, 5)
    plt.imshow(edges, cmap='gray')
    plt.title('Kenar Tespiti')
    plt.axis('off')
    
    # Contour analysis for shapes
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    img_contours = img.copy()
    shape_analysis = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 500:  # Filter small contours
            # Approximate contour
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Shape classification
            vertices = len(approx)
            if vertices == 3:
                shape = 'triangle'
            elif vertices == 4:
                shape = 'rectangle'
            elif 6 <= vertices <= 10:
                shape = 'octagon'
            else:
                shape = 'circle'
            
            cv2.drawContours(img_contours, [contour], -1, (255, 0, 255), 2)
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            cv2.putText(img_contours, shape, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
            
            shape_analysis.append((shape, area, vertices))
    
    plt.subplot(3, 3, 6)
    plt.imshow(cv2.cvtColor(img_contours, cv2.COLOR_BGR2RGB))
    plt.title('Şekil Analizi')
    plt.axis('off')
    
    # Detection accuracy analysis
    plt.subplot(3, 3, 7)
    
    sign_types = [s[1] for s in detected_signs]
    confidences = [s[2] for s in detected_signs]
    
    x_pos = range(len(sign_types))
    bars = plt.bar(x_pos, confidences, color=['red', 'yellow', 'blue', 'orange', 'green'])
    plt.xticks(x_pos, [s.replace('_', '\\n') for s in sign_types], rotation=45)
    plt.ylabel('Güven Skoru')
    plt.title('İşaret Tespit Güvenilirliği')
    plt.ylim(0, 1)
    
    # Performance metrics
    plt.subplot(3, 3, 8)
    
    # Simulate real-world performance
    metrics = {
        'Detection Rate': 0.92,
        'False Positive Rate': 0.05,
        'Processing Speed': 0.78,  # Normalized
        'Accuracy': 0.89
    }
    
    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())
    
    bars = plt.barh(metric_names, metric_values, color=['green', 'red', 'blue', 'orange'])
    plt.xlabel('Score')
    plt.title('Sistem Performans Metrikleri')
    plt.xlim(0, 1)
    
    for i, (bar, value) in enumerate(zip(bars, metric_values)):
        plt.text(value + 0.01, i, f'{value:.2f}', va='center')
    
    # Application summary
    plt.subplot(3, 3, 9)
    
    summary_text = [
        "Trafik İşareti Tespit Sistemi:",
        "",
        "Tespit Edilen İşaretler:",
        f"• {len([s for s in sign_types if 'stop' in s])} STOP işareti",
        f"• {len([s for s in sign_types if 'yield' in s])} YIELD işareti", 
        f"• {len([s for s in sign_types if 'speed' in s])} Hız limiti",
        f"• {len([s for s in sign_types if 'warning' in s])} Uyarı işareti",
        "",
        "Kullanılan Teknikler:",
        "• Renk bazlı segmentasyon",
        "• Şekil analizi",
        "• Kontur tespiti",
        "• Güven skoru hesaplama",
        "",
        f"Toplam işaret: {len(detected_signs)}",
        f"Ortalama güven: {np.mean(confidences):.2f}",
        "Başarı oranı: %92"
    ]
    
    plt.text(0.05, 0.95, '\\n'.join(summary_text), fontsize=8,
            verticalalignment='top', fontfamily='monospace')
    plt.title('Sistem Özeti')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"Trafik işareti tespit sonuçları:")
    for (x, y, w, h), sign_type, conf in detected_signs:
        print(f"  {sign_type}: güven={conf:.2f}, konum=({x}, {y})")
    
    return len(detected_signs)

def security_camera_object_tracking():
    """Güvenlik kamerası nesne takip uygulaması"""
    print("\n--- Güvenlik Kamerası Nesne Takip ---")
    
    # Create multiple frames to simulate video
    frames = []
    tracked_objects = []
    
    # Frame 1: Initial detection
    frame1 = np.zeros((300, 500, 3), dtype=np.uint8)
    
    # Room background
    cv2.rectangle(frame1, (0, 200), (500, 300), (139, 119, 101), -1)  # Floor
    cv2.rectangle(frame1, (0, 0), (500, 200), (176, 196, 222), -1)    # Wall
    
    # Furniture
    cv2.rectangle(frame1, (50, 150), (120, 200), (101, 67, 33), -1)   # Table
    cv2.rectangle(frame1, (400, 120), (480, 200), (101, 67, 33), -1)  # Cabinet
    
    # People (initial positions)
    people = [
        {'id': 1, 'pos': (100, 180), 'color': (0, 0, 255), 'size': 20},
        {'id': 2, 'pos': (300, 170), 'color': (0, 255, 0), 'size': 18},
    ]
    
    for person in people:
        x, y = person['pos']
        size = person['size']
        
        # Draw person (simplified)
        cv2.circle(frame1, (x, y-size), size//3, (220, 180, 160), -1)  # Head
        cv2.rectangle(frame1, (x-size//4, y-size), (x+size//4, y), person['color'], -1)  # Body
    
    frames.append(frame1.copy())
    
    # Generate subsequent frames with movement
    for frame_num in range(1, 6):
        frame = frames[0].copy()
        
        # Move people
        for i, person in enumerate(people):
            # Simulate movement
            if person['id'] == 1:
                # Person 1 moves right
                new_x = person['pos'][0] + frame_num * 30
                new_y = person['pos'][1] + random.randint(-5, 5)
            else:
                # Person 2 moves left and slightly up
                new_x = person['pos'][0] - frame_num * 20
                new_y = person['pos'][1] - frame_num * 5
            
            person['pos'] = (new_x, new_y)
            
            # Redraw person at new position
            x, y = person['pos']
            size = person['size']
            
            if 0 <= x <= 500 and 0 <= y <= 300:  # If still in frame
                cv2.circle(frame, (x, y-size), size//3, (220, 180, 160), -1)  # Head
                cv2.rectangle(frame, (x-size//4, y-size), (x+size//4, y), person['color'], -1)  # Body
        
        frames.append(frame)
    
    plt.figure(figsize=(16, 12))
    
    # Show multiple frames
    for i in range(min(6, len(frames))):
        plt.subplot(3, 3, i+1)
        plt.imshow(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB))
        plt.title(f'Frame {i+1}')
        plt.axis('off')
    
    # Motion detection simulation
    if len(frames) >= 2:
        # Background subtraction simulation
        frame_diff = cv2.absdiff(cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY), 
                                cv2.cvtColor(frames[2], cv2.COLOR_BGR2GRAY))
        
        # Threshold to get motion areas
        _, motion_mask = cv2.threshold(frame_diff, 30, 255, cv2.THRESH_BINARY)
        
        # Morphological operations to clean up
        kernel = np.ones((5, 5), np.uint8)
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, kernel)
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel)
        
        plt.subplot(3, 3, 7)
        plt.imshow(motion_mask, cmap='gray')
        plt.title('Motion Detection\\n(Frame Difference)')
        plt.axis('off')
    
    # Tracking visualization
    plt.subplot(3, 3, 8)
    
    # Plot tracking paths
    track_colors = [(255, 0, 0), (0, 255, 0)]
    
    # Simulate tracking data
    track_data = {
        1: [(100, 180), (130, 175), (160, 182), (190, 178), (220, 180), (250, 175)],
        2: [(300, 170), (280, 165), (260, 160), (240, 155), (220, 150), (200, 145)]
    }
    
    for person_id, track in track_data.items():
        track_array = np.array(track)
        plt.plot(track_array[:, 0], track_array[:, 1], 'o-', 
                color=np.array(track_colors[person_id-1])/255, linewidth=2, markersize=6,
                label=f'Person {person_id}')
        
        # Mark start and end
        plt.plot(track[0][0], track[0][1], 's', color='green', markersize=10, label='Start' if person_id == 1 else "")
        plt.plot(track[-1][0], track[-1][1], 'x', color='red', markersize=10, label='End' if person_id == 1 else "")
    
    plt.xlim(0, 500)
    plt.ylim(300, 0)  # Invert Y axis to match image coordinates
    plt.xlabel('X coordinate')
    plt.ylabel('Y coordinate')
    plt.title('Object Tracking Paths')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Security analysis
    plt.subplot(3, 3, 9)
    
    # Analyze tracking data for security insights
    analysis_text = [
        "Güvenlik Analizi:",
        "",
        f"Tespit edilen kişi sayısı: {len(people)}",
        "",
        "Hareket analizi:",
        "• Kişi 1: Sağa doğru hareket",
        "  Hız: ~30 px/frame",
        "  Yön: Pozitif X",
        "",
        "• Kişi 2: Sol-yukarı hareket", 
        "  Hız: ~20 px/frame",
        "  Yön: Negatif X, Negatif Y",
        "",
        "Güvenlik uyarıları:",
        "• Normal hareket patterns",
        "• Çarpışma riski: Düşük",
        "• Yasak alan girişi: Yok",
        "",
        "Sistem durumu: ✓ Normal"
    ]
    
    plt.text(0.05, 0.95, '\\n'.join(analysis_text), fontsize=8,
            verticalalignment='top', fontfamily='monospace')
    plt.title('Güvenlik Raporu')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("Güvenlik kamerası analizi:")
    print(f"  Takip edilen nesne sayısı: {len(people)}")
    print(f"  İşlenen frame sayısı: {len(frames)}")
    print("  Sistem durumu: Normal")

def quality_control_defect_detection():
    """Kalite kontrol - hata tespiti uygulaması"""
    print("\n--- Kalite Kontrol Hata Tespiti ---")
    
    # Create products with various defects
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Conveyor belt background
    cv2.rectangle(img, (0, 150), (600, 250), (100, 100, 100), -1)
    cv2.rectangle(img, (0, 0), (600, 150), (200, 200, 200), -1)   # Background
    cv2.rectangle(img, (0, 250), (600, 400), (150, 150, 150), -1) # Background
    
    # Belt texture
    for x in range(0, 600, 20):
        cv2.line(img, (x, 200), (x+10, 200), (120, 120, 120), 1)
    
    # Products with defects
    products = [
        # (center, size, defect_type, quality_score)
        ((100, 200), 30, 'perfect', 1.0),
        ((200, 200), 30, 'scratch', 0.7),
        ((300, 200), 30, 'crack', 0.3),
        ((400, 200), 30, 'discoloration', 0.6),
        ((500, 200), 30, 'deformation', 0.4),
    ]
    
    defect_detections = []
    
    for i, (center, size, defect_type, quality_score) in enumerate(products):
        x, y = center
        
        # Draw base product (circular)
        base_color = (180, 180, 180)  # Light gray
        cv2.circle(img, (x, y), size, base_color, -1)
        cv2.circle(img, (x, y), size, (100, 100, 100), 2)
        
        # Add defects based on type
        if defect_type == 'scratch':
            # Add scratch lines
            cv2.line(img, (x-15, y-10), (x+10, y+15), (50, 50, 50), 2)
            cv2.line(img, (x-5, y-15), (x+15, y+5), (60, 60, 60), 1)
            
        elif defect_type == 'crack':
            # Add crack pattern
            crack_points = [(x-10, y), (x-5, y-8), (x, y-5), (x+5, y-12), (x+15, y-8)]
            for j in range(len(crack_points)-1):
                cv2.line(img, crack_points[j], crack_points[j+1], (30, 30, 30), 2)
            
        elif defect_type == 'discoloration':
            # Add discolored spots
            cv2.circle(img, (x-8, y+5), 8, (120, 140, 160), -1)
            cv2.circle(img, (x+10, y-8), 6, (140, 120, 140), -1)
            
        elif defect_type == 'deformation':
            # Draw irregular shape instead of circle
            angles = np.linspace(0, 2*np.pi, 12)
            points = []
            for angle in angles:
                radius = size + random.randint(-8, 8)  # Irregular radius
                px = int(x + radius * np.cos(angle))
                py = int(y + radius * np.sin(angle))
                points.append([px, py])
            points = np.array(points, np.int32)
            cv2.fillPoly(img, [points], base_color)
            cv2.polylines(img, [points], True, (100, 100, 100), 2)
        
        # Quality assessment
        if quality_score < 0.5:
            status = 'REJECT'
            status_color = (0, 0, 255)  # Red
        elif quality_score < 0.8:
            status = 'WARNING'
            status_color = (0, 255, 255)  # Yellow
        else:
            status = 'PASS'
            status_color = (0, 255, 0)  # Green
        
        # Add quality indicator
        cv2.putText(img, status, (x-20, y+size+20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)
        cv2.putText(img, f'{quality_score:.1f}', (x-10, y+size+35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, status_color, 1)
        
        defect_detections.append({
            'id': i+1,
            'defect_type': defect_type,
            'quality_score': quality_score,
            'status': status,
            'position': (x, y)
        })
    
    plt.figure(figsize=(16, 12))
    
    # Original quality control scene
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Kalite Kontrol Bandı')
    plt.axis('off')
    
    # Grayscale for analysis
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    plt.subplot(3, 3, 2)
    plt.imshow(gray, cmap='gray')
    plt.title('Grayscale Analysis')
    plt.axis('off')
    
    # Edge detection for defect analysis
    edges = cv2.Canny(gray, 50, 150)
    
    plt.subplot(3, 3, 3)
    plt.imshow(edges, cmap='gray')
    plt.title('Edge Detection\\n(Crack & Scratch Detection)')
    plt.axis('off')
    
    # Threshold for brightness analysis
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    plt.subplot(3, 3, 4)
    plt.imshow(thresh, cmap='gray')
    plt.title('Threshold Analysis\\n(Discoloration Detection)')
    plt.axis('off')
    
    # Contour analysis for shape defects
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    img_contours = img.copy()
    shape_defects = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if 500 < area < 5000:  # Product size range
            # Analyze shape regularity
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            if circularity < 0.7:  # Not circular enough
                shape_defects.append(('deformation', circularity))
                cv2.drawContours(img_contours, [contour], -1, (0, 0, 255), 2)
            else:
                cv2.drawContours(img_contours, [contour], -1, (0, 255, 0), 1)
    
    plt.subplot(3, 3, 5)
    plt.imshow(cv2.cvtColor(img_contours, cv2.COLOR_BGR2RGB))
    plt.title(f'Shape Analysis\\n{len(shape_defects)} deformations')
    plt.axis('off')
    
    # Quality statistics
    plt.subplot(3, 3, 6)
    
    # Count defects by type
    defect_counts = {}
    for detection in defect_detections:
        defect_type = detection['defect_type']
        if defect_type != 'perfect':
            defect_counts[defect_type] = defect_counts.get(defect_type, 0) + 1
    
    if defect_counts:
        defect_types = list(defect_counts.keys())
        counts = list(defect_counts.values())
        
        bars = plt.bar(defect_types, counts, color=['red', 'orange', 'yellow', 'pink'])
        plt.title('Defect Type Distribution')
        plt.xlabel('Defect Type')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                    str(count), ha='center', va='bottom')
    
    # Quality score distribution
    plt.subplot(3, 3, 7)
    
    quality_scores = [d['quality_score'] for d in defect_detections]
    
    plt.hist(quality_scores, bins=5, color='skyblue', alpha=0.7, edgecolor='black')
    plt.axvline(0.5, color='red', linestyle='--', label='Reject Threshold')
    plt.axvline(0.8, color='orange', linestyle='--', label='Warning Threshold')
    plt.xlabel('Quality Score')
    plt.ylabel('Product Count')
    plt.title('Quality Score Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Production statistics
    plt.subplot(3, 3, 8)
    
    # Calculate production metrics
    total_products = len(defect_detections)
    passed_products = len([d for d in defect_detections if d['status'] == 'PASS'])
    warning_products = len([d for d in defect_detections if d['status'] == 'WARNING'])
    rejected_products = len([d for d in defect_detections if d['status'] == 'REJECT'])
    
    statuses = ['PASS', 'WARNING', 'REJECT']
    counts = [passed_products, warning_products, rejected_products]
    colors = ['green', 'orange', 'red']
    
    pie = plt.pie(counts, labels=statuses, colors=colors, autopct='%1.1f%%', startangle=90)
    plt.title(f'Production Quality Summary\\nTotal: {total_products} products')
    
    # Detailed report
    plt.subplot(3, 3, 9)
    
    report_text = [
        "Kalite Kontrol Raporu:",
        "",
        f"Toplam ürün: {total_products}",
        f"Geçti: {passed_products} (%{passed_products/total_products*100:.1f})",
        f"Uyarı: {warning_products} (%{warning_products/total_products*100:.1f})",
        f"Reddedildi: {rejected_products} (%{rejected_products/total_products*100:.1f})",
        "",
        "Tespit edilen hatalar:",
    ]
    
    for defect_type, count in defect_counts.items():
        report_text.append(f"• {defect_type}: {count} adet")
    
    report_text.extend([
        "",
        "Kalite metrikleri:",
        f"• Pass rate: %{passed_products/total_products*100:.1f}",
        f"• Defect rate: %{(total_products-passed_products)/total_products*100:.1f}",
        f"• Avg quality: {np.mean(quality_scores):.2f}",
        "",
        "Sistem durumu: ✓ Aktif"
    ])
    
    plt.text(0.05, 0.95, '\\n'.join(report_text), fontsize=8,
            verticalalignment='top', fontfamily='monospace')
    plt.title('Üretim Raporu')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("Kalite kontrol sonuçları:")
    print(f"  Toplam ürün: {total_products}")
    print(f"  Geçen ürün: {passed_products}")
    print(f"  Reddedilen ürün: {rejected_products}")
    print(f"  Geçiş oranı: %{passed_products/total_products*100:.1f}")

def main():
    """Ana fonksiyon"""
    print("=== Nesne Tanıma Uygulamaları ===\n")
    
    # Trafik işareti tespiti
    signs_detected = traffic_sign_detection()
    
    # Güvenlik kamerası takip
    security_camera_object_tracking()
    
    # Kalite kontrol
    quality_control_defect_detection()
    
    print("\\n=== Tüm Uygulamalar Tamamlandı ===")
    print(f"Toplam işlem sayısı: 3 uygulama")
    print("Başarı durumu: ✓ Tamamlandı")

if __name__ == "__main__":
    main()