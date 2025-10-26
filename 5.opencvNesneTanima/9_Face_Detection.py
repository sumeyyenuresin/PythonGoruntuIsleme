"""
9. Face Detection - Yüz Tespiti
OpenCV ile Haar Cascade ve DNN tabanlı yüz tanıma
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def haar_cascade_face_detection():
    """Haar Cascade ile yüz tespiti"""
    print("=== Haar Cascade Yüz Tespiti ===\n")
    
    # Simulated face-like patterns for demo
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Create face-like elliptical shapes
    face_positions = [
        ((150, 150), (60, 80)),  # Face 1
        ((400, 150), (50, 70)),  # Face 2
        ((275, 300), (55, 75)),  # Face 3
    ]
    
    for i, (center, axes) in enumerate(face_positions):
        # Face oval
        cv2.ellipse(img, center, axes, 0, 0, 360, (220, 180, 160), -1)
        
        # Eyes
        eye_y = center[1] - 20
        left_eye = (center[0] - 20, eye_y)
        right_eye = (center[0] + 20, eye_y)
        
        cv2.ellipse(img, left_eye, (8, 6), 0, 0, 360, (50, 50, 50), -1)
        cv2.ellipse(img, right_eye, (8, 6), 0, 0, 360, (50, 50, 50), -1)
        
        # Nose
        nose_points = np.array([
            [center[0]-3, center[1]-5],
            [center[0]+3, center[1]-5],
            [center[0], center[1]+10]
        ], np.int32)
        cv2.fillPoly(img, [nose_points], (180, 140, 120))
        
        # Mouth
        mouth_center = (center[0], center[1] + 25)
        cv2.ellipse(img, mouth_center, (15, 8), 0, 0, 180, (120, 80, 80), -1)
        
        # Hair
        hair_center = (center[0], center[1] - axes[1] + 10)
        cv2.ellipse(img, hair_center, (axes[0]+5, 25), 0, 0, 180, (80, 60, 40), -1)
    
    # Add some noise and non-face objects
    cv2.rectangle(img, (50, 50), (100, 100), (100, 150, 200), -1)  # Blue rectangle
    cv2.circle(img, (500, 50), 30, (100, 200, 100), -1)  # Green circle
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    plt.figure(figsize=(15, 12))
    
    # Original image
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Simulated Faces')
    plt.axis('off')
    
    # Gray version
    plt.subplot(3, 3, 2)
    plt.imshow(gray, cmap='gray')
    plt.title('Grayscale')
    plt.axis('off')
    
    # Note: In a real scenario, you would use pre-trained Haar cascades
    # Since we can't load actual cascade files, we'll simulate the process
    
    # Simulate face detection results
    detected_faces = [
        (90, 90, 120, 160),   # x, y, width, height for face 1
        (350, 85, 100, 140),  # face 2
        (220, 230, 110, 150)  # face 3
    ]
    
    # Draw detection rectangles
    img_detected = img.copy()
    for (x, y, w, h) in detected_faces:
        cv2.rectangle(img_detected, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(img_detected, 'Face', (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    plt.subplot(3, 3, 3)
    plt.imshow(cv2.cvtColor(img_detected, cv2.COLOR_BGR2RGB))
    plt.title(f'Detected Faces ({len(detected_faces)})')
    plt.axis('off')
    
    # Simulate different scale factors
    scale_factors = [1.1, 1.2, 1.3]
    
    for i, scale_factor in enumerate(scale_factors):
        # Simulate detection with different parameters
        if scale_factor == 1.1:
            # More sensitive - might detect more false positives
            simulated_detections = detected_faces + [(80, 80, 40, 40)]  # Extra detection
        elif scale_factor == 1.2:
            # Balanced
            simulated_detections = detected_faces
        else:
            # Less sensitive - might miss some faces
            simulated_detections = detected_faces[:-1]  # Miss one face
        
        img_scale = img.copy()
        for (x, y, w, h) in simulated_detections:
            cv2.rectangle(img_scale, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(img_scale, f'SF:{scale_factor}', (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        
        plt.subplot(3, 3, i + 4)
        plt.imshow(cv2.cvtColor(img_scale, cv2.COLOR_BGR2RGB))
        plt.title(f'Scale Factor: {scale_factor}\\n{len(simulated_detections)} detections')
        plt.axis('off')
    
    # Multi-scale analysis
    plt.subplot(3, 3, 7)
    
    scales = ['1.1', '1.2', '1.3']
    detection_counts = [4, 3, 2]  # Based on our simulation
    
    bars = plt.bar(scales, detection_counts, color=['red', 'green', 'blue'], alpha=0.7)
    plt.title('Scale Factor vs Detection Count')
    plt.xlabel('Scale Factor')
    plt.ylabel('Number of Detections')
    
    for bar, count in zip(bars, detection_counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                str(count), ha='center', va='bottom')
    
    # Haar Cascade principles
    plt.subplot(3, 3, 8)
    
    # Simulate Haar-like features
    feature_img = np.ones((100, 100), dtype=np.uint8) * 128
    
    # Edge feature
    feature_img[20:80, 20:40] = 255
    feature_img[20:80, 40:60] = 0
    
    plt.imshow(feature_img, cmap='gray')
    plt.title('Haar-like Feature\\n(Edge Detection)')
    plt.axis('off')
    
    # Algorithm comparison
    plt.subplot(3, 3, 9)
    
    comparison_text = [
        "Haar Cascade Özellikleri:",
        "",
        "Avantajları:",
        "• Hızlı işlem",
        "• Düşük hesap maliyeti",
        "• Real-time uygulamalar",
        "• CPU'da çalışabilir",
        "",
        "Dezavantajları:",
        "• Frontal yüzlerde etkili",
        "• Açı değişimlerine hassas",
        "• False positive oranı",
        "• Aydınlatma duyarlılığı",
        "",
        "Parametreler:",
        "• scaleFactor: 1.05-1.4",
        "• minNeighbors: 3-6",
        "• minSize: (30,30)"
    ]
    
    plt.text(0.05, 0.95, '\\n'.join(comparison_text), fontsize=8,
            verticalalignment='top')
    plt.title('Haar Cascade Analizi')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"Haar Cascade simülasyonu: {len(detected_faces)} yüz tespit edildi")
    
    return img, detected_faces

def dnn_face_detection():
    """DNN tabanlı yüz tespiti simülasyonu"""
    print("\n--- DNN Yüz Tespiti ---")
    
    # More complex scene with various angles and conditions
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Create more realistic face scenarios
    face_scenarios = [
        # (center, size, angle, brightness)
        ((100, 100), 40, 0, 200),      # Normal front face
        ((250, 120), 35, -15, 150),    # Slightly rotated, darker
        ((400, 100), 45, 30, 180),     # Rotated right
        ((150, 280), 30, 0, 220),      # Small bright face
        ((350, 300), 50, -45, 130),    # Large rotated dark face
        ((500, 250), 25, 60, 190),     # Small rotated face
    ]
    
    for i, (center, size, angle, brightness) in enumerate(face_scenarios):
        # Create rotated face
        face_img = np.zeros((size*3, size*3, 3), dtype=np.uint8)
        face_center = (size*3//2, size*3//2)
        
        # Face shape
        cv2.ellipse(face_img, face_center, (size//2, int(size*0.65)), 
                   0, 0, 360, (brightness-40, brightness-60, brightness-80), -1)
        
        # Features
        eye_offset = size//4
        cv2.circle(face_img, (face_center[0]-eye_offset//2, face_center[1]-size//6), 
                  size//12, (50, 50, 50), -1)
        cv2.circle(face_img, (face_center[0]+eye_offset//2, face_center[1]-size//6), 
                  size//12, (50, 50, 50), -1)
        
        # Rotate face
        if angle != 0:
            rotation_matrix = cv2.getRotationMatrix2D(face_center, angle, 1.0)
            face_img = cv2.warpAffine(face_img, rotation_matrix, (size*3, size*3))
        
        # Place in main image
        y1, y2 = max(0, center[1]-size), min(400, center[1]+size)
        x1, x2 = max(0, center[0]-size), min(600, center[0]+size)
        
        face_y1 = max(0, size - (center[1] - y1))
        face_y2 = face_y1 + (y2 - y1)
        face_x1 = max(0, size - (center[0] - x1))
        face_x2 = face_x1 + (x2 - x1)
        
        if face_y2 <= face_img.shape[0] and face_x2 <= face_img.shape[1]:
            img[y1:y2, x1:x2] = cv2.add(img[y1:y2, x1:x2], 
                                       face_img[face_y1:face_y2, face_x1:face_x2])
    
    # Add background elements
    cv2.rectangle(img, (0, 350), (600, 400), (60, 80, 100), -1)  # Ground
    cv2.rectangle(img, (450, 0), (500, 200), (100, 100, 100), -1)  # Building
    
    # Add lighting variation
    gradient = np.linspace(0.7, 1.3, 600)
    for i in range(600):
        img[:, i] = np.clip(img[:, i] * gradient[i], 0, 255).astype(np.uint8)
    
    plt.figure(figsize=(15, 10))
    
    # Original complex scene
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Complex Scene\\n(Various angles & lighting)')
    plt.axis('off')
    
    # Simulate DNN detection with confidence scores
    dnn_detections = [
        # (x, y, w, h, confidence, angle_tolerance)
        (70, 60, 60, 80, 0.95, True),    # High confidence front face
        (220, 80, 60, 80, 0.87, True),   # Good confidence rotated
        (370, 70, 70, 90, 0.92, True),   # High confidence rotated
        (120, 240, 60, 80, 0.78, True),  # Medium confidence
        (320, 250, 80, 100, 0.83, True), # Good confidence large rotated
        (475, 210, 50, 70, 0.71, True),  # Lower confidence small
    ]
    
    # Different confidence thresholds
    confidence_thresholds = [0.5, 0.7, 0.9]
    
    for i, threshold in enumerate(confidence_thresholds):
        img_conf = img.copy()
        valid_detections = [d for d in dnn_detections if d[4] >= threshold]
        
        for (x, y, w, h, conf, _) in valid_detections:
            color = (0, int(255 * conf), int(255 * (1-conf)))
            cv2.rectangle(img_conf, (x, y), (x+w, y+h), color, 2)
            cv2.putText(img_conf, f'{conf:.2f}', (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        plt.subplot(2, 3, i + 2)
        plt.imshow(cv2.cvtColor(img_conf, cv2.COLOR_BGR2RGB))
        plt.title(f'DNN Threshold: {threshold}\\n{len(valid_detections)} faces')
        plt.axis('off')
        
        print(f"DNN Threshold {threshold}: {len(valid_detections)} yüz tespit edildi")
    
    # Confidence distribution
    plt.subplot(2, 3, 5)
    
    confidences = [d[4] for d in dnn_detections]
    
    plt.hist(confidences, bins=10, alpha=0.7, color='blue', edgecolor='black')
    plt.axvline(0.5, color='red', linestyle='--', label='Threshold 0.5')
    plt.axvline(0.7, color='orange', linestyle='--', label='Threshold 0.7')
    plt.axvline(0.9, color='green', linestyle='--', label='Threshold 0.9')
    plt.xlabel('Confidence Score')
    plt.ylabel('Number of Detections')
    plt.title('DNN Confidence Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Algorithm comparison summary
    plt.subplot(2, 3, 6)
    
    comparison_data = {
        'Method': ['Haar\\nCascade', 'DNN\\nCaffe', 'DNN\\nTensorFlow', 'DNN\\nPyTorch'],
        'Accuracy': [75, 92, 95, 94],
        'Speed': [95, 70, 65, 68],
        'Angle_Tolerance': [30, 85, 90, 88]
    }
    
    x = np.arange(len(comparison_data['Method']))
    width = 0.25
    
    bars1 = plt.bar(x - width, comparison_data['Accuracy'], width, 
                   label='Accuracy %', color='green', alpha=0.7)
    bars2 = plt.bar(x, comparison_data['Speed'], width, 
                   label='Speed %', color='blue', alpha=0.7)
    bars3 = plt.bar(x + width, comparison_data['Angle_Tolerance'], width, 
                   label='Angle Tolerance %', color='orange', alpha=0.7)
    
    plt.xlabel('Detection Method')
    plt.ylabel('Performance %')
    plt.title('Face Detection Algorithm Comparison')
    plt.xticks(x, comparison_data['Method'])
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.show()
    
    return img, dnn_detections

def face_detection_pipeline():
    """Complete face detection pipeline"""
    print("\n--- Yüz Tespit Pipeline ---")
    
    # Create a surveillance-like scenario
    img = np.zeros((300, 800, 3), dtype=np.uint8)
    
    # Background (room/corridor)
    cv2.rectangle(img, (0, 200), (800, 300), (80, 60, 40), -1)  # Floor
    cv2.rectangle(img, (0, 0), (800, 50), (120, 100, 80), -1)   # Ceiling
    
    # People at different distances and poses
    people_data = [
        # (x, face_size, body_height, pose_angle)
        (100, 25, 80, 0),    # Far person
        (250, 35, 120, -10), # Medium distance, slight turn
        (450, 45, 160, 15),  # Close person, turned
        (600, 30, 100, 0),   # Medium distance
        (700, 40, 140, -20), # Close, turned away more
    ]
    
    detected_faces = []
    
    for i, (x, face_size, body_height, angle) in enumerate(people_data):
        # Body (rectangle)
        body_width = face_size
        body_x = x - body_width // 2
        body_y = 200 - body_height
        
        cv2.rectangle(img, (body_x, body_y), (body_x + body_width, 200), 
                     (60, 80, 120), -1)
        
        # Head/Face
        face_y = body_y - face_size
        face_center = (x, face_y + face_size // 2)
        
        # Face detectability based on angle
        if abs(angle) < 45:  # Detectable face
            cv2.circle(img, face_center, face_size // 2, (200, 180, 160), -1)
            
            # Add facial features for detection
            if abs(angle) < 30:  # Clear facial features
                # Eyes
                eye_y = face_center[1] - face_size // 6
                left_eye = (face_center[0] - face_size // 6, eye_y)
                right_eye = (face_center[0] + face_size // 6, eye_y)
                
                cv2.circle(img, left_eye, 2, (50, 50, 50), -1)
                cv2.circle(img, right_eye, 2, (50, 50, 50), -1)
                
                # Mouth
                mouth = (face_center[0], face_center[1] + face_size // 4)
                cv2.ellipse(img, mouth, (face_size // 8, face_size // 12), 0, 0, 180, (120, 80, 80), -1)
            
            # Calculate detection probability based on size and angle
            size_factor = min(1.0, face_size / 30.0)  # Normalize to size 30
            angle_factor = max(0.0, (45 - abs(angle)) / 45.0)
            detection_prob = size_factor * angle_factor * 0.9  # Base 90% for perfect conditions
            
            if detection_prob > 0.5:  # Threshold for detection
                face_rect = (x - face_size//2, face_y, face_size, face_size)
                detected_faces.append((face_rect, detection_prob))
        
        else:  # Face too angled - draw as side profile
            cv2.ellipse(img, face_center, (face_size//3, face_size//2), angle, 0, 180, 
                       (200, 180, 160), -1)
    
    plt.figure(figsize=(15, 12))
    
    # Original surveillance scene
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Surveillance Scene\\n(Multiple People)')
    plt.axis('off')
    
    # Face detection results
    img_detected = img.copy()
    
    for (x, y, w, h), prob in detected_faces:
        confidence_color = (0, int(255 * prob), int(255 * (1-prob)))
        cv2.rectangle(img_detected, (x, y), (x+w, y+h), confidence_color, 2)
        cv2.putText(img_detected, f'{prob:.2f}', (x, y-5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, confidence_color, 1)
    
    plt.subplot(3, 3, 2)
    plt.imshow(cv2.cvtColor(img_detected, cv2.COLOR_BGR2RGB))
    plt.title(f'Detection Results\\n{len(detected_faces)} faces detected')
    plt.axis('off')
    
    # Processing steps visualization
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    plt.subplot(3, 3, 3)
    plt.imshow(gray, cmap='gray')
    plt.title('Grayscale Conversion')
    plt.axis('off')
    
    # Histogram equalization
    equalized = cv2.equalizeHist(gray)
    
    plt.subplot(3, 3, 4)
    plt.imshow(equalized, cmap='gray')
    plt.title('Histogram Equalization')
    plt.axis('off')
    
    # Edge detection for analysis
    edges = cv2.Canny(equalized, 50, 150)
    
    plt.subplot(3, 3, 5)
    plt.imshow(edges, cmap='gray')
    plt.title('Edge Detection')
    plt.axis('off')
    
    # Face size analysis
    plt.subplot(3, 3, 6)
    
    if detected_faces:
        face_sizes = [w * h for (x, y, w, h), _ in detected_faces]
        face_confidences = [prob for _, prob in detected_faces]
        
        plt.scatter(face_sizes, face_confidences, c=face_confidences, 
                   cmap='viridis', s=100, alpha=0.7)
        plt.xlabel('Face Area (pixels)')
        plt.ylabel('Detection Confidence')
        plt.title('Face Size vs Confidence')
        plt.colorbar(label='Confidence')
        plt.grid(True, alpha=0.3)
    
    # Detection pipeline flowchart simulation
    plt.subplot(3, 3, 7)
    
    pipeline_steps = [
        "1. Image Acquisition",
        "2. Preprocessing",
        "   • Grayscale conversion", 
        "   • Histogram equalization",
        "   • Noise reduction",
        "3. Face Detection",
        "   • Multi-scale scanning",
        "   • Feature matching",
        "   • Confidence scoring",
        "4. Post-processing",
        "   • Non-max suppression",
        "   • Confidence filtering",
        "   • Result validation"
    ]
    
    plt.text(0.05, 0.95, '\\n'.join(pipeline_steps), fontsize=9,
            verticalalignment='top', fontfamily='monospace')
    plt.title('Detection Pipeline')
    plt.axis('off')
    
    # Performance metrics
    plt.subplot(3, 3, 8)
    
    # Simulate performance metrics
    metrics = {
        'True Positives': len(detected_faces),
        'False Positives': 1,  # Simulated
        'False Negatives': 2,  # Simulated (missed faces)
        'True Negatives': 100  # Simulated (non-face regions correctly ignored)
    }
    
    # Calculate performance metrics
    precision = metrics['True Positives'] / (metrics['True Positives'] + metrics['False Positives'])
    recall = metrics['True Positives'] / (metrics['True Positives'] + metrics['False Negatives'])
    f1_score = 2 * (precision * recall) / (precision + recall)
    
    metric_names = ['Precision', 'Recall', 'F1-Score']
    metric_values = [precision, recall, f1_score]
    
    bars = plt.bar(metric_names, metric_values, color=['lightblue', 'lightgreen', 'lightcoral'])
    plt.title('Detection Performance Metrics')
    plt.ylabel('Score')
    plt.ylim(0, 1)
    
    for bar, value in zip(bars, metric_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom')
    
    # Real-time performance simulation
    plt.subplot(3, 3, 9)
    
    # Simulate processing times for different methods
    methods = ['Haar\\nCascade', 'DNN\\nCaffe', 'DNN\\nTensorFlow', 'MTCNN']
    fps_values = [30, 15, 12, 8]  # Frames per second
    accuracy_values = [75, 90, 93, 95]  # Accuracy percentage
    
    fig_ax = plt.gca()
    
    # Dual axis plot
    ax2 = fig_ax.twinx()
    
    line1 = fig_ax.plot(methods, fps_values, 'bo-', label='FPS', linewidth=2)
    line2 = ax2.plot(methods, accuracy_values, 'ro-', label='Accuracy %', linewidth=2)
    
    fig_ax.set_xlabel('Detection Method')
    fig_ax.set_ylabel('Frames Per Second', color='blue')
    ax2.set_ylabel('Accuracy %', color='red')
    
    fig_ax.tick_params(axis='y', labelcolor='blue')
    ax2.tick_params(axis='y', labelcolor='red')
    
    plt.title('Speed vs Accuracy Trade-off')
    
    # Add value labels
    for i, (fps, acc) in enumerate(zip(fps_values, accuracy_values)):
        fig_ax.text(i, fps + 1, str(fps), ha='center', va='bottom', color='blue')
        ax2.text(i, acc + 1, str(acc), ha='center', va='bottom', color='red')
    
    plt.tight_layout()
    plt.show()
    
    print(f"Pipeline sonucu: {len(detected_faces)} yüz tespit edildi")
    print(f"Ortalama güven skoru: {np.mean([prob for _, prob in detected_faces]):.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1-Score: {f1_score:.3f}")

def main():
    """Ana fonksiyon"""
    print("=== OpenCV Face Detection ===\n")
    
    # Haar Cascade face detection
    img1, haar_faces = haar_cascade_face_detection()
    
    # DNN face detection
    img2, dnn_faces = dnn_face_detection()
    
    # Complete pipeline
    face_detection_pipeline()
    
    print("\n=== Face Detection Tamamlandı ===")

if __name__ == "__main__":
    main()