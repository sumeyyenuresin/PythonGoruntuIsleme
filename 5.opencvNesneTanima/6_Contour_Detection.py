"""
6. Contour Detection - Kontur Tespiti
OpenCV ile kontur bulma, analiz etme ve şekil tanıma
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def basic_contour_detection():
    """Temel kontur tespiti"""
    print("=== Temel Kontur Tespiti ===\n")
    
    # Test görüntüsü oluştur
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Farklı şekiller çiz
    cv2.rectangle(img, (50, 50), (150, 150), (255, 255, 255), -1)
    cv2.circle(img, (250, 100), 50, (255, 255, 255), -1)
    cv2.ellipse(img, (400, 100), (40, 60), 0, 0, 360, (255, 255, 255), -1)
    
    # Üçgen
    triangle = np.array([[100, 250], [200, 200], [250, 300]], np.int32)
    cv2.fillPoly(img, [triangle], (255, 255, 255))
    
    # L şekli
    L_shape = np.array([
        [350, 250], [450, 250], [450, 280],
        [380, 280], [380, 350], [350, 350]
    ], np.int32)
    cv2.fillPoly(img, [L_shape], (255, 255, 255))
    
    # İç boşluklu şekil
    cv2.rectangle(img, (480, 200), (580, 300), (255, 255, 255), -1)
    cv2.rectangle(img, (510, 230), (550, 270), (0, 0, 0), -1)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Farklı kontur bulma modları
    retrieval_modes = [
        (cv2.RETR_EXTERNAL, 'RETR_EXTERNAL'),
        (cv2.RETR_LIST, 'RETR_LIST'),
        (cv2.RETR_CCOMP, 'RETR_CCOMP'),
        (cv2.RETR_TREE, 'RETR_TREE')
    ]
    
    plt.figure(figsize=(15, 12))
    
    # Orijinal görüntü
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    # Gri seviye
    plt.subplot(3, 3, 2)
    plt.imshow(gray, cmap='gray')
    plt.title('Gri Seviye')
    plt.axis('off')
    
    for i, (mode, mode_name) in enumerate(retrieval_modes):
        # Konturları bul
        contours, hierarchy = cv2.findContours(gray, mode, cv2.CHAIN_APPROX_SIMPLE)
        
        # Konturları çiz
        img_contours = img.copy()
        
        # Her konturu farklı renkle çiz
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), 
                 (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 128, 0)]
        
        for j, contour in enumerate(contours):
            color = colors[j % len(colors)]
            cv2.drawContours(img_contours, [contour], -1, color, 2)
            
            # Kontur numarası
            if len(contour) > 0:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    cv2.putText(img_contours, str(j), (cx-10, cy+5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        plt.subplot(3, 3, i + 3)
        plt.imshow(cv2.cvtColor(img_contours, cv2.COLOR_BGR2RGB))
        plt.title(f'{mode_name}\\n{len(contours)} kontur')
        plt.axis('off')
        
        print(f"{mode_name}: {len(contours)} kontur bulundu")
        
        # Hierarchy bilgisi (sadece RETR_TREE için detaylı)
        if mode == cv2.RETR_TREE and hierarchy is not None:
            print(f"  Hierarchy shape: {hierarchy.shape}")
            for j, h in enumerate(hierarchy[0][:5]):  # İlk 5'i göster
                print(f"    Kontur {j}: [next={h[0]}, prev={h[1]}, child={h[2]}, parent={h[3]}]")
    
    plt.subplot(3, 3, 7)
    plt.text(0.1, 0.9, 'Kontur Bulma Modları:', fontsize=10, weight='bold')
    plt.text(0.1, 0.8, '• EXTERNAL: Sadece dış konturlar', fontsize=8)
    plt.text(0.1, 0.7, '• LIST: Tüm konturlar (hiyerarşisiz)', fontsize=8)
    plt.text(0.1, 0.6, '• CCOMP: 2-seviye hiyerarşi', fontsize=8)
    plt.text(0.1, 0.5, '• TREE: Tam hiyerarşi', fontsize=8)
    plt.text(0.1, 0.4, 'Yaklaştırma Modları:', fontsize=9, weight='bold')
    plt.text(0.1, 0.3, '• CHAIN_APPROX_NONE: Tüm noktalar', fontsize=8)
    plt.text(0.1, 0.2, '• CHAIN_APPROX_SIMPLE: Sadece köşeler', fontsize=8)
    plt.text(0.1, 0.1, '• CHAIN_APPROX_TC89_L1: Douglas-Peucker', fontsize=8)
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return img, gray

def contour_properties(img, gray):
    """Kontur özelliklerini analiz et"""
    print("\n--- Kontur Özellikleri ---")
    
    # Konturları bul
    contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # En büyük birkaç konturu seç
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:6]
    
    plt.figure(figsize=(15, 12))
    
    # Orijinal görüntü
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    properties_text = []
    
    for i, contour in enumerate(contours):
        if i >= 6:  # Maksimum 6 kontur göster
            break
            
        # Kontur özelliklerini hesapla
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        # Moments
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            cx, cy = 0, 0
        
        # Bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        
        # Minimum enclosing circle
        (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
        center = (int(center_x), int(center_y))
        radius = int(radius)
        
        # Fitted ellipse (en az 5 nokta gerekli)
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
        else:
            ellipse = None
        
        # Aspect ratio
        aspect_ratio = float(w) / h if h != 0 else 0
        
        # Extent (kontur alanı / bounding rect alanı)
        rect_area = w * h
        extent = float(area) / rect_area if rect_area != 0 else 0
        
        # Solidity (kontur alanı / convex hull alanı)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = float(area) / hull_area if hull_area != 0 else 0
        
        # Equivalent diameter
        equi_diameter = np.sqrt(4 * area / np.pi) if area > 0 else 0
        
        # Her kontur için ayrı görselleştirme
        if i < 6:
            img_single = np.zeros_like(img)
            cv2.drawContours(img_single, [contour], -1, (255, 255, 255), -1)
            
            # Bounding rectangle
            cv2.rectangle(img_single, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Minimum enclosing circle
            cv2.circle(img_single, center, radius, (0, 0, 255), 2)
            
            # Centroid
            cv2.circle(img_single, (cx, cy), 3, (255, 0, 255), -1)
            
            # Fitted ellipse
            if ellipse is not None:
                cv2.ellipse(img_single, ellipse, (255, 255, 0), 2)
            
            # Convex hull
            cv2.drawContours(img_single, [hull], -1, (0, 255, 255), 2)
            
            plt.subplot(3, 3, i + 2)
            plt.imshow(cv2.cvtColor(img_single, cv2.COLOR_BGR2RGB))
            plt.title(f'Kontur {i+1}\\nAlan: {area:.0f}')
            plt.axis('off')
        
        # Özellikleri kaydet
        properties_text.append(f"Kontur {i+1}:")
        properties_text.append(f"  Alan: {area:.1f}")
        properties_text.append(f"  Çevre: {perimeter:.1f}")
        properties_text.append(f"  Merkez: ({cx}, {cy})")
        properties_text.append(f"  Bounding Rect: {w}x{h}")
        properties_text.append(f"  Aspect Ratio: {aspect_ratio:.2f}")
        properties_text.append(f"  Extent: {extent:.2f}")
        properties_text.append(f"  Solidity: {solidity:.2f}")
        properties_text.append(f"  Eqv. Diameter: {equi_diameter:.1f}")
        properties_text.append("")
        
        print(f"Kontur {i+1}: Alan={area:.1f}, Çevre={perimeter:.1f}, Solidity={solidity:.2f}")
    
    # Özellikleri göster
    if len(contours) < 6:
        plt.subplot(3, 3, len(contours) + 2)
        plt.text(0.05, 0.95, '\\n'.join(properties_text[:20]), fontsize=8, 
                verticalalignment='top', fontfamily='monospace')
        plt.title('Kontur Özellikleri')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def shape_classification():
    """Şekil sınıflandırma"""
    print("\n--- Şekil Sınıflandırma ---")
    
    # Farklı geometrik şekiller oluştur
    img = np.zeros((500, 700, 3), dtype=np.uint8)
    
    # Daire
    cv2.circle(img, (100, 100), 40, (255, 255, 255), -1)
    
    # Kare
    cv2.rectangle(img, (200, 60), (280, 140), (255, 255, 255), -1)
    
    # Dikdörtgen
    cv2.rectangle(img, (350, 50), (450, 130), (255, 255, 255), -1)
    
    # Üçgen
    triangle = np.array([[550, 60], [500, 140], [600, 140]], np.int32)
    cv2.fillPoly(img, [triangle], (255, 255, 255))
    
    # Pentagon
    pentagon_center = (100, 250)
    pentagon_radius = 40
    pentagon_points = []
    for i in range(5):
        angle = 2 * np.pi * i / 5 - np.pi/2  # -90° başlangıç
        x = int(pentagon_center[0] + pentagon_radius * np.cos(angle))
        y = int(pentagon_center[1] + pentagon_radius * np.sin(angle))
        pentagon_points.append([x, y])
    pentagon_points = np.array(pentagon_points, np.int32)
    cv2.fillPoly(img, [pentagon_points], (255, 255, 255))
    
    # Hexagon
    hexagon_center = (250, 250)
    hexagon_radius = 40
    hexagon_points = []
    for i in range(6):
        angle = 2 * np.pi * i / 6
        x = int(hexagon_center[0] + hexagon_radius * np.cos(angle))
        y = int(hexagon_center[1] + hexagon_radius * np.sin(angle))
        hexagon_points.append([x, y])
    hexagon_points = np.array(hexagon_points, np.int32)
    cv2.fillPoly(img, [hexagon_points], (255, 255, 255))
    
    # Elips
    cv2.ellipse(img, (400, 250), (50, 30), 0, 0, 360, (255, 255, 255), -1)
    
    # Yıldız
    star_center = (550, 250)
    star_outer = 40
    star_inner = 20
    star_points = []
    for i in range(10):
        angle = 2 * np.pi * i / 10 - np.pi/2
        if i % 2 == 0:
            radius = star_outer
        else:
            radius = star_inner
        x = int(star_center[0] + radius * np.cos(angle))
        y = int(star_center[1] + radius * np.sin(angle))
        star_points.append([x, y])
    star_points = np.array(star_points, np.int32)
    cv2.fillPoly(img, [star_points], (255, 255, 255))
    
    # L şekli
    L_points = np.array([
        [80, 350], [180, 350], [180, 380],
        [110, 380], [110, 450], [80, 450]
    ], np.int32)
    cv2.fillPoly(img, [L_points], (255, 255, 255))
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Konturları bul
    contours, _ = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Geometrik Şekiller')
    plt.axis('off')
    
    # Şekil sınıflandırma fonksiyonu
    def classify_shape(contour):
        # Kontur yaklaştırma
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        
        # Köşe sayısı
        vertices = len(approx)
        
        # Kontur özellikleri
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        if area < 100:  # Çok küçük şekiller
            return "Noise"
        
        # Daire testi
        if vertices > 8:
            # Circularity = 4π * area / perimeter²
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            if circularity > 0.7:
                return "Circle"
        
        # Köşe sayısına göre sınıflandırma
        if vertices == 3:
            return "Triangle"
        elif vertices == 4:
            # Kare vs dikdörtgen
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = float(w) / h
            if 0.9 <= aspect_ratio <= 1.1:
                return "Square"
            else:
                return "Rectangle"
        elif vertices == 5:
            return "Pentagon"
        elif vertices == 6:
            return "Hexagon"
        else:
            # Konvekslik kontrolü
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / hull_area if hull_area != 0 else 0
            
            if solidity < 0.8:
                return "Star/Complex"
            elif vertices > 6:
                # Elips testi
                if len(contour) >= 5:
                    ellipse = cv2.fitEllipse(contour)
                    ellipse_area = np.pi * ellipse[1][0] * ellipse[1][1] / 4
                    area_ratio = area / ellipse_area if ellipse_area != 0 else 0
                    if 0.7 <= area_ratio <= 1.3:
                        return "Ellipse"
                
                return "Polygon"
            else:
                return "Unknown"
    
    # Her konturu sınıflandır ve görselleştir
    img_classified = img.copy()
    classifications = []
    
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), 
              (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 128, 0),
              (128, 255, 0), (255, 165, 0)]
    
    for i, contour in enumerate(contours):
        if cv2.contourArea(contour) < 100:
            continue
            
        shape_type = classify_shape(contour)
        classifications.append(shape_type)
        
        # Kontur çiz
        color = colors[i % len(colors)]
        cv2.drawContours(img_classified, [contour], -1, color, 3)
        
        # Şekil ismini yaz
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.putText(img_classified, shape_type, (cx-30, cy-20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    plt.subplot(2, 3, 2)
    plt.imshow(cv2.cvtColor(img_classified, cv2.COLOR_BGR2RGB))
    plt.title('Sınıflandırılmış Şekiller')
    plt.axis('off')
    
    # Approximation örnekleri
    img_approx = img.copy()
    
    for i, contour in enumerate(contours[:4]):  # İlk 4 kontur
        if cv2.contourArea(contour) < 100:
            continue
            
        color = colors[i % len(colors)]
        
        # Farklı epsilon değerleri
        epsilons = [0.01, 0.02, 0.05]
        
        for j, eps in enumerate(epsilons):
            epsilon = eps * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Offset ile çiz
            offset_contour = approx.copy()
            offset_contour[:, :, 0] += j * 200
            
            cv2.drawContours(img_approx, [offset_contour], -1, color, 2)
            
            # Köşe noktalarını işaretle
            for point in offset_contour:
                cv2.circle(img_approx, tuple(point[0]), 3, (255, 255, 255), -1)
    
    plt.subplot(2, 3, 3)
    plt.imshow(cv2.cvtColor(img_approx, cv2.COLOR_BGR2RGB))
    plt.title('Kontur Yaklaştırma\\n(eps: 0.01, 0.02, 0.05)')
    plt.axis('off')
    
    # Sınıflandırma istatistikleri
    from collections import Counter
    shape_counts = Counter(classifications)
    
    plt.subplot(2, 3, 4)
    if shape_counts:
        shapes = list(shape_counts.keys())
        counts = list(shape_counts.values())
        
        bars = plt.bar(shapes, counts, color='skyblue', alpha=0.7)
        plt.title('Tespit Edilen Şekiller')
        plt.ylabel('Adet')
        plt.xticks(rotation=45)
        
        # Bar üzerinde sayıları göster
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                    str(count), ha='center', va='bottom')
    
    # Detaylı kontur analizi
    plt.subplot(2, 3, 5)
    analysis_text = []
    
    for i, contour in enumerate(contours[:5]):
        if cv2.contourArea(contour) < 100:
            continue
            
        # Approximation analizi
        perimeter = cv2.arcLength(contour, True)
        
        for eps in [0.01, 0.02, 0.05]:
            epsilon = eps * perimeter
            approx = cv2.approxPolyDP(contour, epsilon, True)
            analysis_text.append(f"Kontur {i+1}, eps={eps}: {len(approx)} köşe")
        
        analysis_text.append("")
    
    plt.text(0.05, 0.95, '\\n'.join(analysis_text[:15]), fontsize=8,
            verticalalignment='top', fontfamily='monospace')
    plt.title('Approximation Analizi')
    plt.axis('off')
    
    # Sınıflandırma kriterleri
    plt.subplot(2, 3, 6)
    criteria_text = [
        "Sınıflandırma Kriterleri:",
        "",
        "• Köşe sayısı (approxPolyDP)",
        "• Circularity (4π*area/perimeter²)",
        "• Aspect ratio (w/h)",
        "• Solidity (area/hull_area)",
        "",
        "Şekil Tanıma:",
        "• 3 köşe: Üçgen",
        "• 4 köşe + AR~1: Kare",
        "• 4 köşe + AR≠1: Dikdörtgen", 
        "• 5 köşe: Pentagon",
        "• 6 köşe: Hexagon",
        "• >8 köşe + yüksek circularity: Daire",
        "• Düşük solidity: Yıldız/Karmaşık"
    ]
    
    plt.text(0.05, 0.95, '\\n'.join(criteria_text), fontsize=8,
            verticalalignment='top')
    plt.title('Sınıflandırma Algoritması')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("Şekil Sınıflandırma Sonuçları:")
    for shape, count in shape_counts.items():
        print(f"  {shape}: {count} adet")

def contour_matching():
    """Kontur eşleştirme ve şablon karşılaştırma"""
    print("\n--- Kontur Eşleştirme ---")
    
    # Template şekil oluştur
    template_img = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.rectangle(template_img, (50, 50), (150, 150), (255, 255, 255), -1)
    template_gray = cv2.cvtColor(template_img, cv2.COLOR_BGR2GRAY)
    template_contours, _ = cv2.findContours(template_gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    template_contour = template_contours[0]
    
    # Test görüntüsü oluştur
    test_img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Farklı şekiller - bazıları kareye benzer
    cv2.rectangle(test_img, (50, 50), (130, 130), (255, 255, 255), -1)      # Kare 1
    cv2.rectangle(test_img, (200, 50), (300, 120), (255, 255, 255), -1)     # Dikdörtgen
    cv2.rectangle(test_img, (350, 50), (450, 150), (255, 255, 255), -1)     # Kare 2
    cv2.circle(test_img, (500, 100), 50, (255, 255, 255), -1)              # Daire
    
    # Farklı boyutlarda kareler
    cv2.rectangle(test_img, (80, 200), (140, 260), (255, 255, 255), -1)     # Küçük kare
    cv2.rectangle(test_img, (200, 180), (320, 300), (255, 255, 255), -1)    # Büyük kare
    cv2.rectangle(test_img, (380, 200), (480, 280), (255, 255, 255), -1)    # Kare 3
    
    test_gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
    test_contours, _ = cv2.findContours(test_gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    plt.figure(figsize=(15, 10))
    
    # Template görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(template_img, cv2.COLOR_BGR2RGB))
    plt.title('Template (Kare)')
    plt.axis('off')
    
    # Test görüntüsü
    plt.subplot(2, 3, 2)
    plt.imshow(cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB))
    plt.title('Test Görüntüsü')
    plt.axis('off')
    
    # Kontur eşleştirme
    matching_methods = [
        (cv2.CONTOURS_MATCH_I1, 'CONTOURS_MATCH_I1'),
        (cv2.CONTOURS_MATCH_I2, 'CONTOURS_MATCH_I2'),
        (cv2.CONTOURS_MATCH_I3, 'CONTOURS_MATCH_I3')
    ]
    
    match_results = []
    
    for method_id, method_name in matching_methods:
        results_for_method = []
        
        for i, test_contour in enumerate(test_contours):
            try:
                # Hu Moments ile eşleştirme
                match_value = cv2.matchShapes(template_contour, test_contour, method_id, 0.0)
                results_for_method.append((i, match_value))
            except:
                results_for_method.append((i, float('inf')))
        
        match_results.append((method_name, results_for_method))
    
    # En iyi eşleşmeleri görselleştir
    for method_idx, (method_name, results) in enumerate(match_results):
        # Sonuçları sırala (küçük değer = iyi eşleşme)
        sorted_results = sorted(results, key=lambda x: x[1])
        
        img_matches = test_img.copy()
        
        # En iyi 3 eşleşmeyi işaretle
        colors = [(0, 255, 0), (0, 255, 255), (0, 128, 255)]
        
        for rank, (contour_idx, match_value) in enumerate(sorted_results[:3]):
            if match_value < float('inf'):
                color = colors[rank]
                cv2.drawContours(img_matches, [test_contours[contour_idx]], -1, color, 3)
                
                # Eşleşme değerini yaz
                M = cv2.moments(test_contours[contour_idx])
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    cv2.putText(img_matches, f'{match_value:.3f}', (cx-20, cy),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        plt.subplot(2, 3, method_idx + 3)
        plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
        plt.title(f'{method_name}\\n(Yeşil:En iyi, Cyan:2., Mavi:3.)')
        plt.axis('off')
        
        print(f"{method_name} sonuçları:")
        for rank, (contour_idx, match_value) in enumerate(sorted_results[:3]):
            print(f"  {rank+1}. Kontur {contour_idx}: {match_value:.4f}")
    
    # Hu Moments analizi
    plt.subplot(2, 3, 6)
    
    # Template'in Hu momentlerini hesapla
    template_moments = cv2.moments(template_contour)
    template_hu = cv2.HuMoments(template_moments).flatten()
    
    hu_analysis = ["Hu Moments Analizi:", ""]
    hu_analysis.append("Template Hu Moments:")
    for i, hu_val in enumerate(template_hu):
        hu_analysis.append(f"  H{i+1}: {hu_val:.2e}")
    
    hu_analysis.append("")
    hu_analysis.append("En iyi eşleşmeler:")
    
    # En iyi eşleşmelerin Hu momentlerini karşılaştır
    best_matches = sorted(match_results[0][1], key=lambda x: x[1])[:2]
    
    for rank, (contour_idx, match_value) in enumerate(best_matches):
        if match_value < float('inf'):
            test_moments = cv2.moments(test_contours[contour_idx])
            test_hu = cv2.HuMoments(test_moments).flatten()
            
            hu_analysis.append(f"Kontur {contour_idx} (match={match_value:.3f}):")
            for i, (template_val, test_val) in enumerate(zip(template_hu, test_hu)):
                diff = abs(template_val - test_val)
                hu_analysis.append(f"  H{i+1}: {test_val:.2e} (Δ{diff:.2e})")
    
    plt.text(0.05, 0.95, '\\n'.join(hu_analysis[:20]), fontsize=6,
            verticalalignment='top', fontfamily='monospace')
    plt.title('Hu Moments Karşılaştırma')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """Ana fonksiyon"""
    print("=== OpenCV Contour Detection ===\n")
    
    # Temel kontur tespiti
    img, gray = basic_contour_detection()
    
    # Kontur özelliklerini analiz et
    contour_properties(img, gray)
    
    # Şekil sınıflandırma
    shape_classification()
    
    # Kontur eşleştirme
    contour_matching()
    
    print("\n=== Contour Detection Tamamlandı ===")

if __name__ == "__main__":
    main()