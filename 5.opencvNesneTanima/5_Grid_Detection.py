"""
5. Grid Detection - Grid ve Çizgi Tespiti
OpenCV ile Hough Transform kullanarak çizgi ve daire tespiti
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import math

def hough_line_detection():
    """Hough Transform ile çizgi tespiti"""
    print("=== Hough Line Detection ===\n")
    
    # Test görüntüsü oluştur
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Çeşitli açılarda çizgiler çiz
    angles = [0, 30, 45, 60, 90, 120, 135]
    center = (300, 200)
    length = 100
    
    for angle in angles:
        angle_rad = np.radians(angle)
        x1 = int(center[0] - length * np.cos(angle_rad))
        y1 = int(center[1] - length * np.sin(angle_rad))
        x2 = int(center[0] + length * np.cos(angle_rad))
        y2 = int(center[1] + length * np.sin(angle_rad))
        cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 2)
    
    # Paralel çizgiler
    for i in range(5):
        y_pos = 50 + i * 30
        cv2.line(img, (50, y_pos), (200, y_pos), (255, 255, 255), 2)
    
    # Kesişen çizgiler
    cv2.line(img, (450, 50), (550, 150), (255, 255, 255), 2)
    cv2.line(img, (450, 150), (550, 50), (255, 255, 255), 2)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Kenar tespiti
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    plt.figure(figsize=(15, 12))
    
    # Orijinal görüntü
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    # Kenarlar
    plt.subplot(3, 3, 2)
    plt.imshow(edges, cmap='gray')
    plt.title('Canny Kenarları')
    plt.axis('off')
    
    # Standard Hough Line Transform
    lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
    
    img_hough = img.copy()
    if lines is not None:
        for i, line in enumerate(lines[:10]):  # İlk 10 çizgi
            rho, theta = line[0]
            a = np.cos(theta)
            b = np.sin(theta)
            x0 = a * rho
            y0 = b * rho
            x1 = int(x0 + 1000 * (-b))
            y1 = int(y0 + 1000 * (a))
            x2 = int(x0 - 1000 * (-b))
            y2 = int(y0 - 1000 * (a))
            cv2.line(img_hough, (x1, y1), (x2, y2), (0, 0, 255), 2)
    
    plt.subplot(3, 3, 3)
    plt.imshow(cv2.cvtColor(img_hough, cv2.COLOR_BGR2RGB))
    plt.title(f'Standard Hough Lines\\n({len(lines) if lines is not None else 0} çizgi)')
    plt.axis('off')
    
    # Probabilistic Hough Line Transform
    lines_p = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=30, maxLineGap=10)
    
    img_hough_p = img.copy()
    if lines_p is not None:
        for line in lines_p:
            x1, y1, x2, y2 = line[0]
            cv2.line(img_hough_p, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    plt.subplot(3, 3, 4)
    plt.imshow(cv2.cvtColor(img_hough_p, cv2.COLOR_BGR2RGB))
    plt.title(f'Probabilistic Hough Lines\\n({len(lines_p) if lines_p is not None else 0} çizgi)')
    plt.axis('off')
    
    # Farklı threshold değerleri
    thresholds = [50, 100, 150]
    
    for i, threshold in enumerate(thresholds):
        lines_thresh = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=threshold, 
                                      minLineLength=30, maxLineGap=10)
        
        img_thresh = img.copy()
        if lines_thresh is not None:
            for line in lines_thresh:
                x1, y1, x2, y2 = line[0]
                cv2.line(img_thresh, (x1, y1), (x2, y2), (255, 0, 255), 2)
        
        plt.subplot(3, 3, 5 + i)
        plt.imshow(cv2.cvtColor(img_thresh, cv2.COLOR_BGR2RGB))
        plt.title(f'Threshold: {threshold}\\n({len(lines_thresh) if lines_thresh is not None else 0} çizgi)')
        plt.axis('off')
    
    # Hough space görselleştirmesi
    plt.subplot(3, 3, 8)
    
    # Hough accumulator'ı hesapla
    accumulator = np.zeros((360, int(np.sqrt(edges.shape[0]**2 + edges.shape[1]**2))))
    
    # Basit Hough transform simülasyonu
    edge_points = np.where(edges > 0)
    
    for y, x in zip(edge_points[0], edge_points[1]):
        for theta_deg in range(0, 360, 2):
            theta_rad = np.radians(theta_deg)
            rho = int(x * np.cos(theta_rad) + y * np.sin(theta_rad))
            if 0 <= rho < accumulator.shape[1]:
                accumulator[theta_deg//2, rho] += 1
    
    plt.imshow(accumulator, cmap='hot', aspect='auto')
    plt.title('Hough Space (ρ-θ)')
    plt.xlabel('ρ (distance)')
    plt.ylabel('θ (angle)')
    
    # İstatistikler
    plt.subplot(3, 3, 9)
    plt.text(0.1, 0.9, 'Çizgi Tespit İstatistikleri:', fontsize=10, weight='bold')
    plt.text(0.1, 0.8, f'Standard Hough: {len(lines) if lines is not None else 0} çizgi', fontsize=9)
    plt.text(0.1, 0.7, f'Probabilistic Hough: {len(lines_p) if lines_p is not None else 0} çizgi', fontsize=9)
    plt.text(0.1, 0.6, 'Parametreler:', fontsize=9, weight='bold')
    plt.text(0.1, 0.5, '• rho: 1 piksel çözünürlük', fontsize=8)
    plt.text(0.1, 0.4, '• theta: π/180 radyan çözünürlük', fontsize=8)
    plt.text(0.1, 0.3, '• threshold: Minimum oy sayısı', fontsize=8)
    plt.text(0.1, 0.2, '• minLineLength: Min çizgi uzunluğu', fontsize=8)
    plt.text(0.1, 0.1, '• maxLineGap: Max boşluk', fontsize=8)
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"Standard Hough: {len(lines) if lines is not None else 0} çizgi tespit edildi")
    print(f"Probabilistic Hough: {len(lines_p) if lines_p is not None else 0} çizgi tespit edildi")
    
    return img, edges

def hough_circle_detection():
    """Hough Transform ile daire tespiti"""
    print("\n--- Hough Circle Detection ---")
    
    # Test görüntüsü - farklı boyutlarda daireler
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Farklı yarıçaplarda daireler
    circles_info = [
        ((100, 100), 30, 2),   # (center, radius, thickness)
        ((250, 100), 40, 3),
        ((400, 100), 50, 2),
        ((500, 100), 25, -1),  # Dolu daire
        
        ((100, 250), 35, 2),
        ((250, 250), 45, 2),
        ((400, 250), 20, 3),
        ((500, 250), 60, 2)
    ]
    
    for (center, radius, thickness) in circles_info:
        cv2.circle(img, center, radius, (255, 255, 255), thickness)
    
    # Elipsler (daire değil ama test için)
    cv2.ellipse(img, (150, 350), (40, 25), 0, 0, 360, (255, 255, 255), 2)
    cv2.ellipse(img, (350, 350), (30, 50), 45, 0, 360, (255, 255, 255), 2)
    
    # Gürültü ekle
    for _ in range(100):
        x, y = np.random.randint(0, 600), np.random.randint(0, 400)
        cv2.circle(img, (x, y), 1, (255, 255, 255), -1)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Gaussian blur ile gürültü azaltma
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü\\n(Farklı Boyutlarda Daireler)')
    plt.axis('off')
    
    # Blur uygulanmış
    plt.subplot(2, 3, 2)
    plt.imshow(blurred, cmap='gray')
    plt.title('Gaussian Blur Uygulanmış')
    plt.axis('off')
    
    # HoughCircles - farklı parametreler
    params = [
        {'dp': 1, 'minDist': 50, 'param1': 50, 'param2': 30, 'minRadius': 10, 'maxRadius': 100},
        {'dp': 1, 'minDist': 30, 'param1': 100, 'param2': 50, 'minRadius': 15, 'maxRadius': 80},
        {'dp': 2, 'minDist': 40, 'param1': 100, 'param2': 40, 'minRadius': 20, 'maxRadius': 70}
    ]
    
    for i, param in enumerate(params):
        # Daire tespiti
        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, 
                                  dp=param['dp'],
                                  minDist=param['minDist'],
                                  param1=param['param1'],
                                  param2=param['param2'],
                                  minRadius=param['minRadius'],
                                  maxRadius=param['maxRadius'])
        
        img_circles = img.copy()
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            
            for j, (x, y, r) in enumerate(circles):
                # Daire çiz
                cv2.circle(img_circles, (x, y), r, (0, 255, 0), 2)
                # Merkez nokta
                cv2.circle(img_circles, (x, y), 2, (0, 0, 255), 3)
                # Numara
                cv2.putText(img_circles, str(j+1), (x-10, y-r-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        plt.subplot(2, 3, i + 3)
        plt.imshow(cv2.cvtColor(img_circles, cv2.COLOR_BGR2RGB))
        title = f'Param Set {i+1}\\n({len(circles[0]) if circles is not None else 0} daire)'
        plt.title(title)
        plt.axis('off')
        
        print(f"Parametre seti {i+1}: {len(circles[0]) if circles is not None else 0} daire tespit edildi")
        if circles is not None:
            for j, (x, y, r) in enumerate(circles[:5]):  # İlk 5'i göster
                print(f"  Daire {j+1}: Merkez=({x}, {y}), Yarıçap={r}")
    
    plt.tight_layout()
    plt.show()

def grid_detection():
    """Grid pattern tespiti"""
    print("\n--- Grid Pattern Detection ---")
    
    # Şahmat tahtası benzeri grid oluştur
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Düzenli grid
    square_size = 40
    for i in range(0, 400, square_size):
        for j in range(0, 300, square_size):
            if (i//square_size + j//square_size) % 2 == 0:
                cv2.rectangle(img, (j, i), (j+square_size, i+square_size), (255, 255, 255), -1)
    
    # İkinci grid (farklı boyut)
    square_size_2 = 30
    for i in range(0, 400, square_size_2):
        for j in range(320, 600, square_size_2):
            if (i//square_size_2 + (j-320)//square_size_2) % 2 == 0:
                cv2.rectangle(img, (j, i), (j+square_size_2, i+square_size_2), (200, 200, 200), -1)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal grid
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Grid Pattern')
    plt.axis('off')
    
    # Kenar tespiti
    edges = cv2.Canny(gray, 50, 150)
    
    plt.subplot(2, 3, 2)
    plt.imshow(edges, cmap='gray')
    plt.title('Kenarlar')
    plt.axis('off')
    
    # Yatay çizgileri tespit et
    horizontal_lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, 
                                      minLineLength=100, maxLineGap=10)
    
    img_horizontal = img.copy()
    if horizontal_lines is not None:
        for line in horizontal_lines:
            x1, y1, x2, y2 = line[0]
            # Yatay çizgi kontrolü (slope yaklaşık 0)
            if abs(y2 - y1) < 10:  # Yatay tolerans
                cv2.line(img_horizontal, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    plt.subplot(2, 3, 3)
    plt.imshow(cv2.cvtColor(img_horizontal, cv2.COLOR_BGR2RGB))
    plt.title('Yatay Çizgiler')
    plt.axis('off')
    
    # Dikey çizgileri tespit et
    vertical_lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, 
                                    minLineLength=100, maxLineGap=10)
    
    img_vertical = img.copy()
    if vertical_lines is not None:
        for line in vertical_lines:
            x1, y1, x2, y2 = line[0]
            # Dikey çizgi kontrolü (slope yaklaşık sonsuz)
            if abs(x2 - x1) < 10:  # Dikey tolerans
                cv2.line(img_vertical, (x1, y1), (x2, y2), (0, 0, 255), 2)
    
    plt.subplot(2, 3, 4)
    plt.imshow(cv2.cvtColor(img_vertical, cv2.COLOR_BGR2RGB))
    plt.title('Dikey Çizgiler')
    plt.axis('off')
    
    # Grid intersection points
    img_intersections = img.copy()
    
    # Basit intersection bulma (grid için)
    horizontal_y = []
    vertical_x = []
    
    if horizontal_lines is not None:
        for line in horizontal_lines:
            x1, y1, x2, y2 = line[0]
            if abs(y2 - y1) < 10:
                avg_y = (y1 + y2) // 2
                if avg_y not in [y for y in horizontal_y if abs(y - avg_y) < 20]:
                    horizontal_y.append(avg_y)
    
    if vertical_lines is not None:
        for line in vertical_lines:
            x1, y1, x2, y2 = line[0]
            if abs(x2 - x1) < 10:
                avg_x = (x1 + x2) // 2
                if avg_x not in [x for x in vertical_x if abs(x - avg_x) < 20]:
                    vertical_x.append(avg_x)
    
    # Intersection points çiz
    for x in vertical_x:
        for y in horizontal_y:
            cv2.circle(img_intersections, (x, y), 5, (255, 0, 255), -1)
    
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(img_intersections, cv2.COLOR_BGR2RGB))
    plt.title(f'Grid Kesişim Noktaları\\n({len(vertical_x) * len(horizontal_y)} nokta)')
    plt.axis('off')
    
    # Grid analizi
    plt.subplot(2, 3, 6)
    plt.text(0.1, 0.9, 'Grid Analiz Sonuçları:', fontsize=10, weight='bold')
    plt.text(0.1, 0.8, f'Yatay çizgi sayısı: {len(horizontal_y)}', fontsize=9)
    plt.text(0.1, 0.7, f'Dikey çizgi sayısı: {len(vertical_x)}', fontsize=9)
    plt.text(0.1, 0.6, f'Toplam kesişim: {len(vertical_x) * len(horizontal_y)}', fontsize=9)
    
    if len(horizontal_y) > 1:
        h_spacing = np.mean(np.diff(sorted(horizontal_y)))
        plt.text(0.1, 0.5, f'Yatay spacing: {h_spacing:.1f} piksel', fontsize=9)
    
    if len(vertical_x) > 1:
        v_spacing = np.mean(np.diff(sorted(vertical_x)))
        plt.text(0.1, 0.4, f'Dikey spacing: {v_spacing:.1f} piksel', fontsize=9)
    
    plt.text(0.1, 0.3, 'Grid Özellikleri:', fontsize=9, weight='bold')
    plt.text(0.1, 0.2, '• Düzenli pattern', fontsize=8)
    plt.text(0.1, 0.1, '• Perpendicular lines', fontsize=8)
    plt.text(0.1, 0.05, '• Regular spacing', fontsize=8)
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"Grid analizi: {len(horizontal_y)} yatay, {len(vertical_x)} dikey çizgi")
    print(f"Toplam kesişim noktası: {len(vertical_x) * len(horizontal_y)}")

def advanced_line_detection():
    """Gelişmiş çizgi tespit teknikleri"""
    print("\n--- Gelişmiş Çizgi Tespit Teknikleri ---")
    
    # Karmaşık çizgi görüntüsü
    img = np.zeros((500, 700, 3), dtype=np.uint8)
    
    # Farklı tipte çizgiler
    # Kesikli çizgiler
    for i in range(0, 200, 20):
        cv2.line(img, (50 + i, 50), (60 + i, 50), (255, 255, 255), 2)
    
    # Kalın çizgiler
    cv2.line(img, (50, 100), (300, 100), (255, 255, 255), 8)
    
    # İnce çizgiler
    cv2.line(img, (50, 150), (300, 150), (255, 255, 255), 1)
    
    # Diagonal çizgiler
    for i in range(5):
        cv2.line(img, (400 + i*20, 50), (450 + i*20, 200), (255, 255, 255), 2)
    
    # Curved lines (çokgen yaklaşımı ile)
    points = []
    for x in range(50, 300, 5):
        y = int(250 + 50 * np.sin(x * 0.02))
        points.append([x, y])
    points = np.array(points, np.int32)
    cv2.polylines(img, [points], False, (255, 255, 255), 2)
    
    # Gürültü ekle
    noise = np.random.randint(0, 50, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    plt.figure(figsize=(15, 12))
    
    # Orijinal görüntü
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Karmaşık Çizgi Görüntüsü')
    plt.axis('off')
    
    # Kenar tespiti - farklı parametreler
    edges_low = cv2.Canny(gray, 30, 80)
    edges_high = cv2.Canny(gray, 100, 200)
    
    plt.subplot(3, 3, 2)
    plt.imshow(edges_low, cmap='gray')
    plt.title('Düşük Threshold Canny')
    plt.axis('off')
    
    plt.subplot(3, 3, 3)
    plt.imshow(edges_high, cmap='gray')
    plt.title('Yüksek Threshold Canny')
    plt.axis('off')
    
    # Morphological operations ile çizgi birleştirme
    kernel_horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    kernel_vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
    
    # Yatay çizgileri birleştir
    horizontal_lines = cv2.morphologyEx(edges_low, cv2.MORPH_CLOSE, kernel_horizontal)
    horizontal_lines = cv2.morphologyEx(horizontal_lines, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    
    plt.subplot(3, 3, 4)
    plt.imshow(horizontal_lines, cmap='gray')
    plt.title('Yatay Çizgi Birleştirme')
    plt.axis('off')
    
    # Dikey çizgileri birleştir
    vertical_lines = cv2.morphologyEx(edges_low, cv2.MORPH_CLOSE, kernel_vertical)
    vertical_lines = cv2.morphologyEx(vertical_lines, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    
    plt.subplot(3, 3, 5)
    plt.imshow(vertical_lines, cmap='gray')
    plt.title('Dikey Çizgi Birleştirme')
    plt.axis('off')
    
    # Hough Lines - optimized parameters
    lines = cv2.HoughLinesP(edges_low, 1, np.pi/180, threshold=50, 
                           minLineLength=50, maxLineGap=20)
    
    img_hough = img.copy()
    line_angles = []
    
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(img_hough, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Çizgi açısını hesapla
            angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
            line_angles.append(angle)
    
    plt.subplot(3, 3, 6)
    plt.imshow(cv2.cvtColor(img_hough, cv2.COLOR_BGR2RGB))
    plt.title(f'Hough Lines ({len(lines) if lines is not None else 0} çizgi)')
    plt.axis('off')
    
    # Line clustering by angle
    if line_angles:
        line_angles = np.array(line_angles)
        
        plt.subplot(3, 3, 7)
        plt.hist(line_angles, bins=36, range=(-180, 180), alpha=0.7, color='blue')
        plt.title('Çizgi Açı Dağılımı')
        plt.xlabel('Açı (derece)')
        plt.ylabel('Çizgi Sayısı')
        plt.grid(True, alpha=0.3)
    
    # Line filtering by length and angle
    if lines is not None:
        long_lines = []
        horizontal_lines_list = []
        vertical_lines_list = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
            
            if length > 80:  # Uzun çizgiler
                long_lines.append(line)
            
            if abs(angle) < 10 or abs(angle) > 170:  # Yatay çizgiler
                horizontal_lines_list.append(line)
            elif abs(angle - 90) < 10 or abs(angle + 90) < 10:  # Dikey çizgiler
                vertical_lines_list.append(line)
        
        img_filtered = img.copy()
        
        # Uzun çizgileri kırmızı
        for line in long_lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(img_filtered, (x1, y1), (x2, y2), (0, 0, 255), 3)
        
        # Yatay çizgileri yeşil
        for line in horizontal_lines_list:
            x1, y1, x2, y2 = line[0]
            cv2.line(img_filtered, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Dikey çizgileri mavi
        for line in vertical_lines_list:
            x1, y1, x2, y2 = line[0]
            cv2.line(img_filtered, (x1, y1), (x2, y2), (255, 0, 0), 2)
        
        plt.subplot(3, 3, 8)
        plt.imshow(cv2.cvtColor(img_filtered, cv2.COLOR_BGR2RGB))
        plt.title('Filtrelenmiş Çizgiler\\n(Kırmızı:Uzun, Yeşil:Yatay, Mavi:Dikey)')
        plt.axis('off')
        
        print(f"Toplam çizgi: {len(lines)}")
        print(f"Uzun çizgi (>80px): {len(long_lines)}")
        print(f"Yatay çizgi: {len(horizontal_lines_list)}")
        print(f"Dikey çizgi: {len(vertical_lines_list)}")
    
    # İstatistikler
    plt.subplot(3, 3, 9)
    plt.text(0.1, 0.9, 'Gelişmiş Analiz:', fontsize=10, weight='bold')
    if lines is not None:
        plt.text(0.1, 0.8, f'Toplam çizgi: {len(lines)}', fontsize=9)
        plt.text(0.1, 0.7, f'Ortalama açı: {np.mean(line_angles):.1f}°', fontsize=9)
        plt.text(0.1, 0.6, f'Açı std: {np.std(line_angles):.1f}°', fontsize=9)
    plt.text(0.1, 0.5, 'Teknikler:', fontsize=9, weight='bold')
    plt.text(0.1, 0.4, '• Morphological closing', fontsize=8)
    plt.text(0.1, 0.3, '• Açı bazlı filtreleme', fontsize=8)
    plt.text(0.1, 0.2, '• Uzunluk bazlı sınıflandırma', fontsize=8)
    plt.text(0.1, 0.1, '• Histogram analizi', fontsize=8)
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """Ana fonksiyon"""
    print("=== OpenCV Grid Detection ===\n")
    
    # Hough Line Detection
    img, edges = hough_line_detection()
    
    # Hough Circle Detection
    hough_circle_detection()
    
    # Grid Pattern Detection
    grid_detection()
    
    # Advanced Line Detection
    advanced_line_detection()
    
    print("\n=== Grid Detection Tamamlandı ===")

if __name__ == "__main__":
    main()