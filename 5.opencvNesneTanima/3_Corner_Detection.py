"""
3. Corner Detection - Köşe Tespiti
OpenCV ile farklı köşe tespit algoritmaları ve uygulamaları
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def harris_corner_detection():
    """Harris köşe tespit algoritması"""
    print("=== Harris Corner Detection ===\n")
    
    # Test görüntüsü oluştur
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Farklı şekiller - köşeler oluştur
    # Dikdörtgen
    cv2.rectangle(img, (50, 50), (200, 150), (255, 255, 255), 3)
    
    # Üçgen
    triangle = np.array([[300, 50], [250, 150], [350, 150]], np.int32)
    cv2.polylines(img, [triangle], True, (255, 255, 255), 3)
    
    # Yıldız şekli
    star_points = []
    center = (500, 100)
    outer_radius = 50
    inner_radius = 20
    
    for i in range(10):
        angle = i * np.pi / 5
        if i % 2 == 0:
            radius = outer_radius
        else:
            radius = inner_radius
        x = int(center[0] + radius * np.cos(angle))
        y = int(center[1] + radius * np.sin(angle))
        star_points.append([x, y])
    
    star_points = np.array(star_points, np.int32)
    cv2.polylines(img, [star_points], True, (255, 255, 255), 3)
    
    # Daha karmaşık şekil
    cv2.rectangle(img, (100, 200), (250, 300), (255, 255, 255), 3)
    cv2.rectangle(img, (175, 250), (300, 350), (255, 255, 255), 3)
    
    # Gri seviye dönüşümü
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = np.float32(gray)
    
    # Harris köşe tespiti
    # cv2.cornerHarris(src, blockSize, ksize, k)
    # blockSize: köşe tespiti için kullanılan pencere boyutu
    # ksize: Sobel türevi için kernel boyutu  
    # k: Harris tespit parametresi (genellikle 0.04-0.06)
    
    corners = cv2.cornerHarris(gray, 2, 3, 0.04)
    
    # Köşeleri genişlet (dilation)
    corners = cv2.dilate(corners, None)
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    # Gri seviye
    plt.subplot(2, 3, 2)
    plt.imshow(gray, cmap='gray')
    plt.title('Gri Seviye Görüntü')
    plt.axis('off')
    
    # Harris response
    plt.subplot(2, 3, 3)
    plt.imshow(corners, cmap='hot')
    plt.title('Harris Response')
    plt.colorbar()
    
    # Farklı threshold değerleri ile köşe tespiti
    thresholds = [0.01, 0.1, 0.2]
    
    for i, threshold in enumerate(thresholds):
        # Köşeleri işaretle (threshold üzerinde olanlar)
        img_corners = img.copy()
        img_corners[corners > threshold * corners.max()] = [0, 0, 255]
        
        plt.subplot(2, 3, 4 + i)
        plt.imshow(cv2.cvtColor(img_corners, cv2.COLOR_BGR2RGB))
        plt.title(f'Threshold: {threshold} * max')
        plt.axis('off')
        
        # Köşe sayısını say
        corner_count = np.sum(corners > threshold * corners.max())
        print(f"Threshold {threshold}: {corner_count} köşe tespit edildi")
    
    plt.tight_layout()
    plt.show()
    
    return img, gray

def shi_tomasi_corners(img, gray):
    """Shi-Tomasi köşe tespiti"""
    print("\n--- Shi-Tomasi Corner Detection ---")
    
    # goodFeaturesToTrack parametreleri
    # maxCorners: maksimum köşe sayısı
    # qualityLevel: köşe kalite seviyesi (0-1)
    # minDistance: köşeler arası minimum mesafe
    # blockSize: köşe tespiti için pencere boyutu
    
    params = [
        {'maxCorners': 25, 'qualityLevel': 0.01, 'minDistance': 10},
        {'maxCorners': 50, 'qualityLevel': 0.05, 'minDistance': 20},
        {'maxCorners': 100, 'qualityLevel': 0.1, 'minDistance': 30}
    ]
    
    plt.figure(figsize=(15, 5))
    
    for i, param in enumerate(params):
        # Köşeleri tespit et
        corners = cv2.goodFeaturesToTrack(
            gray, 
            maxCorners=param['maxCorners'],
            qualityLevel=param['qualityLevel'],
            minDistance=param['minDistance'],
            blockSize=3
        )
        
        # Sonucu görselleştir
        img_corners = img.copy()
        
        if corners is not None:
            corners = np.int32(corners).reshape(-1, 2)
            
            for j, corner in enumerate(corners):
                cv2.circle(img_corners, tuple(corner), 5, (0, 255, 0), -1)
                cv2.putText(img_corners, str(j+1), 
                           (corner[0]+10, corner[1]), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        plt.subplot(1, 3, i + 1)
        plt.imshow(cv2.cvtColor(img_corners, cv2.COLOR_BGR2RGB))
        title = f'Max: {param["maxCorners"]}, Quality: {param["qualityLevel"]}, MinDist: {param["minDistance"]}'
        plt.title(title)
        plt.axis('off')
        
        corner_count = len(corners) if corners is not None else 0
        print(f"Parametre Seti {i+1}: {corner_count} köşe tespit edildi")
    
    plt.tight_layout()
    plt.show()

def fast_corner_detection(img, gray):
    """FAST (Features from Accelerated Segment Test) köşe tespiti"""
    print("\n--- FAST Corner Detection ---")
    
    # FAST detektörü oluştur
    fast = cv2.FastFeatureDetector_create()
    
    # Farklı threshold değerleri dene
    thresholds = [10, 20, 50]
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    for i, threshold in enumerate(thresholds):
        # Threshold ayarla
        fast.setThreshold(threshold)
        
        # Köşeleri tespit et
        keypoints = fast.detect(gray, None)
        
        # Sonucu görselleştir
        img_fast = img.copy()
        
        for j, kp in enumerate(keypoints):
            x, y = int(kp.pt[0]), int(kp.pt[1])
            cv2.circle(img_fast, (x, y), 3, (0, 255, 255), -1)
            
            if j < 20:  # İlk 20 köşeyi numaralandır
                cv2.putText(img_fast, str(j+1), 
                           (x+5, y-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        
        plt.subplot(2, 3, i + 2)
        plt.imshow(cv2.cvtColor(img_fast, cv2.COLOR_BGR2RGB))
        plt.title(f'FAST - Threshold: {threshold}\\nKöşe Sayısı: {len(keypoints)}')
        plt.axis('off')
        
        print(f"FAST Threshold {threshold}: {len(keypoints)} köşe tespit edildi")
        
        # Non-maximum suppression ile/olmadan karşılaştırma
        if i == 1:  # Orta threshold için
            fast_no_nms = cv2.FastFeatureDetector_create()
            fast_no_nms.setThreshold(threshold)
            fast_no_nms.setNonmaxSuppression(False)
            
            keypoints_no_nms = fast_no_nms.detect(gray, None)
            
            img_no_nms = img.copy()
            for kp in keypoints_no_nms:
                x, y = int(kp.pt[0]), int(kp.pt[1])
                cv2.circle(img_no_nms, (x, y), 3, (255, 0, 255), -1)
            
            plt.subplot(2, 3, 5)
            plt.imshow(cv2.cvtColor(img_no_nms, cv2.COLOR_BGR2RGB))
            plt.title(f'FAST - NMS Kapalı\\nKöşe Sayısı: {len(keypoints_no_nms)}')
            plt.axis('off')
    
    # FAST algoritması bilgileri
    plt.subplot(2, 3, 6)
    plt.text(0.1, 0.9, 'FAST Algorithm Properties:', fontsize=12, weight='bold')
    plt.text(0.1, 0.8, f'• Type: {fast.getType()}', fontsize=10)
    plt.text(0.1, 0.7, f'• Threshold: {fast.getThreshold()}', fontsize=10)
    plt.text(0.1, 0.6, f'• NonMax Suppression: {fast.getNonmaxSuppression()}', fontsize=10)
    plt.text(0.1, 0.5, '• Avantajları:', fontsize=10, weight='bold')
    plt.text(0.1, 0.4, '  - Çok hızlı', fontsize=9)
    plt.text(0.1, 0.3, '  - Real-time uygulamalar için ideal', fontsize=9)
    plt.text(0.1, 0.2, '  - Basit threshold kontrolü', fontsize=9)
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def corner_detection_comparison():
    """Farklı köşe tespit algoritmalarının karşılaştırması"""
    print("\n--- Köşe Tespit Algoritmalarının Karşılaştırması ---")
    
    # Daha karmaşık test görüntüsü oluştur
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Çeşitli geometrik şekiller
    # Şah tahtası benzeri pattern
    for i in range(0, 200, 40):
        for j in range(0, 200, 40):
            if (i//40 + j//40) % 2 == 0:
                cv2.rectangle(img, (50+i, 50+j), (90+i, 90+j), (255, 255, 255), -1)
    
    # Daireler
    cv2.circle(img, (400, 100), 30, (255, 255, 255), 3)
    cv2.circle(img, (500, 100), 20, (255, 255, 255), -1)
    
    # Karmaşık poligon
    polygon = np.array([
        [300, 200], [350, 180], [400, 200], [420, 250],
        [380, 280], [340, 270], [320, 240]
    ], np.int32)
    cv2.polylines(img, [polygon], True, (255, 255, 255), 3)
    
    # Çizgiler
    cv2.line(img, (450, 200), (550, 300), (255, 255, 255), 3)
    cv2.line(img, (450, 300), (550, 200), (255, 255, 255), 3)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_float = np.float32(gray)
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Test Görüntüsü')
    plt.axis('off')
    
    # 1. Harris Corner Detection
    harris_corners = cv2.cornerHarris(gray_float, 2, 3, 0.04)
    harris_corners = cv2.dilate(harris_corners, None)
    
    img_harris = img.copy()
    img_harris[harris_corners > 0.01 * harris_corners.max()] = [255, 0, 0]
    
    plt.subplot(2, 3, 2)
    plt.imshow(cv2.cvtColor(img_harris, cv2.COLOR_BGR2RGB))
    plt.title('Harris Corner Detection')
    plt.axis('off')
    
    harris_count = np.sum(harris_corners > 0.01 * harris_corners.max())
    print(f"Harris: {harris_count} köşe")
    
    # 2. Shi-Tomasi
    shi_tomasi_corners = cv2.goodFeaturesToTrack(gray, 100, 0.01, 10)
    
    img_shi_tomasi = img.copy()
    if shi_tomasi_corners is not None:
        shi_tomasi_corners = np.int32(shi_tomasi_corners).reshape(-1, 2)
        for corner in shi_tomasi_corners:
            cv2.circle(img_shi_tomasi, tuple(corner), 3, (0, 255, 0), -1)
    
    plt.subplot(2, 3, 3)
    plt.imshow(cv2.cvtColor(img_shi_tomasi, cv2.COLOR_BGR2RGB))
    plt.title('Shi-Tomasi Corner Detection')
    plt.axis('off')
    
    shi_tomasi_count = len(shi_tomasi_corners) if shi_tomasi_corners is not None else 0
    print(f"Shi-Tomasi: {shi_tomasi_count} köşe")
    
    # 3. FAST
    fast = cv2.FastFeatureDetector_create(threshold=20)
    fast_keypoints = fast.detect(gray, None)
    
    img_fast = img.copy()
    for kp in fast_keypoints:
        x, y = int(kp.pt[0]), int(kp.pt[1])
        cv2.circle(img_fast, (x, y), 3, (0, 0, 255), -1)
    
    plt.subplot(2, 3, 4)
    plt.imshow(cv2.cvtColor(img_fast, cv2.COLOR_BGR2RGB))
    plt.title('FAST Corner Detection')
    plt.axis('off')
    
    print(f"FAST: {len(fast_keypoints)} köşe")
    
    # 4. ORB (Oriented FAST and Rotated BRIEF)
    orb = cv2.ORB_create(nfeatures=100)
    orb_keypoints = orb.detect(gray, None)
    
    img_orb = img.copy()
    for kp in orb_keypoints:
        x, y = int(kp.pt[0]), int(kp.pt[1])
        cv2.circle(img_orb, (x, y), 3, (255, 255, 0), -1)
    
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(img_orb, cv2.COLOR_BGR2RGB))
    plt.title('ORB Corner Detection')
    plt.axis('off')
    
    print(f"ORB: {len(orb_keypoints)} köşe")
    
    # 5. Performans karşılaştırması
    plt.subplot(2, 3, 6)
    
    algorithms = ['Harris', 'Shi-Tomasi', 'FAST', 'ORB']
    counts = [harris_count, shi_tomasi_count, len(fast_keypoints), len(orb_keypoints)]
    colors = ['red', 'green', 'blue', 'orange']
    
    bars = plt.bar(algorithms, counts, color=colors, alpha=0.7)
    plt.title('Köşe Tespit Performansı')
    plt.ylabel('Tespit Edilen Köşe Sayısı')
    plt.xticks(rotation=45)
    
    # Bar üzerinde değerleri göster
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                str(count), ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    # Algoritma özelliklerini yazdır
    print("\nAlgoritma Özellikleri:")
    print("Harris: Köşe kalitesi yüksek, hesaplama yoğun")
    print("Shi-Tomasi: Harris'in geliştirilmiş versiyonu, daha iyi köşe seçimi") 
    print("FAST: Çok hızlı, real-time uygulamalar için ideal")
    print("ORB: FAST tabanlı, rotation invariant, descriptor da üretir")

def real_world_corner_detection():
    """Gerçek dünya görüntülerinde köşe tespiti simülasyonu"""
    print("\n--- Gerçek Dünya Görüntüsü Simülasyonu ---")
    
    # Karmaşık bir sahne simüle et
    img = np.zeros((500, 700, 3), dtype=np.uint8)
    
    # Bina silüeti
    building_points = np.array([
        [50, 400], [50, 200], [100, 150], [150, 200], [150, 250],
        [200, 200], [250, 250], [250, 400]
    ], np.int32)
    cv2.fillPoly(img, [building_points], (100, 100, 100))
    cv2.polylines(img, [building_points], True, (255, 255, 255), 2)
    
    # Pencereler
    for i in range(3):
        for j in range(2):
            x = 70 + i * 40
            y = 220 + j * 60
            cv2.rectangle(img, (x, y), (x+20, y+30), (255, 255, 0), 2)
    
    # Araba şekli
    car_body = np.array([
        [350, 350], [500, 350], [520, 320], [520, 300], [480, 280],
        [420, 280], [380, 300], [350, 320]
    ], np.int32)
    cv2.fillPoly(img, [car_body], (150, 150, 150))
    cv2.polylines(img, [car_body], True, (255, 255, 255), 2)
    
    # Tekerlekler
    cv2.circle(img, (380, 350), 15, (255, 255, 255), 2)
    cv2.circle(img, (480, 350), 15, (255, 255, 255), 2)
    
    # Ağaç
    cv2.circle(img, (600, 300), 50, (0, 150, 0), -1)  # Yaprak
    cv2.rectangle(img, (590, 350), (610, 400), (139, 69, 19), -1)  # Gövde
    
    # Yol çizgileri
    for i in range(0, 700, 100):
        cv2.rectangle(img, (i, 420), (i+50, 430), (255, 255, 255), -1)
    
    # Gürültü ekle
    noise = np.random.randint(0, 50, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal sahne
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Karmaşık Sahne Simülasyonu')
    plt.axis('off')
    
    # Harris ile robust köşe tespiti
    gray_float = np.float32(gray)
    harris = cv2.cornerHarris(gray_float, 3, 3, 0.04)
    harris = cv2.dilate(harris, None)
    
    # Adaptive threshold
    harris_threshold = 0.02 * harris.max()
    img_harris = img.copy()
    img_harris[harris > harris_threshold] = [255, 0, 0]
    
    plt.subplot(2, 3, 2)
    plt.imshow(cv2.cvtColor(img_harris, cv2.COLOR_BGR2RGB))
    plt.title(f'Harris (Adaptive Threshold)\\nKöşe: {np.sum(harris > harris_threshold)}')
    plt.axis('off')
    
    # Shi-Tomasi ile kaliteli köşeler
    corners = cv2.goodFeaturesToTrack(gray, 50, 0.05, 20, blockSize=3)
    
    img_corners = img.copy()
    if corners is not None:
        corners = np.int32(corners).reshape(-1, 2)
        for i, corner in enumerate(corners):
            cv2.circle(img_corners, tuple(corner), 5, (0, 255, 0), -1)
            cv2.circle(img_corners, tuple(corner), 10, (0, 255, 0), 2)
    
    plt.subplot(2, 3, 3)
    plt.imshow(cv2.cvtColor(img_corners, cv2.COLOR_BGR2RGB))
    plt.title(f'Shi-Tomasi (Kaliteli)\\nKöşe: {len(corners) if corners is not None else 0}')
    plt.axis('off')
    
    # FAST ile hızlı tespit
    fast = cv2.FastFeatureDetector_create(threshold=30, nonmaxSuppression=True)
    fast_kp = fast.detect(gray, None)
    
    img_fast = img.copy()
    for kp in fast_kp:
        x, y = int(kp.pt[0]), int(kp.pt[1])
        cv2.circle(img_fast, (x, y), 3, (0, 0, 255), -1)
    
    plt.subplot(2, 3, 4)
    plt.imshow(cv2.cvtColor(img_fast, cv2.COLOR_BGR2RGB))
    plt.title(f'FAST (Real-time)\\nKöşe: {len(fast_kp)}')
    plt.axis('off')
    
    # Köşe kalitesi analizi
    plt.subplot(2, 3, 5)
    
    # Harris response'u histogram olarak göster
    harris_flat = harris[harris > 0]
    plt.hist(harris_flat, bins=50, alpha=0.7, color='red', label='Harris Response')
    plt.axvline(harris_threshold, color='red', linestyle='--', label=f'Threshold: {harris_threshold:.1e}')
    plt.xlabel('Harris Response Value')
    plt.ylabel('Frequency')
    plt.title('Harris Response Distribution')
    plt.legend()
    plt.yscale('log')
    
    # Özet bilgiler
    plt.subplot(2, 3, 6)
    plt.text(0.1, 0.9, 'Köşe Tespit Özeti:', fontsize=12, weight='bold')
    plt.text(0.1, 0.8, f'Harris: {np.sum(harris > harris_threshold)} köşe', fontsize=10)
    plt.text(0.1, 0.7, f'Shi-Tomasi: {len(corners) if corners is not None else 0} köşe', fontsize=10)
    plt.text(0.1, 0.6, f'FAST: {len(fast_kp)} köşe', fontsize=10)
    plt.text(0.1, 0.5, 'Öneriler:', fontsize=10, weight='bold')
    plt.text(0.1, 0.4, '• Harris: Yüksek kalite gerekli', fontsize=9)
    plt.text(0.1, 0.3, '• Shi-Tomasi: Tracking için ideal', fontsize=9)
    plt.text(0.1, 0.2, '• FAST: Real-time uygulamalar', fontsize=9)
    plt.text(0.1, 0.1, '• Threshold ayarı kritik', fontsize=9)
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """Ana fonksiyon"""
    print("=== OpenCV Corner Detection ===\n")
    
    # Harris köşe tespiti
    img, gray = harris_corner_detection()
    
    # Shi-Tomasi köşe tespiti
    shi_tomasi_corners(img, gray)
    
    # FAST köşe tespiti
    fast_corner_detection(img, gray)
    
    # Algoritmaları karşılaştır
    corner_detection_comparison()
    
    # Gerçek dünya simülasyonu
    real_world_corner_detection()
    
    print("\n=== Corner Detection Tamamlandı ===")

if __name__ == "__main__":
    main()