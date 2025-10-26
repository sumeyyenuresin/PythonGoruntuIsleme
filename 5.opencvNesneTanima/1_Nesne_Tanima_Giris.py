"""
1. Nesne Tanıma Giriş - Object Detection Fundamentals
OpenCV ile temel nesne tanıma teknikleri ve algoritmaları
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def temel_nesne_tanima_kavramlari():
    """Nesne tanımada kullanılan temel kavramlar ve teknikler"""
    print("=== Nesne Tanıma Temel Kavramları ===\n")
    
    # Örnek görüntü oluştur
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Farklı şekillerde nesneler yerleştir
    cv2.rectangle(img, (50, 50), (150, 150), (255, 0, 0), -1)    # Mavi kare
    cv2.circle(img, (300, 100), 50, (0, 255, 0), -1)            # Yeşil daire
    cv2.ellipse(img, (450, 100), (60, 40), 0, 0, 360, (0, 0, 255), -1)  # Kırmızı elips
    
    # Üçgen oluştur
    triangle = np.array([[100, 250], [50, 350], [150, 350]], np.int32)
    cv2.fillPoly(img, [triangle], (255, 255, 0))  # Sarı üçgen
    
    # Yıldız şekli
    star_outer = 40
    star_inner = 20
    center = (300, 300)
    star_points = []
    for i in range(10):
        angle = i * np.pi / 5
        if i % 2 == 0:
            radius = star_outer
        else:
            radius = star_inner
        x = int(center[0] + radius * np.cos(angle - np.pi/2))
        y = int(center[1] + radius * np.sin(angle - np.pi/2))
        star_points.append([x, y])
    
    star_points = np.array(star_points, np.int32)
    cv2.fillPoly(img, [star_points], (255, 0, 255))  # Magenta yıldız
    
    # Gürültü ekle
    noise = np.random.normal(0, 20, img.shape)
    img_noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal temiz görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Temiz Nesneler')
    plt.axis('off')
    
    # Gürültülü görüntü
    plt.subplot(2, 3, 2)
    plt.imshow(cv2.cvtColor(img_noisy, cv2.COLOR_BGR2RGB))
    plt.title('Gürültülü Görüntü')
    plt.axis('off')
    
    # Gri seviye dönüşüm
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    plt.subplot(2, 3, 3)
    plt.imshow(gray, cmap='gray')
    plt.title('Gri Seviye')
    plt.axis('off')
    
    # Threshold uygulama
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    plt.subplot(2, 3, 4)
    plt.imshow(binary, cmap='gray')
    plt.title('Binary Görüntü')
    plt.axis('off')
    
    # Kenar tespiti
    edges = cv2.Canny(gray, 50, 150)
    plt.subplot(2, 3, 5)
    plt.imshow(edges, cmap='gray')
    plt.title('Kenar Tespiti')
    plt.axis('off')
    
    # Morfolojik işlemler
    kernel = np.ones((5, 5), np.uint8)
    morphed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    plt.subplot(2, 3, 6)
    plt.imshow(morphed, cmap='gray')
    plt.title('Morfolojik İşlem')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return img, img_noisy, gray, binary, edges

def nesne_ozellikleri_analizi(img, binary):
    """Nesne özelliklerinin analizi"""
    print("\n--- Nesne Özelikleri Analizi ---")
    
    # Contour bulma
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Analiz için kopyalar oluştur
    img_contours = img.copy()
    img_analysis = img.copy()
    
    print(f"Bulunan nesne sayısı: {len(contours)}")
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    # Contourları çiz
    cv2.drawContours(img_contours, contours, -1, (0, 255, 255), 2)
    plt.subplot(2, 3, 2)
    plt.imshow(cv2.cvtColor(img_contours, cv2.COLOR_BGR2RGB))
    plt.title(f'Contourlar ({len(contours)} nesne)')
    plt.axis('off')
    
    # Her nesne için analiz
    for i, contour in enumerate(contours):
        if cv2.contourArea(contour) > 100:  # Küçük gürültüleri filtrele
            
            # Alan hesapla
            area = cv2.contourArea(contour)
            
            # Çevre hesapla
            perimeter = cv2.arcLength(contour, True)
            
            # Bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Minimum enclosing circle
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            
            # Moment hesaplama
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
            else:
                cX, cY = 0, 0
            
            # Aspect ratio
            aspect_ratio = float(w) / h
            
            # Extent (contour area / bounding rect area)
            extent = float(area) / (w * h)
            
            # Solidity (contour area / convex hull area)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / hull_area if hull_area > 0 else 0
            
            # Görselleştirme
            cv2.rectangle(img_analysis, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.circle(img_analysis, (int(cx), int(cy)), int(radius), (255, 0, 0), 2)
            cv2.circle(img_analysis, (cX, cY), 5, (255, 255, 255), -1)
            
            # Bilgi yazdır
            cv2.putText(img_analysis, f'ID:{i}', (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            print(f"Nesne {i}:")
            print(f"  Alan: {area:.0f}")
            print(f"  Çevre: {perimeter:.1f}")
            print(f"  Merkez: ({cX}, {cY})")
            print(f"  Aspect Ratio: {aspect_ratio:.2f}")
            print(f"  Extent: {extent:.2f}")
            print(f"  Solidity: {solidity:.2f}")
            print()
    
    plt.subplot(2, 3, 3)
    plt.imshow(cv2.cvtColor(img_analysis, cv2.COLOR_BGR2RGB))
    plt.title('Nesne Analizi')
    plt.axis('off')
    
    # Shape approximation
    img_approx = img.copy()
    for i, contour in enumerate(contours):
        if cv2.contourArea(contour) > 100:
            # Contour approximation
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Shape classification
            if len(approx) == 3:
                shape = "Triangle"
            elif len(approx) == 4:
                shape = "Rectangle"
            elif len(approx) > 4 and len(approx) <= 6:
                shape = "Pentagon/Hexagon"
            else:
                shape = "Circle/Complex"
            
            cv2.drawContours(img_approx, [approx], -1, (0, 255, 255), 2)
            
            # Merkez koordinatı
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                cv2.putText(img_approx, shape, (cX-30, cY), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    plt.subplot(2, 3, 4)
    plt.imshow(cv2.cvtColor(img_approx, cv2.COLOR_BGR2RGB))
    plt.title('Şekil Sınıflandırma')
    plt.axis('off')
    
    # Convex hull
    img_hull = img.copy()
    for contour in contours:
        if cv2.contourArea(contour) > 100:
            hull = cv2.convexHull(contour)
            cv2.drawContours(img_hull, [hull], -1, (255, 0, 0), 2)
            cv2.drawContours(img_hull, [contour], -1, (0, 255, 0), 1)
    
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(img_hull, cv2.COLOR_BGR2RGB))
    plt.title('Convex Hull (Mavi) vs Contour (Yeşil)')
    plt.axis('off')
    
    # Defects analysis
    img_defects = img.copy()
    for contour in contours:
        if cv2.contourArea(contour) > 100:
            hull = cv2.convexHull(contour, returnPoints=False)
            if len(hull) > 3:
                defects = cv2.convexityDefects(contour, hull)
                if defects is not None:
                    for i in range(defects.shape[0]):
                        s, e, f, d = defects[i, 0]
                        start = tuple(contour[s][0])
                        end = tuple(contour[e][0])
                        far = tuple(contour[f][0])
                        cv2.line(img_defects, start, end, [0, 255, 0], 2)
                        cv2.circle(img_defects, far, 5, [0, 0, 255], -1)
    
    plt.subplot(2, 3, 6)
    plt.imshow(cv2.cvtColor(img_defects, cv2.COLOR_BGR2RGB))
    plt.title('Convexity Defects')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def renk_bazli_nesne_tespiti():
    """Renk tabanlı nesne tespit yöntemleri"""
    print("\n--- Renk Bazlı Nesne Tespiti ---")
    
    # Renkli nesneler içeren görüntü oluştur
    img = np.zeros((300, 500, 3), dtype=np.uint8)
    
    # Farklı renklerde nesneler
    cv2.rectangle(img, (50, 50), (120, 120), (0, 0, 255), -1)     # Kırmızı
    cv2.circle(img, (200, 100), 40, (0, 255, 0), -1)             # Yeşil
    cv2.rectangle(img, (300, 50), (370, 120), (255, 0, 0), -1)   # Mavi
    cv2.circle(img, (100, 200), 35, (0, 255, 255), -1)          # Sarı
    cv2.ellipse(img, (250, 200), (50, 30), 0, 0, 360, (255, 0, 255), -1)  # Magenta
    cv2.rectangle(img, (350, 180), (420, 250), (255, 255, 0), -1) # Cyan
    
    # HSV'ye dönüştür
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Farklı renk aralıkları tanımla
    color_ranges = {
        'Kırmızı': {
            'lower1': np.array([0, 50, 50]), 'upper1': np.array([10, 255, 255]),
            'lower2': np.array([170, 50, 50]), 'upper2': np.array([180, 255, 255])
        },
        'Yeşil': {
            'lower': np.array([40, 50, 50]), 'upper': np.array([80, 255, 255])
        },
        'Mavi': {
            'lower': np.array([100, 50, 50]), 'upper': np.array([130, 255, 255])
        },
        'Sarı': {
            'lower': np.array([20, 50, 50]), 'upper': np.array([30, 255, 255])
        }
    }
    
    plt.figure(figsize=(15, 12))
    
    # Orijinal görüntü
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Renkli Görüntü')
    plt.axis('off')
    
    # HSV gösterimi
    plt.subplot(3, 3, 2)
    plt.imshow(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
    plt.title('HSV Renk Uzayı')
    plt.axis('off')
    
    plot_idx = 3
    detected_objects = {}
    
    for color_name, ranges in color_ranges.items():
        if 'lower1' in ranges:  # Kırmızı için özel durum
            mask1 = cv2.inRange(hsv, ranges['lower1'], ranges['upper1'])
            mask2 = cv2.inRange(hsv, ranges['lower2'], ranges['upper2'])
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            mask = cv2.inRange(hsv, ranges['lower'], ranges['upper'])
        
        # Morfolojik işlemler ile temizlik
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Contour bulma
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Tespit edilen nesneleri kaydet
        detected_objects[color_name] = len([c for c in contours if cv2.contourArea(c) > 500])
        
        # Sonucu göster
        plt.subplot(3, 3, plot_idx)
        plt.imshow(mask, cmap='gray')
        plt.title(f'{color_name} Maske ({detected_objects[color_name]} nesne)')
        plt.axis('off')
        plot_idx += 1
    
    # Tüm tespit edilenleri birleştir
    result = img.copy()
    plot_idx = 7
    
    for color_name, ranges in color_ranges.items():
        if 'lower1' in ranges:
            mask1 = cv2.inRange(hsv, ranges['lower1'], ranges['upper1'])
            mask2 = cv2.inRange(hsv, ranges['lower2'], ranges['upper2'])
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            mask = cv2.inRange(hsv, ranges['lower'], ranges['upper'])
        
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Bounding box çiz
        for contour in contours:
            if cv2.contourArea(contour) > 500:
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(result, (x, y), (x+w, y+h), (255, 255, 255), 2)
                cv2.putText(result, color_name, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    plt.subplot(3, 3, plot_idx)
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title('Tespit Edilen Renkli Nesneler')
    plt.axis('off')
    
    # İstatistikler
    plt.subplot(3, 3, plot_idx+1)
    colors = list(detected_objects.keys())
    counts = list(detected_objects.values())
    plt.bar(colors, counts, color=['red', 'green', 'blue', 'yellow'])
    plt.title('Tespit Edilen Nesne Sayıları')
    plt.xlabel('Renk')
    plt.ylabel('Nesne Sayısı')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.show()
    
    # Sonuçları yazdır
    print("Tespit Sonuçları:")
    for color, count in detected_objects.items():
        print(f"  {color}: {count} nesne")

def main():
    """Ana fonksiyon - tüm nesne tanıma temellerini gösterir"""
    print("=== OpenCV Nesne Tanıma Giriş ===\n")
    
    # Temel kavramlar
    img, img_noisy, gray, binary, edges = temel_nesne_tanima_kavramlari()
    
    # Nesne özelikleri analizi
    nesne_ozellikleri_analizi(img, binary)
    
    # Renk bazlı nesne tespiti
    renk_bazli_nesne_tespiti()
    
    print("\n=== Nesne Tanıma Giriş Tamamlandı ===")

if __name__ == "__main__":
    main()