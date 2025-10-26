"""
2. Template Matching - Şablon Eşleştirme
OpenCV ile template matching teknikleri ve uygulamaları
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def temel_template_matching():
    """Temel template matching işlemleri"""
    print("=== Temel Template Matching ===\n")
    
    # Ana görüntü oluştur
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Farklı şekiller yerleştir
    cv2.rectangle(img, (50, 50), (150, 150), (255, 100, 100), -1)
    cv2.circle(img, (300, 100), 50, (100, 255, 100), -1)
    cv2.rectangle(img, (450, 50), (550, 150), (100, 100, 255), -1)
    
    # Aynı şekilleri farklı yerlerde tekrar et
    cv2.rectangle(img, (100, 250), (200, 350), (255, 100, 100), -1)
    cv2.circle(img, (400, 300), 50, (100, 255, 100), -1)
    cv2.rectangle(img, (250, 200), (350, 300), (100, 100, 255), -1)
    
    # Template olarak kullanılacak küçük bir kare oluştur
    template = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.rectangle(template, (0, 0), (100, 100), (255, 100, 100), -1)
    
    # Gri seviye dönüşümü
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    
    # Farklı matching metodları
    methods = [
        (cv2.TM_CCOEFF, 'TM_CCOEFF'),
        (cv2.TM_CCOEFF_NORMED, 'TM_CCOEFF_NORMED'),
        (cv2.TM_CCORR, 'TM_CCORR'),
        (cv2.TM_CCORR_NORMED, 'TM_CCORR_NORMED'),
        (cv2.TM_SQDIFF, 'TM_SQDIFF'),
        (cv2.TM_SQDIFF_NORMED, 'TM_SQDIFF_NORMED')
    ]
    
    plt.figure(figsize=(18, 12))
    
    # Orijinal görüntü ve template
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Ana Görüntü')
    plt.axis('off')
    
    plt.subplot(3, 3, 2)
    plt.imshow(cv2.cvtColor(template, cv2.COLOR_BGR2RGB))
    plt.title('Aranacak Template')
    plt.axis('off')
    
    # Her metot için matching yap
    for i, (method, method_name) in enumerate(methods):
        # Template matching uygula
        result = cv2.matchTemplate(img_gray, template_gray, method)
        
        # Minimum ve maksimum değerleri bul
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
        
        # SQDIFF metodları için minimum, diğerleri için maksimum kullan
        if method in [cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED]:
            top_left = min_loc
            match_val = min_val
        else:
            top_left = max_loc
            match_val = max_val
        
        # Template boyutlarını al
        h, w = template_gray.shape
        bottom_right = (top_left[0] + w, top_left[1] + h)
        
        # Sonucu görselleştir
        img_result = img.copy()
        cv2.rectangle(img_result, top_left, bottom_right, (0, 255, 255), 3)
        
        plt.subplot(3, 3, i + 3)
        plt.imshow(cv2.cvtColor(img_result, cv2.COLOR_BGR2RGB))
        plt.title(f'{method_name}\\nScore: {match_val:.3f}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return img, template, img_gray, template_gray

def multi_template_matching(img_gray, template_gray):
    """Çoklu template eşleştirme"""
    print("\n--- Çoklu Template Matching ---")
    
    # Template matching ile threshold kullanma
    result = cv2.matchTemplate(img_gray, template_gray, cv2.TM_CCOEFF_NORMED)
    
    # Threshold değeri
    threshold = 0.8
    
    # Threshold üzerindeki tüm eşleşmeleri bul
    locations = np.where(result >= threshold)
    
    # Template boyutları
    h, w = template_gray.shape
    
    plt.figure(figsize=(15, 5))
    
    # Matching sonucu (heatmap)
    plt.subplot(1, 3, 1)
    plt.imshow(result, cmap='hot')
    plt.title('Template Matching Sonucu')
    plt.colorbar()
    
    # Threshold uygulanmış
    plt.subplot(1, 3, 2)
    threshold_result = (result >= threshold).astype(np.uint8) * 255
    plt.imshow(threshold_result, cmap='gray')
    plt.title(f'Threshold >= {threshold}')
    
    # Ana görüntü üzerinde tüm eşleşmeleri göster
    img_matches = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    
    print(f"Bulunan eşleşme sayısı: {len(locations[0])}")
    
    for pt in zip(*locations[::-1]):  # locations'ı ters çevir
        cv2.rectangle(img_matches, pt, (pt[0] + w, pt[1] + h), (0, 255, 255), 2)
        cv2.putText(img_matches, f'{result[pt[1], pt[0]]:.2f}', 
                   (pt[0], pt[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
    plt.title('Tüm Eşleşmeler')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def olcek_degisken_template_matching():
    """Ölçek değişken template matching"""
    print("\n--- Ölçek Değişken Template Matching ---")
    
    # Ana görüntü oluştur
    img = np.zeros((500, 700, 3), dtype=np.uint8)
    
    # Farklı boyutlarda aynı şekli yerleştir
    sizes = [(50, 50), (100, 100), (150, 150), (80, 80)]
    positions = [(100, 100), (300, 150), (500, 200), (200, 350)]
    
    for (w, h), (x, y) in zip(sizes, positions):
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 100, 100), -1)
        cv2.rectangle(img, (x+10, y+10), (x+w-10, y+h-10), (100, 255, 100), -1)
    
    # Template oluştur (orta boy)
    template = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.rectangle(template, (0, 0), (100, 100), (255, 100, 100), -1)
    cv2.rectangle(template, (10, 10), (90, 90), (100, 255, 100), -1)
    
    # Gri seviye
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    
    # Farklı ölçeklerde template matching
    scales = np.linspace(0.5, 2.0, 8)
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Ana Görüntü (Farklı Boyutlar)')
    plt.axis('off')
    
    # Template
    plt.subplot(3, 3, 2)
    plt.imshow(cv2.cvtColor(template, cv2.COLOR_BGR2RGB))
    plt.title('Template')
    plt.axis('off')
    
    best_matches = []
    
    for scale in scales:
        # Template'i yeniden boyutlandır
        new_w = int(template_gray.shape[1] * scale)
        new_h = int(template_gray.shape[0] * scale)
        
        if new_w < img_gray.shape[1] and new_h < img_gray.shape[0] and new_w > 10 and new_h > 10:
            resized_template = cv2.resize(template_gray, (new_w, new_h))
            
            # Template matching
            result = cv2.matchTemplate(img_gray, resized_template, cv2.TM_CCOEFF_NORMED)
            
            # En iyi eşleşmeyi bul
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
            
            best_matches.append({
                'scale': scale,
                'score': max_val,
                'location': max_loc,
                'size': (new_w, new_h)
            })
    
    # En iyi eşleşmeleri sırala
    best_matches.sort(key=lambda x: x['score'], reverse=True)
    
    # En iyi 6 eşleşmeyi göster
    img_result = img.copy()
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    
    for i, match in enumerate(best_matches[:6]):
        pt = match['location']
        w, h = match['size']
        color = colors[i % len(colors)]
        
        cv2.rectangle(img_result, pt, (pt[0] + w, pt[1] + h), color, 2)
        cv2.putText(img_result, f'S:{match["scale"]:.1f}', 
                   (pt[0], pt[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Her ölçek için ayrı görselleştirme
        if i < 6:
            plt.subplot(3, 3, i + 4)
            single_result = img.copy()
            cv2.rectangle(single_result, pt, (pt[0] + w, pt[1] + h), (0, 255, 255), 3)
            plt.imshow(cv2.cvtColor(single_result, cv2.COLOR_BGR2RGB))
            plt.title(f'Ölçek: {match["scale"]:.1f}\\nSkor: {match["score"]:.3f}')
            plt.axis('off')
    
    plt.subplot(3, 3, 3)
    plt.imshow(cv2.cvtColor(img_result, cv2.COLOR_BGR2RGB))
    plt.title('Tüm Ölçeklerde En İyi Eşleşmeler')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Sonuçları yazdır
    print("En İyi Eşleşmeler:")
    for i, match in enumerate(best_matches[:5]):
        print(f"{i+1}. Ölçek: {match['scale']:.2f}, Skor: {match['score']:.3f}")

def rotation_invariant_template_matching():
    """Döndürme değişmez template matching"""
    print("\n--- Döndürme Değişmez Template Matching ---")
    
    # Ana görüntü oluştur
    img = np.zeros((500, 600, 3), dtype=np.uint8)
    
    # Farklı açılarda aynı şekli yerleştir
    angles = [0, 30, 60, 90, 120, 150]
    positions = [(100, 100), (300, 100), (500, 100), (100, 300), (300, 300), (500, 300)]
    
    # Şablon şekil - basit bir L şekli
    def draw_L_shape(image, center, size, angle, color):
        # L şeklinin köşe noktaları
        points = np.array([
            [0, 0], [size, 0], [size, size//3],
            [size//3, size//3], [size//3, size], [0, size]
        ], dtype=np.float32)
        
        # Merkezi (0,0) yap
        points[:, 0] -= size // 2
        points[:, 1] -= size // 2
        
        # Döndürme matrisi
        angle_rad = np.radians(angle)
        rotation_matrix = np.array([
            [np.cos(angle_rad), -np.sin(angle_rad)],
            [np.sin(angle_rad), np.cos(angle_rad)]
        ])
        
        # Döndür
        rotated_points = np.dot(points, rotation_matrix.T)
        
        # Merkeze taşı
        rotated_points[:, 0] += center[0]
        rotated_points[:, 1] += center[1]
        
        # Integer'a çevir
        rotated_points = rotated_points.astype(np.int32)
        
        cv2.fillPoly(image, [rotated_points], color)
        return rotated_points
    
    for angle, pos in zip(angles, positions):
        draw_L_shape(img, pos, 80, angle, (100, 150, 200))
    
    # Template oluştur (0 derece)
    template = np.zeros((100, 100, 3), dtype=np.uint8)
    draw_L_shape(template, (50, 50), 80, 0, (100, 150, 200))
    
    # Gri seviye
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    
    plt.figure(figsize=(15, 12))
    
    # Orijinal görüntü
    plt.subplot(3, 4, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Ana Görüntü (Farklı Açılar)')
    plt.axis('off')
    
    # Template
    plt.subplot(3, 4, 2)
    plt.imshow(cv2.cvtColor(template, cv2.COLOR_BGR2RGB))
    plt.title('Template (0°)')
    plt.axis('off')
    
    # Farklı açılarda template matching
    rotation_angles = range(0, 180, 15)
    best_matches = []
    
    for angle in rotation_angles:
        # Template'i döndür
        center = (template_gray.shape[1]//2, template_gray.shape[0]//2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated_template = cv2.warpAffine(template_gray, rotation_matrix, 
                                        (template_gray.shape[1], template_gray.shape[0]))
        
        # Template matching
        result = cv2.matchTemplate(img_gray, rotated_template, cv2.TM_CCOEFF_NORMED)
        
        # En iyi eşleşmeyi bul
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
        
        if max_val > 0.6:  # Threshold
            best_matches.append({
                'angle': angle,
                'score': max_val,
                'location': max_loc,
                'template': rotated_template
            })
    
    # En iyi eşleşmeleri sırala
    best_matches.sort(key=lambda x: x['score'], reverse=True)
    
    # En iyi 10 eşleşmeyi göster
    img_result = img.copy()
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), 
              (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 128, 0),
              (128, 255, 0), (0, 128, 255)]
    
    for i, match in enumerate(best_matches[:10]):
        pt = match['location']
        h, w = template_gray.shape
        color = colors[i % len(colors)]
        
        cv2.rectangle(img_result, pt, (pt[0] + w, pt[1] + h), color, 2)
        cv2.putText(img_result, f'{match["angle"]}°', 
                   (pt[0], pt[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # İlk 8 eşleşme için ayrı gösterim
        if i < 8:
            plt.subplot(3, 4, i + 5)
            single_result = img.copy()
            cv2.rectangle(single_result, pt, (pt[0] + w, pt[1] + h), (0, 255, 255), 3)
            plt.imshow(cv2.cvtColor(single_result, cv2.COLOR_BGR2RGB))
            plt.title(f'Açı: {match["angle"]}°\\nSkor: {match["score"]:.3f}')
            plt.axis('off')
    
    plt.subplot(3, 4, 3)
    plt.imshow(cv2.cvtColor(img_result, cv2.COLOR_BGR2RGB))
    plt.title('Tüm Açılarda Eşleşmeler')
    plt.axis('off')
    
    # En iyi döndürülmüş template'leri göster
    plt.subplot(3, 4, 4)
    if best_matches:
        best_rotated = best_matches[0]['template']
        plt.imshow(best_rotated, cmap='gray')
        plt.title(f'En İyi Template ({best_matches[0]["angle"]}°)')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("Döndürme Değişmez Eşleşmeler:")
    for i, match in enumerate(best_matches[:5]):
        print(f"{i+1}. Açı: {match['angle']}°, Skor: {match['score']:.3f}")

def main():
    """Ana fonksiyon"""
    print("=== OpenCV Template Matching ===\n")
    
    # Temel template matching
    img, template, img_gray, template_gray = temel_template_matching()
    
    # Çoklu template matching
    multi_template_matching(img_gray, template_gray)
    
    # Ölçek değişken matching
    olcek_degisken_template_matching()
    
    # Döndürme değişmez matching
    rotation_invariant_template_matching()
    
    print("\n=== Template Matching Tamamlandı ===")

if __name__ == "__main__":
    main()