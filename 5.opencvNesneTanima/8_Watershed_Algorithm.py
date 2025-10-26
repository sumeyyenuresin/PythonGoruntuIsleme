"""
8. Watershed Algorithm - Watershed Algoritması
OpenCV ile watershed segmentasyonu ve nesne ayırma
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage.segmentation import watershed
from skimage.feature import peak_local_maxima

def basic_watershed():
    """Temel watershed algoritması"""
    print("=== Temel Watershed Algoritması ===\n")
    
    # Test görüntüsü oluştur - birbirine yakın daireler
    img = np.zeros((400, 500, 3), dtype=np.uint8)
    
    # Birbirine yakın daireler (touching objects)
    cv2.circle(img, (100, 100), 40, (255, 255, 255), -1)
    cv2.circle(img, (140, 120), 35, (255, 255, 255), -1)
    cv2.circle(img, (200, 100), 45, (255, 255, 255), -1)
    
    # İkinci grup
    cv2.circle(img, (100, 250), 30, (255, 255, 255), -1)
    cv2.circle(img, (130, 270), 25, (255, 255, 255), -1)
    cv2.circle(img, (160, 250), 30, (255, 255, 255), -1)
    
    # Üçüncü grup - overlap
    cv2.circle(img, (350, 150), 50, (255, 255, 255), -1)
    cv2.circle(img, (380, 180), 45, (255, 255, 255), -1)
    cv2.circle(img, (320, 180), 40, (255, 255, 255), -1)
    
    # Gürültü ekle
    noise = np.random.randint(0, 20, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    plt.figure(figsize=(15, 12))
    
    # Orijinal görüntü
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü\\n(Birbirine Yakın Nesneler)')
    plt.axis('off')
    
    # Binary threshold
    ret, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    plt.subplot(3, 3, 2)
    plt.imshow(thresh, cmap='gray')
    plt.title('Binary Threshold (OTSU)')
    plt.axis('off')
    
    # Noise removal
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    
    plt.subplot(3, 3, 3)
    plt.imshow(opening, cmap='gray')
    plt.title('Gürültü Temizleme (Opening)')
    plt.axis('off')
    
    # Sure background area
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    
    plt.subplot(3, 3, 4)
    plt.imshow(sure_bg, cmap='gray')
    plt.title('Kesin Arkaplan (Dilation)')
    plt.axis('off')
    
    # Finding sure foreground area
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    
    plt.subplot(3, 3, 5)
    plt.imshow(dist_transform, cmap='hot')
    plt.title('Distance Transform')
    plt.colorbar()
    
    ret, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
    
    plt.subplot(3, 3, 6)
    plt.imshow(sure_fg, cmap='gray')
    plt.title('Kesin Önplan (0.7 * max)')
    plt.axis('off')
    
    # Finding unknown region
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    plt.subplot(3, 3, 7)
    plt.imshow(unknown, cmap='gray')
    plt.title('Belirsiz Bölge\\n(Background - Foreground)')
    plt.axis('off')
    
    # Marker labelling
    ret, markers = cv2.connectedComponents(sure_fg)
    
    # Add one to all labels so that sure background is not 0, but 1
    markers = markers + 1
    
    # Now, mark the region of unknown with zero
    markers[unknown == 255] = 0
    
    plt.subplot(3, 3, 8)
    plt.imshow(markers, cmap='tab10')
    plt.title(f'Markers ({ret} label)')
    plt.colorbar()
    
    # Apply watershed
    markers = cv2.watershed(img, markers)
    img[markers == -1] = [255, 0, 0]  # Watershed lines kırmızı
    
    plt.subplot(3, 3, 9)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Watershed Sonucu\\n(Kırmızı: Sınırlar)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # İstatistikler
    unique_labels = np.unique(markers)
    watershed_regions = len(unique_labels) - 2  # -1 (boundaries) ve 1 (background) hariç
    print(f"Watershed ile {watershed_regions} bölge tespit edildi")
    print(f"Toplam marker sayısı: {ret}")
    print(f"Unique labels: {len(unique_labels)}")
    
    return img, markers

def interactive_watershed():
    """İnteraktif watershed - marker tabanlı"""
    print("\n--- Marker Tabanlı Watershed ---")
    
    # Karmaşık şekiller
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Farklı şekillerde nesneler
    # Grup 1: Rectangles
    cv2.rectangle(img, (50, 50), (120, 120), (255, 255, 255), -1)
    cv2.rectangle(img, (100, 100), (170, 170), (255, 255, 255), -1)
    
    # Grup 2: Mixed shapes
    cv2.circle(img, (250, 100), 35, (255, 255, 255), -1)
    cv2.rectangle(img, (220, 130), (280, 190), (255, 255, 255), -1)
    
    # Grup 3: Complex overlap
    cv2.ellipse(img, (400, 100), (40, 30), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (430, 120), (35, 25), 45, 0, 360, (255, 255, 255), -1)
    cv2.circle(img, (450, 90), 25, (255, 255, 255), -1)
    
    # Grup 4: Çizgili pattern
    for i in range(5):
        cv2.rectangle(img, (50 + i*25, 250), (70 + i*25, 320), (255, 255, 255), -1)
    
    # Grup 5: Concentric circles
    cv2.circle(img, (400, 300), 50, (255, 255, 255), -1)
    cv2.circle(img, (400, 300), 30, (100, 100, 100), -1)
    cv2.circle(img, (400, 300), 15, (200, 200, 200), -1)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Karmaşık Nesne Grubu')
    plt.axis('off')
    
    # Manuel marker oluşturma (simülasyon)
    markers = np.zeros(gray.shape, dtype=np.int32)
    
    # Farklı nesneler için farklı marker değerleri
    # Grup 1
    markers[70:100, 70:100] = 1
    markers[130:150, 130:150] = 2
    
    # Grup 2  
    markers[90:110, 240:260] = 3
    markers[150:170, 240:260] = 4
    
    # Grup 3
    markers[90:110, 390:410] = 5
    markers[110:130, 420:440] = 6
    markers[80:100, 440:460] = 7
    
    # Grup 4
    for i in range(5):
        markers[270:290, 60 + i*25:80 + i*25] = 8 + i
    
    # Grup 5 - concentric için merkez
    markers[290:310, 390:410] = 13
    
    plt.subplot(2, 3, 2)
    plt.imshow(markers, cmap='tab20')
    plt.title('Manuel Markers')
    plt.colorbar()
    
    # Watershed uygula
    markers_result = cv2.watershed(img, markers.copy())
    
    # Sonucu görselleştir
    img_result = img.copy()
    img_result[markers_result == -1] = [255, 0, 0]
    
    plt.subplot(2, 3, 3)
    plt.imshow(cv2.cvtColor(img_result, cv2.COLOR_BGR2RGB))
    plt.title('Manuel Marker Watershed')
    plt.axis('off')
    
    # Otomatik marker generation
    # Threshold + distance transform
    ret, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Distance transform
    dist = cv2.distanceTransform(thresh, cv2.DIST_L2, 3)
    
    # Local maxima bulma
    from scipy.ndimage import maximum_filter
    
    # Local maxima
    local_maxima = maximum_filter(dist, size=20) == dist
    local_maxima = local_maxima & (dist > 0.3 * dist.max())
    
    # Markers oluştur
    markers_auto = np.zeros_like(gray, dtype=np.int32)
    markers_auto[local_maxima] = np.arange(1, np.sum(local_maxima) + 1)
    
    # Watershed regions oluştur
    markers_auto = cv2.watershed(img, markers_auto.copy())
    
    plt.subplot(2, 3, 4)
    plt.imshow(local_maxima, cmap='gray')
    plt.title(f'Otomatik Local Maxima\\n({np.sum(local_maxima)} nokta)')
    plt.axis('off')
    
    # Otomatik sonuç
    img_auto = img.copy()
    img_auto[markers_auto == -1] = [0, 255, 0]
    
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(img_auto, cv2.COLOR_BGR2RGB))
    plt.title('Otomatik Watershed\\n(Yeşil: Sınırlar)')
    plt.axis('off')
    
    # Karşılaştırma
    plt.subplot(2, 3, 6)
    
    manual_regions = len(np.unique(markers_result)) - 2
    auto_regions = len(np.unique(markers_auto)) - 2
    
    methods = ['Manuel\\nMarkers', 'Otomatik\\nLocal Maxima']
    region_counts = [manual_regions, auto_regions]
    colors = ['blue', 'orange']
    
    bars = plt.bar(methods, region_counts, color=colors, alpha=0.7)
    plt.title('Bölge Sayısı Karşılaştırma')
    plt.ylabel('Tespit Edilen Bölge Sayısı')
    
    for bar, count in zip(bars, region_counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(count), ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    print(f"Manuel markers: {manual_regions} bölge")
    print(f"Otomatik local maxima: {auto_regions} bölge")

def watershed_3d_visualization():
    """Watershed'i 3D görselleştirme"""
    print("\n--- 3D Watershed Görselleştirme ---")
    
    # Basit test görüntüsü
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    
    # İki daire
    cv2.circle(img, (70, 100), 30, (255, 255, 255), -1)
    cv2.circle(img, (130, 100), 35, (255, 255, 255), -1)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Distance transform
    ret, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    dist = cv2.distanceTransform(thresh, cv2.DIST_L2, 3)
    
    plt.figure(figsize=(15, 10))
    
    # 2D görselleştirmeler
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal (İki Daire)')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(dist, cmap='hot')
    plt.title('Distance Transform')
    plt.colorbar()
    
    # Watershed markers
    ret, markers = cv2.threshold(dist, 0.5 * dist.max(), 255, 0)
    markers = np.uint8(markers)
    ret, markers = cv2.connectedComponents(markers)
    
    # Watershed uygula
    markers = cv2.watershed(img, markers)
    img[markers == -1] = [255, 0, 0]
    
    plt.subplot(2, 3, 3)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Watershed Sonucu')
    plt.axis('off')
    
    # 3D surface plot
    from mpl_toolkits.mplot3d import Axes3D
    
    # Distance transform 3D
    ax1 = plt.subplot(2, 3, 4, projection='3d')
    
    x = np.arange(0, dist.shape[1], 2)
    y = np.arange(0, dist.shape[0], 2)
    X, Y = np.meshgrid(x, y)
    Z = dist[::2, ::2]
    
    surface = ax1.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
    ax1.set_title('Distance Transform 3D')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y') 
    ax1.set_zlabel('Distance')
    
    # Inverted distance (watershed analogy)
    ax2 = plt.subplot(2, 3, 5, projection='3d')
    
    Z_inv = np.max(Z) - Z  # Invert for watershed visualization
    
    surface2 = ax2.plot_surface(X, Y, Z_inv, cmap='terrain', alpha=0.8)
    ax2.set_title('Watershed Topology\\n(Su Seviyesi Analojisi)')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Yükseklik')
    
    # Contour plot
    plt.subplot(2, 3, 6)
    
    contours = plt.contour(dist, levels=10, colors='black', alpha=0.6, linewidths=0.5)
    plt.contourf(dist, levels=10, cmap='viridis', alpha=0.8)
    plt.colorbar()
    plt.title('Distance Transform Contours\\n(Watershed Çizgileri)')
    
    # Watershed sınırlarını overlay
    watershed_boundaries = (markers == -1)
    plt.contour(watershed_boundaries, levels=[0.5], colors='red', linewidths=2)
    
    plt.tight_layout()
    plt.show()

def coin_separation_example():
    """Gerçek dünya örneği - Para ayırma"""
    print("\n--- Para Ayırma Örneği ---")
    
    # Para benzeri daireler oluştur
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Farklı boyutlarda "paralar"
    coins = [
        ((100, 100), 40),   # Büyük para
        ((200, 120), 35),   # Orta para
        ((150, 180), 30),   # Küçük para - overlap
        ((280, 100), 45),   # Büyük para
        ((320, 160), 25),   # Küçük para - yakın
        ((400, 120), 35),   # Orta para
        ((480, 100), 30),   # Küçük para
        ((450, 180), 40),   # Büyük para - overlap
        ((100, 300), 35),   # Aşağıda grup
        ((160, 320), 30),
        ((220, 300), 25),
        ((400, 300), 40),   # Sağ alt grup
        ((460, 320), 35),
    ]
    
    # Paraları çiz
    for center, radius in coins:
        # Ana para
        cv2.circle(img, center, radius, (220, 220, 220), -1)
        # İç kenar
        cv2.circle(img, center, radius-3, (255, 255, 255), -1)
        # Merkez nokta
        cv2.circle(img, center, 3, (180, 180, 180), -1)
    
    # Gerçekçilik için gürültü
    noise = np.random.randint(0, 15, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    
    # Gölge efekti
    for center, radius in coins:
        shadow_center = (center[0] + 2, center[1] + 2)
        cv2.circle(img, shadow_center, radius + 1, (50, 50, 50), 2)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    plt.figure(figsize=(15, 12))
    
    # Orijinal para görüntüsü
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(f'Para Koleksiyonu\\n({len(coins)} para)')
    plt.axis('off')
    
    # Preprocessing pipeline
    # 1. Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    plt.subplot(3, 3, 2)
    plt.imshow(blurred, cmap='gray')
    plt.title('Gaussian Blur')
    plt.axis('off')
    
    # 2. Threshold
    ret, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    plt.subplot(3, 3, 3)
    plt.imshow(thresh, cmap='gray')
    plt.title(f'OTSU Threshold\\n(threshold = {ret:.0f})')
    plt.axis('off')
    
    # 3. Morphological operations
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    
    plt.subplot(3, 3, 4)
    plt.imshow(opening, cmap='gray')
    plt.title('Morphological Opening')
    plt.axis('off')
    
    # 4. Distance transform
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    
    plt.subplot(3, 3, 5)
    plt.imshow(dist_transform, cmap='hot')
    plt.title('Distance Transform')
    plt.colorbar()
    
    # 5. Automatic marker detection
    # Local maxima for markers
    ret, sure_fg = cv2.threshold(dist_transform, 0.6 * dist_transform.max(), 255, 0)
    
    # Connected components for markers
    sure_fg = np.uint8(sure_fg)
    ret, markers = cv2.connectedComponents(sure_fg)
    
    plt.subplot(3, 3, 6)
    plt.imshow(markers, cmap='tab20')
    plt.title(f'Otomatik Markers\\n({ret-1} para tespit)')
    plt.colorbar()
    
    # 6. Watershed application
    # Background area
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    
    # Unknown area
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    # Marker preparation
    markers = markers + 1
    markers[unknown == 255] = 0
    
    # Apply watershed
    markers = cv2.watershed(img, markers)
    
    # Sonuçları görselleştir
    img_result = img.copy()
    img_result[markers == -1] = [0, 0, 255]  # Watershed lines mavi
    
    plt.subplot(3, 3, 7)
    plt.imshow(cv2.cvtColor(img_result, cv2.COLOR_BGR2RGB))
    plt.title('Watershed Segmentasyonu\\n(Mavi: Sınırlar)')
    plt.axis('off')
    
    # Individual coins with labels
    img_labeled = img.copy()
    
    # Her para için ayrı renk ve etiket
    unique_labels = np.unique(markers)
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
    
    coin_areas = []
    coin_centers = []
    
    for i, label in enumerate(unique_labels):
        if label == -1 or label == 1:  # Watershed line veya background
            continue
            
        # Bu label'a ait piksel maskesi
        mask = (markers == label).astype(np.uint8)
        
        # Konturu bul
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # En büyük konturu al
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            
            # Merkezi hesapla
            M = cv2.moments(largest_contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                coin_centers.append((cx, cy))
                coin_areas.append(area)
                
                # Konturu çiz
                color = [int(c * 255) for c in colors[i][:3]]
                cv2.drawContours(img_labeled, [largest_contour], -1, color, 2)
                
                # Label yaz
                cv2.putText(img_labeled, f'P{len(coin_areas)}', 
                           (cx-10, cy+5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    
    plt.subplot(3, 3, 8)
    plt.imshow(cv2.cvtColor(img_labeled, cv2.COLOR_BGR2RGB))
    plt.title(f'Etiketlenmiş Paralar\\n({len(coin_areas)} para)')
    plt.axis('off')
    
    # Para analizi
    plt.subplot(3, 3, 9)
    
    if coin_areas:
        # Para boyutlarına göre sınıflandırma
        small_coins = sum(1 for area in coin_areas if area < 2000)
        medium_coins = sum(1 for area in coin_areas if 2000 <= area < 4000)
        large_coins = sum(1 for area in coin_areas if area >= 4000)
        
        sizes = ['Küçük\\n(<2000px)', 'Orta\\n(2000-4000px)', 'Büyük\\n(>4000px)']
        counts = [small_coins, medium_coins, large_coins]
        colors_bar = ['lightcoral', 'lightskyblue', 'lightgreen']
        
        bars = plt.bar(sizes, counts, color=colors_bar, alpha=0.8)
        plt.title(f'Para Boyut Dağılımı\\nToplam: {len(coin_areas)} para')
        plt.ylabel('Para Sayısı')
        
        for bar, count in zip(bars, counts):
            if count > 0:
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                        str(count), ha='center', va='bottom')
        
        # İstatistikler yazdır
        print(f"Toplam para sayısı: {len(coin_areas)}")
        print(f"Küçük paralar: {small_coins}")
        print(f"Orta paralar: {medium_coins}")
        print(f"Büyük paralar: {large_coins}")
        print(f"Ortalama alan: {np.mean(coin_areas):.0f} piksel")
        print(f"Alan std: {np.std(coin_areas):.0f} piksel")
    
    plt.tight_layout()
    plt.show()

def main():
    """Ana fonksiyon"""
    print("=== OpenCV Watershed Algorithm ===\n")
    
    # Temel watershed
    img, markers = basic_watershed()
    
    # İnteraktif watershed
    interactive_watershed()
    
    # 3D görselleştirme
    watershed_3d_visualization()
    
    # Gerçek dünya örneği
    coin_separation_example()
    
    print("\n=== Watershed Algorithm Tamamlandı ===")

if __name__ == "__main__":
    main()