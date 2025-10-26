"""
4. Edge Detection - Kenar Tespiti
OpenCV ile farklı kenar tespit algoritmaları ve uygulamaları
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def canny_edge_detection():
    """Canny kenar tespit algoritması"""
    print("=== Canny Edge Detection ===\n")
    
    # Test görüntüsü oluştur
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Farklı şekiller ve kenarlar
    cv2.rectangle(img, (50, 50), (200, 150), (255, 255, 255), -1)
    cv2.circle(img, (350, 100), 60, (200, 200, 200), -1)
    cv2.ellipse(img, (500, 100), (40, 60), 45, 0, 360, (150, 150, 150), -1)
    
    # Üçgen
    triangle = np.array([[100, 250], [200, 200], [250, 300]], np.int32)
    cv2.fillPoly(img, [triangle], (180, 180, 180))
    
    # Gradyan geçişi
    for i in range(100):
        intensity = int(255 * i / 100)
        cv2.rectangle(img, (350 + i, 250), (351 + i, 350), (intensity, intensity, intensity), -1)
    
    # Gürültülü alan
    noise_region = img[200:300, 500:600].copy()
    noise = np.random.randint(0, 100, noise_region.shape, dtype=np.uint8)
    img[200:300, 500:600] = cv2.add(noise_region, noise)
    
    # Gri seviye dönüşümü
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Gaussian blur uygula (gürültü azaltma)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Farklı Canny parametreleri
    canny_params = [
        (50, 100),   # Düşük threshold
        (100, 200),  # Orta threshold  
        (150, 300),  # Yüksek threshold
        (200, 400)   # Çok yüksek threshold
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
    
    # Gaussian blur
    plt.subplot(3, 3, 3)
    plt.imshow(blurred, cmap='gray')
    plt.title('Gaussian Blur')
    plt.axis('off')
    
    # Farklı Canny parametreleri ile kenar tespiti
    for i, (low, high) in enumerate(canny_params):
        edges = cv2.Canny(blurred, low, high)
        
        plt.subplot(3, 3, i + 4)
        plt.imshow(edges, cmap='gray')
        plt.title(f'Canny ({low}, {high})')
        plt.axis('off')
        
        # Kenar piksel sayısını hesapla
        edge_pixels = np.sum(edges > 0)
        total_pixels = edges.shape[0] * edges.shape[1]
        edge_percentage = (edge_pixels / total_pixels) * 100
        
        print(f"Canny ({low}, {high}): {edge_pixels} kenar piksel ({edge_percentage:.1f}%)")
    
    # Aperture size etkisi
    aperture_sizes = [3, 5, 7]
    
    for i, aperture in enumerate(aperture_sizes):
        edges = cv2.Canny(blurred, 100, 200, apertureSize=aperture)
        
        plt.subplot(3, 3, i + 8)
        plt.imshow(edges, cmap='gray')
        plt.title(f'Aperture Size: {aperture}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return img, gray, blurred

def sobel_edge_detection(img, gray):
    """Sobel kenar tespit algoritması"""
    print("\n--- Sobel Edge Detection ---")
    
    # Farklı kernel boyutları
    kernel_sizes = [1, 3, 5]
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(3, 4, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    for i, ksize in enumerate(kernel_sizes):
        # X yönünde Sobel
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
        sobel_x = np.absolute(sobel_x)
        sobel_x = np.uint8(sobel_x)
        
        # Y yönünde Sobel
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
        sobel_y = np.absolute(sobel_y)
        sobel_y = np.uint8(sobel_y)
        
        # Birleşik Sobel (magnitude)
        sobel_combined = cv2.addWeighted(sobel_x, 0.5, sobel_y, 0.5, 0)
        
        # Matematiksel olarak doğru magnitude
        sobel_magnitude = np.sqrt(sobel_x.astype(np.float32)**2 + sobel_y.astype(np.float32)**2)
        sobel_magnitude = np.uint8(np.clip(sobel_magnitude, 0, 255))
        
        # Görselleştirme
        plt.subplot(3, 4, i * 4 + 2)
        plt.imshow(sobel_x, cmap='gray')
        plt.title(f'Sobel X (ksize={ksize})')
        plt.axis('off')
        
        plt.subplot(3, 4, i * 4 + 3)
        plt.imshow(sobel_y, cmap='gray')
        plt.title(f'Sobel Y (ksize={ksize})')
        plt.axis('off')
        
        plt.subplot(3, 4, i * 4 + 4)
        plt.imshow(sobel_magnitude, cmap='gray')
        plt.title(f'Sobel Magnitude (ksize={ksize})')
        plt.axis('off')
        
        # İstatistikler
        x_max, y_max = np.max(sobel_x), np.max(sobel_y)
        mag_max = np.max(sobel_magnitude)
        print(f"Kernel size {ksize}: X_max={x_max}, Y_max={y_max}, Mag_max={mag_max}")
    
    plt.tight_layout()
    plt.show()

def laplacian_edge_detection(img, gray):
    """Laplacian kenar tespit algoritması"""
    print("\n--- Laplacian Edge Detection ---")
    
    # Farklı kernel boyutları ve depth değerleri
    kernel_sizes = [1, 3, 5]
    
    plt.figure(figsize=(15, 8))
    
    # Orijinal görüntü
    plt.subplot(2, 4, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    for i, ksize in enumerate(kernel_sizes):
        # Laplacian with CV_64F
        laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize)
        laplacian_abs = np.absolute(laplacian)
        laplacian_uint8 = np.uint8(laplacian_abs)
        
        # Laplacian with CV_8U (direct)
        laplacian_8u = cv2.Laplacian(gray, cv2.CV_8U, ksize=ksize)
        
        plt.subplot(2, 4, i + 2)
        plt.imshow(laplacian_uint8, cmap='gray')
        plt.title(f'Laplacian CV_64F (ksize={ksize})')
        plt.axis('off')
        
        plt.subplot(2, 4, i + 5)
        plt.imshow(laplacian_8u, cmap='gray')
        plt.title(f'Laplacian CV_8U (ksize={ksize})')
        plt.axis('off')
        
        # İstatistikler
        lap_min, lap_max = np.min(laplacian), np.max(laplacian)
        lap_mean = np.mean(laplacian_abs)
        print(f"Laplacian ksize {ksize}: min={lap_min:.1f}, max={lap_max:.1f}, mean={lap_mean:.1f}")
    
    plt.tight_layout()
    plt.show()

def edge_detection_comparison():
    """Farklı kenar tespit algoritmalarının karşılaştırması"""
    print("\n--- Kenar Tespit Algoritmalarının Karşılaştırması ---")
    
    # Daha karmaşık test görüntüsü
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Keskin kenarlar
    cv2.rectangle(img, (50, 50), (150, 150), (255, 255, 255), -1)
    
    # Yumuşak geçişler  
    center = (250, 100)
    for r in range(50, 0, -2):
        intensity = int(255 * (50 - r) / 50)
        cv2.circle(img, center, r, (intensity, intensity, intensity), -1)
    
    # Dokulu alan
    for i in range(350, 550, 10):
        for j in range(50, 150, 10):
            if (i + j) % 20 == 0:
                cv2.rectangle(img, (i, j), (i+5, j+5), (255, 255, 255), -1)
    
    # Gürültülü kenarlar
    noisy_rect = np.zeros((100, 100), dtype=np.uint8)
    noisy_rect[20:80, 20:80] = 255
    noise = np.random.randint(-50, 50, (100, 100))
    noisy_rect = np.clip(noisy_rect.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img[250:350, 50:150] = cv2.merge([noisy_rect, noisy_rect, noisy_rect])
    
    # İnce çizgiler
    for i in range(250, 350, 5):
        cv2.line(img, (i, 250), (i, 350), (255, 255, 255), 1)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    
    plt.figure(figsize=(15, 12))
    
    # Orijinal görüntü
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Test Görüntüsü\\n(Farklı Kenar Tipleri)')
    plt.axis('off')
    
    # 1. Canny Edge Detection
    canny = cv2.Canny(blurred, 100, 200)
    plt.subplot(3, 3, 2)
    plt.imshow(canny, cmap='gray')
    plt.title('Canny Edge Detection')
    plt.axis('off')
    
    canny_pixels = np.sum(canny > 0)
    print(f"Canny: {canny_pixels} kenar piksel")
    
    # 2. Sobel Edge Detection
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_mag = np.uint8(np.clip(sobel_mag, 0, 255))
    
    plt.subplot(3, 3, 3)
    plt.imshow(sobel_mag, cmap='gray')
    plt.title('Sobel Edge Detection')
    plt.axis('off')
    
    sobel_pixels = np.sum(sobel_mag > 50)  # Threshold
    print(f"Sobel: {sobel_pixels} kenar piksel (threshold=50)")
    
    # 3. Laplacian Edge Detection
    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    laplacian_abs = np.absolute(laplacian)
    laplacian_norm = np.uint8(np.clip(laplacian_abs, 0, 255))
    
    plt.subplot(3, 3, 4)
    plt.imshow(laplacian_norm, cmap='gray')
    plt.title('Laplacian Edge Detection')
    plt.axis('off')
    
    laplacian_pixels = np.sum(laplacian_norm > 50)  # Threshold
    print(f"Laplacian: {laplacian_pixels} kenar piksel (threshold=50)")
    
    # 4. Scharr Edge Detection  
    scharr_x = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
    scharr_y = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
    scharr_mag = np.sqrt(scharr_x**2 + scharr_y**2)
    scharr_norm = np.uint8(np.clip(scharr_mag, 0, 255))
    
    plt.subplot(3, 3, 5)
    plt.imshow(scharr_norm, cmap='gray')
    plt.title('Scharr Edge Detection')
    plt.axis('off')
    
    scharr_pixels = np.sum(scharr_norm > 50)  # Threshold
    print(f"Scharr: {scharr_pixels} kenar piksel (threshold=50)")
    
    # 5. Prewitt Edge Detection (manuel)
    kernel_prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    kernel_prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
    
    prewitt_x = cv2.filter2D(gray.astype(np.float32), -1, kernel_prewitt_x)
    prewitt_y = cv2.filter2D(gray.astype(np.float32), -1, kernel_prewitt_y)
    prewitt_mag = np.sqrt(prewitt_x**2 + prewitt_y**2)
    prewitt_norm = np.uint8(np.clip(prewitt_mag, 0, 255))
    
    plt.subplot(3, 3, 6)
    plt.imshow(prewitt_norm, cmap='gray')
    plt.title('Prewitt Edge Detection')
    plt.axis('off')
    
    prewitt_pixels = np.sum(prewitt_norm > 50)  # Threshold
    print(f"Prewitt: {prewitt_pixels} kenar piksel (threshold=50)")
    
    # 6. Roberts Cross Edge Detection
    kernel_roberts_x = np.array([[1, 0], [0, -1]], dtype=np.float32)
    kernel_roberts_y = np.array([[0, 1], [-1, 0]], dtype=np.float32)
    
    roberts_x = cv2.filter2D(gray.astype(np.float32), -1, kernel_roberts_x)
    roberts_y = cv2.filter2D(gray.astype(np.float32), -1, kernel_roberts_y)
    roberts_mag = np.sqrt(roberts_x**2 + roberts_y**2)
    roberts_norm = np.uint8(np.clip(roberts_mag, 0, 255))
    
    plt.subplot(3, 3, 7)
    plt.imshow(roberts_norm, cmap='gray')
    plt.title('Roberts Cross Edge Detection')
    plt.axis('off')
    
    roberts_pixels = np.sum(roberts_norm > 50)  # Threshold
    print(f"Roberts: {roberts_pixels} kenar piksel (threshold=50)")
    
    # Performans karşılaştırması
    plt.subplot(3, 3, 8)
    
    algorithms = ['Canny', 'Sobel', 'Laplacian', 'Scharr', 'Prewitt', 'Roberts']
    edge_counts = [canny_pixels, sobel_pixels, laplacian_pixels, 
                   scharr_pixels, prewitt_pixels, roberts_pixels]
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown']
    
    bars = plt.bar(algorithms, edge_counts, color=colors, alpha=0.7)
    plt.title('Kenar Tespit Performansı')
    plt.ylabel('Tespit Edilen Kenar Piksel Sayısı')
    plt.xticks(rotation=45)
    
    for bar, count in zip(bars, edge_counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                str(count), ha='center', va='bottom', fontsize=8)
    
    # Algoritma özellikleri
    plt.subplot(3, 3, 9)
    plt.text(0.1, 0.9, 'Algoritma Özellikleri:', fontsize=10, weight='bold')
    plt.text(0.1, 0.8, '• Canny: En iyi genel performans', fontsize=8)
    plt.text(0.1, 0.7, '• Sobel: Yön bilgisi, hızlı', fontsize=8)
    plt.text(0.1, 0.6, '• Laplacian: İkinci türev, gürültüye hassas', fontsize=8)
    plt.text(0.1, 0.5, '• Scharr: Sobel\'den daha iyi', fontsize=8)
    plt.text(0.1, 0.4, '• Prewitt: Sobel\'e benzer', fontsize=8)
    plt.text(0.1, 0.3, '• Roberts: Çok hızlı, basit', fontsize=8)
    plt.text(0.1, 0.1, 'Öneriler:', fontsize=9, weight='bold')
    plt.text(0.1, 0.05, 'Genel amaç: Canny, Hız: Roberts', fontsize=8)
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def advanced_edge_techniques():
    """Gelişmiş kenar tespit teknikleri"""
    print("\n--- Gelişmiş Kenar Tespit Teknikleri ---")
    
    # Karmaşık test görüntüsü
    img = np.zeros((500, 700, 3), dtype=np.uint8)
    
    # Farklı kontrast seviyelerinde kenarlar
    contrast_levels = [100, 150, 200, 255]
    for i, contrast in enumerate(contrast_levels):
        x_start = 50 + i * 150
        cv2.rectangle(img, (x_start, 50), (x_start + 100, 150), (contrast, contrast, contrast), -1)
        cv2.rectangle(img, (x_start + 25, 75), (x_start + 75, 125), (0, 0, 0), -1)
    
    # Farklı kalınlıklarda çizgiler
    line_thickness = [1, 3, 5, 7]
    for i, thickness in enumerate(line_thickness):
        y_pos = 200 + i * 30
        cv2.line(img, (100, y_pos), (600, y_pos), (255, 255, 255), thickness)
    
    # Daireler - farklı yarıçaplar
    radii = [10, 20, 30, 40]
    for i, radius in enumerate(radii):
        x_pos = 150 + i * 120
        cv2.circle(img, (x_pos, 400), radius, (255, 255, 255), 2)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    plt.figure(figsize=(15, 12))
    
    # Orijinal görüntü
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Test Görüntüsü\\n(Farklı Kenar Özellikleri)')
    plt.axis('off')
    
    # 1. Canny with different blur levels
    blur_levels = [(1, 1), (3, 3), (5, 5)]
    
    for i, (blur_x, blur_y) in enumerate(blur_levels):
        blurred = cv2.GaussianBlur(gray, (blur_x, blur_y), 0)
        canny = cv2.Canny(blurred, 100, 200)
        
        plt.subplot(3, 3, i + 2)
        plt.imshow(canny, cmap='gray')
        plt.title(f'Canny + Blur ({blur_x}x{blur_y})')
        plt.axis('off')
    
    # 2. Multi-scale edge detection
    scales = [0.5, 1.0, 2.0]
    
    for i, scale in enumerate(scales):
        # Görüntüyü yeniden boyutlandır
        if scale != 1.0:
            new_size = (int(gray.shape[1] * scale), int(gray.shape[0] * scale))
            scaled_img = cv2.resize(gray, new_size)
        else:
            scaled_img = gray.copy()
        
        # Kenar tespiti
        edges = cv2.Canny(scaled_img, 100, 200)
        
        # Orijinal boyuta geri döndür
        if scale != 1.0:
            edges = cv2.resize(edges, (gray.shape[1], gray.shape[0]))
        
        plt.subplot(3, 3, i + 5)
        plt.imshow(edges, cmap='gray')
        plt.title(f'Multi-scale (x{scale})')
        plt.axis('off')
    
    # 3. Morphological operations on edges
    edges_base = cv2.Canny(gray, 100, 200)
    
    # Closing (kenarları birleştir)
    kernel = np.ones((3, 3), np.uint8)
    edges_closed = cv2.morphologyEx(edges_base, cv2.MORPH_CLOSE, kernel)
    
    plt.subplot(3, 3, 8)
    plt.imshow(edges_closed, cmap='gray')
    plt.title('Morphological Closing')
    plt.axis('off')
    
    # Dilation (kenarları kalınlaştır)
    edges_dilated = cv2.dilate(edges_base, kernel, iterations=1)
    
    plt.subplot(3, 3, 9)
    plt.imshow(edges_dilated, cmap='gray')
    plt.title('Edge Dilation')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # İstatistiksel analiz
    print("Gelişmiş Teknik Analizi:")
    print(f"Temel Canny kenar sayısı: {np.sum(edges_base > 0)}")
    print(f"Morphological closing sonrası: {np.sum(edges_closed > 0)}")
    print(f"Dilation sonrası: {np.sum(edges_dilated > 0)}")

def edge_linking_and_contours():
    """Kenar bağlama ve kontur oluşturma"""
    print("\n--- Kenar Bağlama ve Kontur Oluşturma ---")
    
    # Kesik kenarları olan test görüntüsü
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Kesik çizgiler
    cv2.line(img, (50, 100), (150, 100), (255, 255, 255), 3)
    cv2.line(img, (170, 100), (250, 100), (255, 255, 255), 3)
    cv2.line(img, (270, 100), (350, 100), (255, 255, 255), 3)
    
    # Kesik daire
    cv2.ellipse(img, (150, 250), (50, 50), 0, 0, 180, (255, 255, 255), 3)
    cv2.ellipse(img, (150, 250), (50, 50), 0, 200, 340, (255, 255, 255), 3)
    
    # Kesik dikdörtgen
    cv2.line(img, (300, 200), (400, 200), (255, 255, 255), 3)  # Üst
    cv2.line(img, (400, 200), (400, 300), (255, 255, 255), 3)  # Sağ
    cv2.line(img, (300, 300), (380, 300), (255, 255, 255), 3)  # Alt (kesik)
    cv2.line(img, (300, 200), (300, 280), (255, 255, 255), 3)  # Sol (kesik)
    
    # Gürültü ekle
    noise_points = np.random.randint(0, 600, (100, 2))
    for point in noise_points:
        cv2.circle(img, tuple(point), 1, (255, 255, 255), -1)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Kesik Kenarlar ve Gürültü')
    plt.axis('off')
    
    # Temel Canny
    edges = cv2.Canny(gray, 50, 150)
    
    plt.subplot(2, 3, 2)
    plt.imshow(edges, cmap='gray')
    plt.title('Temel Canny')
    plt.axis('off')
    
    # Morphological closing ile kenar bağlama
    kernel_line = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1))
    edges_closed_h = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_line)
    
    kernel_line_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7))
    edges_closed = cv2.morphologyEx(edges_closed_h, cv2.MORPH_CLOSE, kernel_line_v)
    
    plt.subplot(2, 3, 3)
    plt.imshow(edges_closed, cmap='gray')
    plt.title('Kenar Bağlama (Closing)')
    plt.axis('off')
    
    # Gürültü temizleme
    kernel_clean = np.ones((2, 2), np.uint8)
    edges_opened = cv2.morphologyEx(edges_closed, cv2.MORPH_OPEN, kernel_clean)
    
    plt.subplot(2, 3, 4)
    plt.imshow(edges_opened, cmap='gray')
    plt.title('Gürültü Temizleme (Opening)')
    plt.axis('off')
    
    # Kontur bulma
    contours, hierarchy = cv2.findContours(edges_opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    img_contours = img.copy()
    cv2.drawContours(img_contours, contours, -1, (0, 255, 0), 2)
    
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(img_contours, cv2.COLOR_BGR2RGB))
    plt.title(f'Konturlar ({len(contours)} adet)')
    plt.axis('off')
    
    # Kontur filtreleme (alan bazlı)
    min_area = 100
    large_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]
    
    img_filtered = img.copy()
    cv2.drawContours(img_filtered, large_contours, -1, (0, 0, 255), 2)
    
    plt.subplot(2, 3, 6)
    plt.imshow(cv2.cvtColor(img_filtered, cv2.COLOR_BGR2RGB))
    plt.title(f'Filtrelenmiş Konturlar ({len(large_contours)} adet)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"Toplam kontur sayısı: {len(contours)}")
    print(f"Büyük kontur sayısı (>100 piksel): {len(large_contours)}")
    
    for i, contour in enumerate(large_contours):
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        print(f"Kontur {i+1}: Alan={area:.1f}, Çevre={perimeter:.1f}")

def main():
    """Ana fonksiyon"""
    print("=== OpenCV Edge Detection ===\n")
    
    # Canny kenar tespiti
    img, gray, blurred = canny_edge_detection()
    
    # Sobel kenar tespiti
    sobel_edge_detection(img, gray)
    
    # Laplacian kenar tespiti
    laplacian_edge_detection(img, gray)
    
    # Algoritmaları karşılaştır
    edge_detection_comparison()
    
    # Gelişmiş teknikler
    advanced_edge_techniques()
    
    # Kenar bağlama ve konturlar
    edge_linking_and_contours()
    
    print("\n=== Edge Detection Tamamlandı ===")

if __name__ == "__main__":
    main()