"""
4. Thresholding - Eşikleme İşlemleri
OpenCV ile farklı eşikleme teknikleri ve binary görüntü oluşturma
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def temel_thresholding():
    """
    Temel eşikleme işlemleri
    """
    print("=== Temel Thresholding İşlemleri ===\n")
    
    # Örnek görüntü oluştur veya oku
    img = cv2.imread('kopek.jpg')
    
    if img is None:
        print("Görüntü bulunamadı! Örnek görüntü oluşturuluyor...")
        # Gradient içeren örnek görüntü oluştur
        img = np.zeros((300, 400), dtype=np.uint8)
        
        # Farklı gri seviyelerde alanlar oluştur
        cv2.rectangle(img, (50, 50), (150, 150), 100, -1)   # Koyu gri
        cv2.rectangle(img, (200, 50), (300, 150), 180, -1)  # Açık gri
        cv2.circle(img, (125, 225), 50, 60, -1)             # Çok koyu
        cv2.circle(img, (275, 225), 50, 220, -1)            # Çok açık
        
        # Gradient ekleme
        for i in range(400):
            intensity = int(255 * i / 400)
            cv2.line(img, (i, 280), (i, 299), intensity, 1)
        
        gray = img
    else:
        # Gri seviyeye dönüştür
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Farklı eşik değerleri
    threshold_values = [50, 100, 127, 150, 200]
    
    plt.figure(figsize=(18, 12))
    
    # Orijinal görüntü
    plt.subplot(3, 4, 1)
    plt.imshow(gray, cmap='gray')
    plt.title('Orijinal Gri Görüntü')
    plt.axis('off')
    
    # Histogram
    plt.subplot(3, 4, 2)
    plt.hist(gray.ravel(), 256, [0, 256], color='black')
    plt.title('Histogram')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    
    # Farklı eşik değerleri ile binary thresholding
    for i, thresh_val in enumerate(threshold_values):
        ret, binary = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
        
        plt.subplot(3, 4, i+3)
        plt.imshow(binary, cmap='gray')
        plt.title(f'Binary Threshold = {thresh_val}')
        plt.axis('off')
    
    # Farklı threshold türleri
    threshold_types = [
        (cv2.THRESH_BINARY, 'BINARY'),
        (cv2.THRESH_BINARY_INV, 'BINARY_INV'),
        (cv2.THRESH_TRUNC, 'TRUNC'),
        (cv2.THRESH_TOZERO, 'TOZERO'),
        (cv2.THRESH_TOZERO_INV, 'TOZERO_INV')
    ]
    
    thresh_val = 127
    for i, (thresh_type, name) in enumerate(threshold_types):
        ret, result = cv2.threshold(gray, thresh_val, 255, thresh_type)
        
        plt.subplot(3, 4, i+8)
        plt.imshow(result, cmap='gray')
        plt.title(f'{name}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return gray

def adaptive_thresholding(gray):
    """
    Uyarlamalı (Adaptive) eşikleme işlemleri
    """
    print("\n--- Adaptive Thresholding ---")
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(gray, cmap='gray')
    plt.title('Orijinal Gri Görüntü')
    plt.axis('off')
    
    # Global threshold
    ret, global_thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    plt.subplot(2, 3, 2)
    plt.imshow(global_thresh, cmap='gray')
    plt.title('Global Threshold (127)')
    plt.axis('off')
    
    # Adaptive Mean Threshold
    adaptive_mean = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                         cv2.THRESH_BINARY, 11, 2)
    plt.subplot(2, 3, 3)
    plt.imshow(adaptive_mean, cmap='gray')
    plt.title('Adaptive Mean (11, 2)')
    plt.axis('off')
    
    # Adaptive Gaussian Threshold
    adaptive_gaussian = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY, 11, 2)
    plt.subplot(2, 3, 4)
    plt.imshow(adaptive_gaussian, cmap='gray')
    plt.title('Adaptive Gaussian (11, 2)')
    plt.axis('off')
    
    # Farklı block size ile adaptive threshold
    adaptive_large = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                          cv2.THRESH_BINARY, 21, 5)
    plt.subplot(2, 3, 5)
    plt.imshow(adaptive_large, cmap='gray')
    plt.title('Adaptive Mean (21, 5)')
    plt.axis('off')
    
    # Adaptive threshold karşılaştırması
    comparison = np.hstack((global_thresh, adaptive_mean, adaptive_gaussian))
    plt.subplot(2, 3, 6)
    plt.imshow(comparison, cmap='gray')
    plt.title('Karşılaştırma: Global | Mean | Gaussian')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def otsu_thresholding(gray):
    """
    Otsu's method ile otomatik eşikleme
    """
    print("\n--- Otsu's Method ---")
    
    plt.figure(figsize=(15, 8))
    
    # Orijinal görüntü ve histogram
    plt.subplot(2, 4, 1)
    plt.imshow(gray, cmap='gray')
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    plt.subplot(2, 4, 2)
    plt.hist(gray.ravel(), 256, [0, 256], color='black', alpha=0.7)
    plt.title('Histogram')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    
    # Manuel threshold
    ret_manual, manual_thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    plt.subplot(2, 4, 3)
    plt.imshow(manual_thresh, cmap='gray')
    plt.title(f'Manuel Threshold = 127')
    plt.axis('off')
    
    # Otsu threshold
    ret_otsu, otsu_thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    plt.subplot(2, 4, 4)
    plt.imshow(otsu_thresh, cmap='gray')
    plt.title(f'Otsu Threshold = {ret_otsu:.0f}')
    plt.axis('off')
    
    # Gaussian blur + Otsu
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    ret_blur_otsu, blur_otsu_thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    plt.subplot(2, 4, 5)
    plt.imshow(blur, cmap='gray')
    plt.title('Gaussian Blur')
    plt.axis('off')
    
    plt.subplot(2, 4, 6)
    plt.imshow(blur_otsu_thresh, cmap='gray')
    plt.title(f'Blur + Otsu = {ret_blur_otsu:.0f}')
    plt.axis('off')
    
    # Histogram ile Otsu threshold değerini göster
    plt.subplot(2, 4, 7)
    plt.hist(gray.ravel(), 256, [0, 256], color='black', alpha=0.7)
    plt.axvline(x=ret_otsu, color='red', linestyle='--', linewidth=2, label=f'Otsu = {ret_otsu:.0f}')
    plt.axvline(x=127, color='blue', linestyle='--', linewidth=2, label='Manuel = 127')
    plt.title('Threshold Değerleri')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    plt.legend()
    
    # Karşılaştırma
    comparison = np.hstack((manual_thresh, otsu_thresh, blur_otsu_thresh))
    plt.subplot(2, 4, 8)
    plt.imshow(comparison, cmap='gray')
    plt.title('Manuel | Otsu | Blur+Otsu')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"Otsu optimal threshold değeri: {ret_otsu:.2f}")
    print(f"Blur + Otsu optimal threshold değeri: {ret_blur_otsu:.2f}")

def advanced_thresholding():
    """
    İleri seviye eşikleme teknikleri
    """
    print("\n--- İleri Seviye Thresholding ---")
    
    # Gürültülü görüntü oluştur
    gray = np.zeros((300, 400), dtype=np.uint8)
    
    # Temel şekiller
    cv2.rectangle(gray, (50, 50), (180, 180), 120, -1)
    cv2.circle(gray, (300, 150), 60, 200, -1)
    cv2.ellipse(gray, (200, 250), (80, 40), 45, 0, 360, 160, -1)
    
    # Gürültü ekle
    noise = np.random.normal(0, 25, gray.shape).astype(np.uint8)
    noisy_gray = cv2.add(gray, noise)
    
    plt.figure(figsize=(16, 12))
    
    # Orijinal temiz görüntü
    plt.subplot(3, 4, 1)
    plt.imshow(gray, cmap='gray')
    plt.title('Temiz Görüntü')
    plt.axis('off')
    
    # Gürültülü görüntü
    plt.subplot(3, 4, 2)
    plt.imshow(noisy_gray, cmap='gray')
    plt.title('Gürültülü Görüntü')
    plt.axis('off')
    
    # Farklı yöntemlerle threshold
    # 1. Basit threshold
    _, simple_thresh = cv2.threshold(noisy_gray, 127, 255, cv2.THRESH_BINARY)
    plt.subplot(3, 4, 3)
    plt.imshow(simple_thresh, cmap='gray')
    plt.title('Basit Threshold')
    plt.axis('off')
    
    # 2. Otsu threshold
    _, otsu_thresh = cv2.threshold(noisy_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    plt.subplot(3, 4, 4)
    plt.imshow(otsu_thresh, cmap='gray')
    plt.title('Otsu Threshold')
    plt.axis('off')
    
    # 3. Gaussian blur + Otsu
    blurred = cv2.GaussianBlur(noisy_gray, (5, 5), 0)
    _, blur_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    plt.subplot(3, 4, 5)
    plt.imshow(blur_otsu, cmap='gray')
    plt.title('Blur + Otsu')
    plt.axis('off')
    
    # 4. Median filter + Otsu
    median_filtered = cv2.medianBlur(noisy_gray, 5)
    _, median_otsu = cv2.threshold(median_filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    plt.subplot(3, 4, 6)
    plt.imshow(median_otsu, cmap='gray')
    plt.title('Median + Otsu')
    plt.axis('off')
    
    # 5. Adaptive threshold
    adaptive = cv2.adaptiveThreshold(noisy_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    plt.subplot(3, 4, 7)
    plt.imshow(adaptive, cmap='gray')
    plt.title('Adaptive Threshold')
    plt.axis('off')
    
    # 6. Bilateral filter + Otsu
    bilateral = cv2.bilateralFilter(noisy_gray, 9, 75, 75)
    _, bilateral_otsu = cv2.threshold(bilateral, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    plt.subplot(3, 4, 8)
    plt.imshow(bilateral_otsu, cmap='gray')
    plt.title('Bilateral + Otsu')
    plt.axis('off')
    
    # 7. Multi-level thresholding simülasyonu
    multi_level = np.zeros_like(noisy_gray)
    multi_level[noisy_gray < 85] = 0      # Siyah
    multi_level[(noisy_gray >= 85) & (noisy_gray < 170)] = 128  # Gri
    multi_level[noisy_gray >= 170] = 255  # Beyaz
    
    plt.subplot(3, 4, 9)
    plt.imshow(multi_level, cmap='gray')
    plt.title('Multi-level Threshold')
    plt.axis('off')
    
    # 8. Hysteresis thresholding (Canny benzeri)
    # Yüksek ve düşük eşikler
    high_thresh = 180
    low_thresh = 100
    
    hysteresis = np.zeros_like(noisy_gray)
    strong_edges = noisy_gray > high_thresh
    weak_edges = (noisy_gray >= low_thresh) & (noisy_gray <= high_thresh)
    
    hysteresis[strong_edges] = 255
    hysteresis[weak_edges] = 127
    
    plt.subplot(3, 4, 10)
    plt.imshow(hysteresis, cmap='gray')
    plt.title('Hysteresis Threshold')
    plt.axis('off')
    
    # 9. Local threshold (pencere tabanlı)
    # Her pencere için ayrı threshold hesapla
    window_size = 50
    local_thresh = np.zeros_like(noisy_gray)
    
    for i in range(0, noisy_gray.shape[0], window_size):
        for j in range(0, noisy_gray.shape[1], window_size):
            window = noisy_gray[i:i+window_size, j:j+window_size]
            if window.size > 0:
                _, window_thresh = cv2.threshold(window, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                local_thresh[i:i+window_size, j:j+window_size] = window_thresh
    
    plt.subplot(3, 4, 11)
    plt.imshow(local_thresh, cmap='gray')
    plt.title('Local Window Threshold')
    plt.axis('off')
    
    # 10. Triangle threshold (Otsu alternatifi)
    # Histogram tabanlı üçgen yöntemi simülasyonu
    hist = cv2.calcHist([noisy_gray], [0], None, [256], [0, 256])
    
    # En yüksek peak bul
    peak_idx = np.argmax(hist)
    
    # Triangle method - basit implementasyon
    triangle_thresh = peak_idx + 50  # Simplified triangle method
    _, triangle_result = cv2.threshold(noisy_gray, triangle_thresh, 255, cv2.THRESH_BINARY)
    
    plt.subplot(3, 4, 12)
    plt.imshow(triangle_result, cmap='gray')
    plt.title(f'Triangle Method (T={triangle_thresh})')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def renk_bazli_thresholding():
    """
    Renkli görüntülerde eşikleme işlemleri
    """
    print("\n--- Renkli Görüntülerde Thresholding ---")
    
    # Renkli örnek görüntü oluştur
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    
    # Farklı renkli alanlar
    cv2.rectangle(img, (50, 50), (150, 150), (255, 0, 0), -1)    # Mavi
    cv2.rectangle(img, (200, 50), (300, 150), (0, 255, 0), -1)   # Yeşil
    cv2.rectangle(img, (50, 200), (150, 280), (0, 0, 255), -1)   # Kırmızı
    cv2.rectangle(img, (200, 200), (300, 280), (255, 255, 0), -1) # Sarı
    
    # Gürültü ekle
    noise = np.random.normal(0, 15, img.shape).astype(np.int16)
    img_noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal renkli görüntü
    plt.subplot(2, 4, 1)
    plt.imshow(cv2.cvtColor(img_noisy, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Renkli Görüntü')
    plt.axis('off')
    
    # Gri seviyeye çevir ve threshold uygula
    gray = cv2.cvtColor(img_noisy, cv2.COLOR_BGR2GRAY)
    _, gray_thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    plt.subplot(2, 4, 2)
    plt.imshow(gray_thresh, cmap='gray')
    plt.title('Gri Threshold')
    plt.axis('off')
    
    # Her kanal için ayrı threshold
    b, g, r = cv2.split(img_noisy)
    
    _, b_thresh = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, g_thresh = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, r_thresh = cv2.threshold(r, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Kanalları birleştir
    channel_thresh = cv2.merge([b_thresh, g_thresh, r_thresh])
    
    plt.subplot(2, 4, 3)
    plt.imshow(cv2.cvtColor(channel_thresh, cv2.COLOR_BGR2RGB))
    plt.title('Kanal Bazlı Threshold')
    plt.axis('off')
    
    # HSV renk uzayında threshold
    hsv = cv2.cvtColor(img_noisy, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    _, v_thresh = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    plt.subplot(2, 4, 4)
    plt.imshow(v_thresh, cmap='gray')
    plt.title('HSV Value Threshold')
    plt.axis('off')
    
    # Belirli renk aralıklarında threshold (renk filtreleme)
    # Kırmızı renk aralığı
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(mask_red1, mask_red2)
    
    plt.subplot(2, 4, 5)
    plt.imshow(red_mask, cmap='gray')
    plt.title('Kırmızı Renk Maskesi')
    plt.axis('off')
    
    # Yeşil renk aralığı
    lower_green = np.array([40, 50, 50])
    upper_green = np.array([80, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    
    plt.subplot(2, 4, 6)
    plt.imshow(green_mask, cmap='gray')
    plt.title('Yeşil Renk Maskesi')
    plt.axis('off')
    
    # Mavi renk aralığı
    lower_blue = np.array([100, 50, 50])
    upper_blue = np.array([130, 255, 255])
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    
    plt.subplot(2, 4, 7)
    plt.imshow(blue_mask, cmap='gray')
    plt.title('Mavi Renk Maskesi')
    plt.axis('off')
    
    # Tüm renk maskelerini birleştir
    combined_mask = cv2.bitwise_or(red_mask, cv2.bitwise_or(green_mask, blue_mask))
    
    plt.subplot(2, 4, 8)
    plt.imshow(combined_mask, cmap='gray')
    plt.title('Birleşik Renk Maskesi')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """
    Ana fonksiyon - tüm thresholding işlemlerini çalıştırır
    """
    print("=== OpenCV Thresholding (Eşikleme) ===\n")
    
    # Temel thresholding
    gray = temel_thresholding()
    
    # Adaptive thresholding
    adaptive_thresholding(gray)
    
    # Otsu's method
    otsu_thresholding(gray)
    
    # İleri seviye thresholding
    advanced_thresholding()
    
    # Renkli görüntülerde thresholding
    renk_bazli_thresholding()
    
    print("\n=== Thresholding İşlemleri Tamamlandı ===")

if __name__ == "__main__":
    main()