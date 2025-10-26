"""
8. Histogram - Histogram Analizi ve İyileştirmeler
OpenCV ile histogram hesaplama, eşitleme ve analiz teknikleri
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def temel_histogram_islemleri():
    """Temel histogram hesaplama ve görselleştirme"""
    print("=== Temel Histogram İşlemleri ===\n")
    
    # Görüntü okuma veya oluşturma
    img = cv2.imread('kopek.jpg')
    if img is None:
        # Test görüntüsü oluştur
        img = np.zeros((300, 400, 3), dtype=np.uint8)
        cv2.rectangle(img, (50, 50), (200, 200), (100, 150, 200), -1)
        cv2.circle(img, (300, 150), 80, (50, 100, 150), -1)
        
        # Gradient ekleme
        for i in range(400):
            intensity = int(255 * i / 400)
            cv2.line(img, (i, 250), (i, 299), (intensity, intensity, intensity), 1)
    
    # Gri seviye dönüşümü
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Renkli Görüntü')
    plt.axis('off')
    
    # Gri görüntü
    plt.subplot(2, 3, 2)
    plt.imshow(gray, cmap='gray')
    plt.title('Gri Seviye Görüntü')
    plt.axis('off')
    
    # Gri seviye histogram
    plt.subplot(2, 3, 3)
    hist_gray = cv2.calcHist([gray], [0], None, [256], [0, 256])
    plt.plot(hist_gray, color='black')
    plt.title('Gri Seviye Histogram')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    plt.xlim([0, 256])
    
    # Renkli histogram
    plt.subplot(2, 3, 4)
    colors = ['b', 'g', 'r']
    for i, color in enumerate(colors):
        hist = cv2.calcHist([img], [i], None, [256], [0, 256])
        plt.plot(hist, color=color, label=f'{color.upper()} Channel')
    plt.title('RGB Histogram')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    plt.legend()
    plt.xlim([0, 256])
    
    # Histogram eşitleme
    equalized = cv2.equalizeHist(gray)
    plt.subplot(2, 3, 5)
    plt.imshow(equalized, cmap='gray')
    plt.title('Histogram Eşitlenmiş')
    plt.axis('off')
    
    # Eşitlenmiş histogram
    plt.subplot(2, 3, 6)
    hist_eq = cv2.calcHist([equalized], [0], None, [256], [0, 256])
    plt.plot(hist_eq, color='red')
    plt.title('Eşitlenmiş Histogram')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    plt.xlim([0, 256])
    
    plt.tight_layout()
    plt.show()
    
    return img, gray

def adaptive_histogram_equalization(img, gray):
    """Uyarlamalı histogram eşitleme (CLAHE)"""
    print("\n--- Adaptive Histogram Equalization (CLAHE) ---")
    
    plt.figure(figsize=(15, 8))
    
    # Orijinal
    plt.subplot(2, 4, 1)
    plt.imshow(gray, cmap='gray')
    plt.title('Orijinal')
    plt.axis('off')
    
    # Global histogram equalization
    global_eq = cv2.equalizeHist(gray)
    plt.subplot(2, 4, 2)
    plt.imshow(global_eq, cmap='gray')
    plt.title('Global Equalization')
    plt.axis('off')
    
    # CLAHE farklı parametreler
    clahe1 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl1 = clahe1.apply(gray)
    plt.subplot(2, 4, 3)
    plt.imshow(cl1, cmap='gray')
    plt.title('CLAHE (2.0, 8x8)')
    plt.axis('off')
    
    clahe2 = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8,8))
    cl2 = clahe2.apply(gray)
    plt.subplot(2, 4, 4)
    plt.imshow(cl2, cmap='gray')
    plt.title('CLAHE (5.0, 8x8)')
    plt.axis('off')
    
    # Histogram karşılaştırması
    plt.subplot(2, 4, 5)
    hist_orig = cv2.calcHist([gray], [0], None, [256], [0, 256])
    plt.plot(hist_orig, color='black', label='Original')
    plt.title('Orijinal Histogram')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    plt.xlim([0, 256])
    
    plt.subplot(2, 4, 6)
    hist_global = cv2.calcHist([global_eq], [0], None, [256], [0, 256])
    plt.plot(hist_global, color='red', label='Global EQ')
    plt.title('Global EQ Histogram')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    plt.xlim([0, 256])
    
    plt.subplot(2, 4, 7)
    hist_clahe1 = cv2.calcHist([cl1], [0], None, [256], [0, 256])
    plt.plot(hist_clahe1, color='blue', label='CLAHE 2.0')
    plt.title('CLAHE 2.0 Histogram')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    plt.xlim([0, 256])
    
    plt.subplot(2, 4, 8)
    hist_clahe2 = cv2.calcHist([cl2], [0], None, [256], [0, 256])
    plt.plot(hist_clahe2, color='green', label='CLAHE 5.0')
    plt.title('CLAHE 5.0 Histogram')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    plt.xlim([0, 256])
    
    plt.tight_layout()
    plt.show()

def histogram_matching():
    """Histogram matching/specification"""
    print("\n--- Histogram Matching ---")
    
    # İki farklı görüntü oluştur
    source = np.zeros((200, 300), dtype=np.uint8)
    cv2.rectangle(source, (50, 50), (150, 150), 100, -1)
    cv2.circle(source, (200, 100), 50, 150, -1)
    
    target = np.zeros((200, 300), dtype=np.uint8)
    cv2.rectangle(target, (30, 30), (130, 130), 200, -1)
    cv2.circle(target, (220, 120), 40, 80, -1)
    
    plt.figure(figsize=(12, 8))
    
    # Kaynak görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(source, cmap='gray')
    plt.title('Kaynak Görüntü')
    plt.axis('off')
    
    # Hedef görüntü
    plt.subplot(2, 3, 2)
    plt.imshow(target, cmap='gray')
    plt.title('Hedef Görüntü')
    plt.axis('off')
    
    # Histogram matching (basit implementasyon)
    # Gerçek histogram matching için scikit-image kullanılabilir
    # Burada basit bir yaklaşım gösteriyoruz
    source_eq = cv2.equalizeHist(source)
    target_eq = cv2.equalizeHist(target)
    matched = cv2.equalizeHist(source_eq)  # Simplified matching
    
    plt.subplot(2, 3, 3)
    plt.imshow(matched, cmap='gray')
    plt.title('Eşleştirilmiş (Basit)')
    plt.axis('off')
    
    # Histogramlar
    plt.subplot(2, 3, 4)
    hist_source = cv2.calcHist([source], [0], None, [256], [0, 256])
    plt.plot(hist_source, color='blue', label='Kaynak')
    plt.title('Kaynak Histogram')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    plt.xlim([0, 256])
    
    plt.subplot(2, 3, 5)
    hist_target = cv2.calcHist([target], [0], None, [256], [0, 256])
    plt.plot(hist_target, color='red', label='Hedef')
    plt.title('Hedef Histogram')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    plt.xlim([0, 256])
    
    plt.subplot(2, 3, 6)
    hist_matched = cv2.calcHist([matched], [0], None, [256], [0, 256])
    plt.plot(hist_matched, color='green', label='Eşleştirilmiş')
    plt.title('Eşleştirilmiş Histogram')
    plt.xlabel('Piksel Değeri')
    plt.ylabel('Frekans')
    plt.xlim([0, 256])
    
    plt.tight_layout()
    plt.show()

def main():
    """Ana fonksiyon"""
    print("=== OpenCV Histogram ===\n")
    
    img, gray = temel_histogram_islemleri()
    adaptive_histogram_equalization(img, gray)
    histogram_matching()
    
    print("\n=== Histogram Tamamlandı ===")

if __name__ == "__main__":
    main()