"""
2. Color Mappings - Renk Eşleme ve Dönüşüm İşlemleri
OpenCV ile renk uzayları arası dönüşümler ve renk eşleme teknikleri
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def renk_uzaylari_donusumu():
    """
    Farklı renk uzayları arasında dönüşüm işlemleri
    """
    print("=== Renk Uzayları Dönüşümü ===\n")
    
    # Görüntü okuma
    img = cv2.imread('kopek.jpg')
    
    if img is None:
        print("Görüntü bulunamadı! Örnek görüntü oluşturuluyor...")
        # Renkli örnek görüntü oluştur
        img = np.zeros((300, 400, 3), dtype=np.uint8)
        cv2.rectangle(img, (50, 50), (150, 150), (255, 0, 0), -1)    # Mavi
        cv2.rectangle(img, (150, 50), (250, 150), (0, 255, 0), -1)   # Yeşil
        cv2.rectangle(img, (250, 50), (350, 150), (0, 0, 255), -1)   # Kırmızı
        cv2.rectangle(img, (100, 150), (300, 250), (255, 255, 0), -1) # Cyan
    
    # Farklı renk uzaylarına dönüştürme
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    
    plt.figure(figsize=(15, 10))
    
    # BGR (Orijinal)
    plt.subplot(2, 4, 1)
    plt.imshow(img_rgb)
    plt.title('RGB (Orijinal)')
    plt.axis('off')
    
    # HSV
    plt.subplot(2, 4, 2)
    plt.imshow(cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB))
    plt.title('HSV Renk Uzayı')
    plt.axis('off')
    
    # LAB
    plt.subplot(2, 4, 3)
    plt.imshow(cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB))
    plt.title('LAB Renk Uzayı')
    plt.axis('off')
    
    # Gri Seviye
    plt.subplot(2, 4, 4)
    plt.imshow(img_gray, cmap='gray')
    plt.title('Gri Seviye')
    plt.axis('off')
    
    # YUV
    plt.subplot(2, 4, 5)
    plt.imshow(cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB))
    plt.title('YUV Renk Uzayı')
    plt.axis('off')
    
    # HSV Kanallarını ayrı ayrı göster
    h, s, v = cv2.split(img_hsv)
    plt.subplot(2, 4, 6)
    plt.imshow(h, cmap='hsv')
    plt.title('HSV - Hue (Ton)')
    plt.axis('off')
    
    plt.subplot(2, 4, 7)
    plt.imshow(s, cmap='gray')
    plt.title('HSV - Saturation (Doygunluk)')
    plt.axis('off')
    
    plt.subplot(2, 4, 8)
    plt.imshow(v, cmap='gray')
    plt.title('HSV - Value (Parlaklık)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return img, img_hsv, img_lab

def renk_filtreleme(img):
    """
    HSV renk uzayında renk filtreleme
    """
    print("\n--- Renk Filtreleme (HSV) ---")
    
    # BGR'den HSV'ye dönüştürme
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Farklı renk aralıkları tanımlama
    # Mavi renk aralığı
    lower_blue = np.array([100, 50, 50])
    upper_blue = np.array([130, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Yeşil renk aralığı
    lower_green = np.array([40, 50, 50])
    upper_green = np.array([80, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    
    # Kırmızı renk aralığı (iki aralık gerekli)
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = mask_red1 + mask_red2
    
    # Maskeleri uygulama
    result_blue = cv2.bitwise_and(img, img, mask=mask_blue)
    result_green = cv2.bitwise_and(img, img, mask=mask_green)
    result_red = cv2.bitwise_and(img, img, mask=mask_red)
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(2, 4, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    # Mavi filtre
    plt.subplot(2, 4, 2)
    plt.imshow(mask_blue, cmap='gray')
    plt.title('Mavi Maske')
    plt.axis('off')
    
    plt.subplot(2, 4, 3)
    plt.imshow(cv2.cvtColor(result_blue, cv2.COLOR_BGR2RGB))
    plt.title('Mavi Filtreli')
    plt.axis('off')
    
    # Yeşil filtre
    plt.subplot(2, 4, 4)
    plt.imshow(mask_green, cmap='gray')
    plt.title('Yeşil Maske')
    plt.axis('off')
    
    plt.subplot(2, 4, 5)
    plt.imshow(cv2.cvtColor(result_green, cv2.COLOR_BGR2RGB))
    plt.title('Yeşil Filtreli')
    plt.axis('off')
    
    # Kırmızı filtre
    plt.subplot(2, 4, 6)
    plt.imshow(mask_red, cmap='gray')
    plt.title('Kırmızı Maske')
    plt.axis('off')
    
    plt.subplot(2, 4, 7)
    plt.imshow(cv2.cvtColor(result_red, cv2.COLOR_BGR2RGB))
    plt.title('Kırmızı Filtreli')
    plt.axis('off')
    
    # Tüm renklerin kombinasyonu
    combined_mask = cv2.bitwise_or(mask_blue, cv2.bitwise_or(mask_green, mask_red))
    result_combined = cv2.bitwise_and(img, img, mask=combined_mask)
    plt.subplot(2, 4, 8)
    plt.imshow(cv2.cvtColor(result_combined, cv2.COLOR_BGR2RGB))
    plt.title('Tüm Renkler Filtreli')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def renk_haritalama():
    """
    Renk haritası (colormap) uygulama işlemleri
    """
    print("\n--- Renk Haritaları ---")
    
    # Gri seviye görüntü oluştur
    gray_img = np.zeros((200, 300), dtype=np.uint8)
    
    # Gradyan oluştur
    for i in range(300):
        gray_img[:, i] = int(255 * i / 300)
    
    # Farklı renk haritaları uygula
    colormaps = [
        (cv2.COLORMAP_JET, 'JET'),
        (cv2.COLORMAP_HSV, 'HSV'),
        (cv2.COLORMAP_HOT, 'HOT'),
        (cv2.COLORMAP_COOL, 'COOL'),
        (cv2.COLORMAP_SPRING, 'SPRING'),
        (cv2.COLORMAP_SUMMER, 'SUMMER'),
        (cv2.COLORMAP_AUTUMN, 'AUTUMN'),
        (cv2.COLORMAP_WINTER, 'WINTER'),
        (cv2.COLORMAP_RAINBOW, 'RAINBOW'),
        (cv2.COLORMAP_OCEAN, 'OCEAN'),
        (cv2.COLORMAP_BONE, 'BONE'),
        (cv2.COLORMAP_PINK, 'PINK')
    ]
    
    plt.figure(figsize=(16, 12))
    
    # Orijinal gri görüntü
    plt.subplot(4, 4, 1)
    plt.imshow(gray_img, cmap='gray')
    plt.title('Orijinal (Gri)')
    plt.axis('off')
    
    # Renk haritalarını uygula
    for i, (colormap, name) in enumerate(colormaps[:11], 2):
        colored_img = cv2.applyColorMap(gray_img, colormap)
        plt.subplot(4, 4, i)
        plt.imshow(cv2.cvtColor(colored_img, cv2.COLOR_BGR2RGB))
        plt.title(name)
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def renk_kanallari_analizi(img):
    """
    Renk kanallarının ayrı ayrı analizi
    """
    print("\n--- Renk Kanalları Analizi ---")
    
    # BGR kanallarını ayırma
    b, g, r = cv2.split(img)
    
    # RGB görüntü oluştur
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    r_rgb, g_rgb, b_rgb = cv2.split(img_rgb)
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(2, 4, 1)
    plt.imshow(img_rgb)
    plt.title('Orijinal RGB')
    plt.axis('off')
    
    # Kırmızı kanal
    plt.subplot(2, 4, 2)
    plt.imshow(r_rgb, cmap='Reds')
    plt.title('Kırmızı Kanal')
    plt.axis('off')
    
    # Yeşil kanal
    plt.subplot(2, 4, 3)
    plt.imshow(g_rgb, cmap='Greens')
    plt.title('Yeşil Kanal')
    plt.axis('off')
    
    # Mavi kanal
    plt.subplot(2, 4, 4)
    plt.imshow(b_rgb, cmap='Blues')
    plt.title('Mavi Kanal')
    plt.axis('off')
    
    # Sadece kırmızı kanal (diğerleri sıfır)
    img_only_r = img_rgb.copy()
    img_only_r[:,:,1] = 0  # Yeşil sıfır
    img_only_r[:,:,2] = 0  # Mavi sıfır
    plt.subplot(2, 4, 5)
    plt.imshow(img_only_r)
    plt.title('Sadece Kırmızı')
    plt.axis('off')
    
    # Sadece yeşil kanal
    img_only_g = img_rgb.copy()
    img_only_g[:,:,0] = 0  # Kırmızı sıfır
    img_only_g[:,:,2] = 0  # Mavi sıfır
    plt.subplot(2, 4, 6)
    plt.imshow(img_only_g)
    plt.title('Sadece Yeşil')
    plt.axis('off')
    
    # Sadece mavi kanal
    img_only_b = img_rgb.copy()
    img_only_b[:,:,0] = 0  # Kırmızı sıfır
    img_only_b[:,:,1] = 0  # Yeşil sıfır
    plt.subplot(2, 4, 7)
    plt.imshow(img_only_b)
    plt.title('Sadece Mavi')
    plt.axis('off')
    
    # Kanalları birleştirme
    merged = cv2.merge([r_rgb, g_rgb, b_rgb])
    plt.subplot(2, 4, 8)
    plt.imshow(merged)
    plt.title('Birleştirilmiş')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def renk_dengesi_ayarlama(img):
    """
    Renk dengesi ve ton ayarlama işlemleri
    """
    print("\n--- Renk Dengesi Ayarlama ---")
    
    # LAB renk uzayına dönüştür
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # CLAHE (Contrast Limited Adaptive Histogram Equalization) uygula
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    
    # Kanalları birleştir ve geri dönüştür
    lab = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    # Farklı renk ayarlamaları
    # Parlaklık artırma
    bright = cv2.convertScaleAbs(img, alpha=1.2, beta=30)
    
    # Kontrast artırma
    contrast = cv2.convertScaleAbs(img, alpha=1.5, beta=0)
    
    # Gamma düzeltme
    gamma = 1.5
    gamma_corrected = np.array(255 * (img / 255) ** gamma, dtype='uint8')
    
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))
    plt.title('CLAHE Uygulanmış')
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(cv2.cvtColor(bright, cv2.COLOR_BGR2RGB))
    plt.title('Parlaklık Artırılmış')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.imshow(cv2.cvtColor(contrast, cv2.COLOR_BGR2RGB))
    plt.title('Kontrast Artırılmış')
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(gamma_corrected, cv2.COLOR_BGR2RGB))
    plt.title(f'Gamma Düzeltme (γ={gamma})')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """
    Ana fonksiyon - tüm renk eşleme işlemlerini çalıştırır
    """
    print("=== OpenCV Color Mappings (Renk Eşleme) ===\n")
    
    # Renk uzayları dönüşümü
    img, img_hsv, img_lab = renk_uzaylari_donusumu()
    
    # Renk filtreleme
    renk_filtreleme(img)
    
    # Renk haritaları
    renk_haritalama()
    
    # Renk kanalları analizi
    renk_kanallari_analizi(img)
    
    # Renk dengesi ayarlama
    renk_dengesi_ayarlama(img)
    
    print("\n=== Color Mappings Tamamlandı ===")

if __name__ == "__main__":
    main()