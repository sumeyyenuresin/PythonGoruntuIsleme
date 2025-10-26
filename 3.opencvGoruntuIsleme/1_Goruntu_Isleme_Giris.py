"""
1. Görüntü İşleme Giriş
OpenCV ile temel görüntü işleme operasyonları
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def temel_goruntu_islemleri():
    """
    Temel görüntü okuma, gösterme ve kaydetme işlemleri
    """
    # Görüntü okuma
    img = cv2.imread('kopek.jpg')
    
    if img is None:
        print("Görüntü bulunamadı! Örnek görüntü oluşturuluyor...")
        # Örnek görüntü oluştur
        img = np.zeros((300, 400, 3), dtype=np.uint8)
        cv2.rectangle(img, (50, 50), (350, 250), (0, 255, 0), -1)
        cv2.putText(img, 'Ornek Goruntu', (80, 160), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Görüntü bilgilerini göster
    print(f"Görüntü boyutları: {img.shape}")
    print(f"Görüntü tipi: {img.dtype}")
    
    # BGR'den RGB'ye dönüştürme
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Matplotlib ile gösterme
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    # Gri seviyeye dönüştürme
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    plt.subplot(1, 3, 2)
    plt.imshow(gray, cmap='gray')
    plt.title('Gri Seviye')
    plt.axis('off')
    
    # Görüntü kopyalama
    img_copy = img.copy()
    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB))
    plt.title('Kopya Görüntü')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return img, img_rgb, gray

def goruntu_boyutlandirma(img):
    """
    Görüntü yeniden boyutlandırma işlemleri
    """
    print("\n--- Görüntü Boyutlandırma ---")
    
    # Orijinal boyut
    height, width = img.shape[:2]
    print(f"Orijinal boyut: {width}x{height}")
    
    plt.figure(figsize=(15, 5))
    
    # Orijinal
    plt.subplot(1, 4, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(f'Orijinal\n{width}x{height}')
    plt.axis('off')
    
    # Sabit boyutla yeniden boyutlandırma
    resized1 = cv2.resize(img, (200, 150))
    plt.subplot(1, 4, 2)
    plt.imshow(cv2.cvtColor(resized1, cv2.COLOR_BGR2RGB))
    plt.title('Sabit Boyut\n200x150')
    plt.axis('off')
    
    # Oransal boyutlandırma (%50)
    resized2 = cv2.resize(img, None, fx=0.5, fy=0.5)
    plt.subplot(1, 4, 3)
    plt.imshow(cv2.cvtColor(resized2, cv2.COLOR_BGR2RGB))
    plt.title('%50 Oransal')
    plt.axis('off')
    
    # Farklı interpolasyon yöntemi
    resized3 = cv2.resize(img, (300, 200), interpolation=cv2.INTER_CUBIC)
    plt.subplot(1, 4, 4)
    plt.imshow(cv2.cvtColor(resized3, cv2.COLOR_BGR2RGB))
    plt.title('INTER_CUBIC\n300x200')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def goruntu_dondurmeler(img):
    """
    Görüntü döndürme ve çevirme işlemleri
    """
    print("\n--- Görüntü Döndürme ve Çevirme ---")
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal
    plt.subplot(2, 4, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal')
    plt.axis('off')
    
    # Yatay çevirme
    flipped_h = cv2.flip(img, 1)
    plt.subplot(2, 4, 2)
    plt.imshow(cv2.cvtColor(flipped_h, cv2.COLOR_BGR2RGB))
    plt.title('Yatay Çevirme')
    plt.axis('off')
    
    # Dikey çevirme
    flipped_v = cv2.flip(img, 0)
    plt.subplot(2, 4, 3)
    plt.imshow(cv2.cvtColor(flipped_v, cv2.COLOR_BGR2RGB))
    plt.title('Dikey Çevirme')
    plt.axis('off')
    
    # Her iki yönde çevirme
    flipped_both = cv2.flip(img, -1)
    plt.subplot(2, 4, 4)
    plt.imshow(cv2.cvtColor(flipped_both, cv2.COLOR_BGR2RGB))
    plt.title('Her İki Yön')
    plt.axis('off')
    
    # 90 derece döndürme
    rotated_90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    plt.subplot(2, 4, 5)
    plt.imshow(cv2.cvtColor(rotated_90, cv2.COLOR_BGR2RGB))
    plt.title('90° Saat Yönü')
    plt.axis('off')
    
    # 180 derece döndürme
    rotated_180 = cv2.rotate(img, cv2.ROTATE_180)
    plt.subplot(2, 4, 6)
    plt.imshow(cv2.cvtColor(rotated_180, cv2.COLOR_BGR2RGB))
    plt.title('180° Döndürme')
    plt.axis('off')
    
    # 270 derece döndürme
    rotated_270 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    plt.subplot(2, 4, 7)
    plt.imshow(cv2.cvtColor(rotated_270, cv2.COLOR_BGR2RGB))
    plt.title('270° (90° Ters)')
    plt.axis('off')
    
    # Özel açıda döndürme
    center = (img.shape[1]//2, img.shape[0]//2)
    rotation_matrix = cv2.getRotationMatrix2D(center, 45, 1.0)
    rotated_45 = cv2.warpAffine(img, rotation_matrix, (img.shape[1], img.shape[0]))
    plt.subplot(2, 4, 8)
    plt.imshow(cv2.cvtColor(rotated_45, cv2.COLOR_BGR2RGB))
    plt.title('45° Özel Döndürme')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def goruntu_kirpma(img):
    """
    Görüntü kırpma işlemleri
    """
    print("\n--- Görüntü Kırpma ---")
    
    height, width = img.shape[:2]
    
    plt.figure(figsize=(12, 4))
    
    # Orijinal
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    # Merkezi kırpma
    center_x, center_y = width//2, height//2
    crop_width, crop_height = width//2, height//2
    
    x1 = center_x - crop_width//2
    y1 = center_y - crop_height//2
    x2 = center_x + crop_width//2
    y2 = center_y + crop_height//2
    
    cropped_center = img[y1:y2, x1:x2]
    plt.subplot(1, 3, 2)
    plt.imshow(cv2.cvtColor(cropped_center, cv2.COLOR_BGR2RGB))
    plt.title('Merkez Kırpma')
    plt.axis('off')
    
    # Köşe kırpma
    cropped_corner = img[0:height//2, 0:width//2]
    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(cropped_corner, cv2.COLOR_BGR2RGB))
    plt.title('Sol Üst Köşe Kırpma')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """
    Ana fonksiyon - tüm işlemleri sırayla çalıştırır
    """
    print("=== OpenCV Görüntü İşleme Giriş ===\n")
    
    # Temel işlemler
    img, img_rgb, gray = temel_goruntu_islemleri()
    
    # Boyutlandırma
    goruntu_boyutlandirma(img)
    
    # Döndürme ve çevirme
    goruntu_dondurmeler(img)
    
    # Kırpma
    goruntu_kirpma(img)
    
    print("\n=== Görüntü İşleme Giriş Tamamlandı ===")

if __name__ == "__main__":
    main()