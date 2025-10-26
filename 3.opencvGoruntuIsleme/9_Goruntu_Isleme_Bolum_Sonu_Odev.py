"""
9. Görüntü İşleme Bölüm Sonu Ödev
OpenCV ile kapsamlı görüntü işleme projesi
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def odev_1_renk_filtreleme():
    """
    ÖDEV 1: Renk Bazlı Nesne Tespiti
    
    Görev: Bir görüntüde belirli renkdeki nesneleri tespit edin ve işaretleyin.
    - HSV renk uzayını kullanın
    - Morfolojik işlemlerle gürültü temizleyin  
    - Tespit edilen nesneleri çerçeve içine alın
    """
    print("=== ÖDEV 1: Renk Bazlı Nesne Tespiti ===")
    
    # Örnek görüntü oluştur (Kendi görüntünüzü kullanabilirsiniz)
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    
    # Farklı renkli nesneler yerleştir
    cv2.rectangle(img, (50, 50), (120, 120), (0, 0, 255), -1)    # Kırmızı kare
    cv2.circle(img, (200, 100), 40, (0, 255, 0), -1)            # Yeşil daire
    cv2.rectangle(img, (280, 150), (350, 220), (255, 0, 0), -1) # Mavi kare
    cv2.circle(img, (100, 200), 30, (0, 255, 255), -1)         # Sarı daire
    
    # Gürültü ekle
    noise = np.random.normal(0, 10, img.shape)
    img_noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    print("Göreviniz:")
    print("1. HSV renk uzayına dönüştürün")
    print("2. Kırmızı nesneleri tespit edin")
    print("3. Morfolojik işlemlerle temizleyin")
    print("4. Contour bulun ve çerçeve çizin")
    
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(img_noisy, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü (Gürültülü)')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.text(0.5, 0.5, 'Sizin Çözümünüz\\nBurada Olacak', 
             ha='center', va='center', transform=plt.gca().transAxes, fontsize=14)
    plt.title('Renk Maskesi')
    plt.axis('off')
    
    plt.subplot(1, 3, 3) 
    plt.text(0.5, 0.5, 'Tespit Edilen\\nNesneler', 
             ha='center', va='center', transform=plt.gca().transAxes, fontsize=14)
    plt.title('Son Sonuç')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return img_noisy

def odev_2_kenar_tespiti():
    """
    ÖDEV 2: Gelişmiş Kenar Tespiti
    
    Görev: Bir görüntüde kenarları tespit edin ve farklı yöntemleri karşılaştırın.
    - Sobel, Laplacian ve Canny kullanın
    - Parametre optimizasyonu yapın
    - En iyi sonucu veren yöntemi belirleyin
    """
    print("\\n=== ÖDEV 2: Gelişmiş Kenar Tespiti ===")
    
    # Test görüntüsü oluştur
    img = np.zeros((300, 400), dtype=np.uint8)
    
    # Farklı şekiller
    cv2.rectangle(img, (50, 50), (150, 150), 180, -1)
    cv2.circle(img, (300, 100), 60, 120, -1)
    cv2.ellipse(img, (200, 220), (80, 40), 45, 0, 360, 200, -1)
    
    # Çizgiler
    cv2.line(img, (20, 250), (380, 280), 100, 3)
    
    print("Göreviniz:")
    print("1. Sobel X ve Y gradyanlarını hesaplayın")
    print("2. Laplacian operatörü uygulayın") 
    print("3. Canny kenar tespiti yapın")
    print("4. Sonuçları karşılaştırın ve en iyisini seçin")
    
    plt.figure(figsize=(8, 6))
    plt.imshow(img, cmap='gray')
    plt.title('Kenar Tespiti İçin Test Görüntüsü')
    plt.axis('off')
    plt.show()
    
    return img

def odev_3_goruntu_iyilestirme():
    """
    ÖDEV 3: Görüntü İyileştirme Pipeline
    
    Görev: Kalitesi düşük bir görüntüyü iyileştirin.
    - Gürültü azaltma
    - Kontrast artırma  
    - Keskinlik artırma
    - Histogram eşitleme
    """
    print("\\n=== ÖDEV 3: Görüntü İyileştirme Pipeline ===")
    
    # Düşük kaliteli görüntü simüle et
    img = np.zeros((250, 350, 3), dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (200, 200), (100, 120, 140), -1)
    cv2.circle(img, (250, 150), 70, (80, 100, 120), -1)
    
    # Gürültü ekle
    noise = np.random.normal(0, 25, img.shape)
    noisy_img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Bulanıklaştır (düşük kalite için)
    blurred = cv2.GaussianBlur(noisy_img, (3, 3), 0)
    
    # Kontrast azalt
    low_contrast = cv2.convertScaleAbs(blurred, alpha=0.7, beta=20)
    
    print("Göreviniz:")
    print("1. Gürültüyü azaltın (bilateral filter)")
    print("2. Kontrastı artırın (CLAHE)")
    print("3. Keskinlik artırın (unsharp masking)")
    print("4. Sonucu orijinalle karşılaştırın")
    
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(low_contrast, cv2.COLOR_BGR2RGB))
    plt.title('Düşük Kaliteli Görüntü')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.text(0.5, 0.5, 'İyileştirme\\nSüreci', 
             ha='center', va='center', transform=plt.gca().transAxes, fontsize=14)
    plt.title('İşlem Adımları')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.text(0.5, 0.5, 'İyileştirilmiş\\nGörüntü', 
             ha='center', va='center', transform=plt.gca().transAxes, fontsize=14)
    plt.title('Son Sonuç')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return low_contrast

def odev_4_morfolojik_analiz():
    """
    ÖDEV 4: Morfolojik İşlemlerle Şekil Analizi
    
    Görev: Binary görüntüde şekilleri analiz edin.
    - Şekilleri temizleyin
    - Ayrı nesneleri sayın
    - Alan ve çevre hesaplayın
    """
    print("\\n=== ÖDEV 4: Morfolojik Şekil Analizi ===")
    
    # Karmaşık binary görüntü oluştur
    img = np.zeros((300, 400), dtype=np.uint8)
    
    # Ana şekiller
    cv2.rectangle(img, (50, 50), (120, 120), 255, -1)
    cv2.circle(img, (200, 100), 40, 255, -1)
    cv2.ellipse(img, (320, 80), (30, 50), 0, 0, 360, 255, -1)
    
    cv2.rectangle(img, (80, 180), (140, 240), 255, -1)
    cv2.circle(img, (250, 200), 35, 255, -1)
    
    # Gürültü ekle (küçük noktalar)
    for i in range(20):
        x, y = np.random.randint(0, 400), np.random.randint(0, 300)
        cv2.circle(img, (x, y), 3, 255, -1)
    
    # Bağlantı çizgileri
    cv2.line(img, (120, 85), (160, 85), 255, 5)
    cv2.line(img, (200, 140), (200, 165), 255, 5)
    
    print("Göreviniz:")
    print("1. Gürültüyü temizleyin (opening)")
    print("2. Kopuk bağlantıları onarın (closing)")
    print("3. Ayrı şekilleri sayın (connected components)")
    print("4. Her şeklin alanını ve çevresini hesaplayın")
    
    plt.figure(figsize=(8, 6))
    plt.imshow(img, cmap='gray')
    plt.title('Morfolojik Analiz İçin Binary Görüntü')
    plt.axis('off')
    plt.show()
    
    return img

def bonus_odev_panorama():
    """
    BONUS ÖDEV: Mini Panorama Oluşturma
    
    Görev: İki görüntüyü birleştirerek basit bir panorama oluşturun.
    - Feature matching (isteğe bağlı)
    - Manuel alignment
    - Blending
    """
    print("\\n=== BONUS ÖDEV: Mini Panorama ===")
    
    # İki farklı görüntü oluştur (yan yana çekilmiş gibi)
    img1 = np.zeros((200, 300, 3), dtype=np.uint8)
    img2 = np.zeros((200, 300, 3), dtype=np.uint8)
    
    # İlk görüntü - sol taraf
    cv2.rectangle(img1, (50, 50), (150, 150), (100, 100, 255), -1)
    cv2.circle(img1, (200, 100), 50, (100, 255, 100), -1)
    cv2.rectangle(img1, (200, 120), (280, 170), (255, 100, 100), -1)
    
    # İkinci görüntü - sağ taraf (overlap ile)
    cv2.circle(img2, (100, 100), 50, (100, 255, 100), -1)  # Ortak alan
    cv2.rectangle(img2, (80, 120), (160, 170), (255, 100, 100), -1)  # Ortak alan
    cv2.ellipse(img2, (220, 80), (40, 60), 0, 0, 360, (255, 255, 100), -1)
    
    print("Göreviniz:")
    print("1. Ortak alanları tespit edin")
    print("2. Görüntüleri hizalayın")
    print("3. Seamless blending yapın")
    print("4. Panorama görüntüsü oluşturun")
    
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
    plt.title('Sol Görüntü')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
    plt.title('Sağ Görüntü')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.text(0.5, 0.5, 'Panorama\\nSonucu', 
             ha='center', va='center', transform=plt.gca().transAxes, fontsize=14)
    plt.title('Birleştirilmiş Panorama')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return img1, img2

def main():
    """
    Tüm ödevleri listele ve örnek verileri göster
    """
    print("=== OpenCV Görüntü İşleme Bölüm Sonu Ödevleri ===\\n")
    
    print("Bu ödevleri tamamlayarak OpenCV becerilerinizi test edebilirsiniz.")
    print("Her ödevin çözümü ayrı bir dosyada (10_Cozumler.py) bulunmaktadır.\\n")
    
    # Ödevleri sırayla göster
    img1 = odev_1_renk_filtreleme()
    img2 = odev_2_kenar_tespiti()
    img3 = odev_3_goruntu_iyilestirme()
    img4 = odev_4_morfolojik_analiz()
    img5, img6 = bonus_odev_panorama()
    
    print("\\n=== Ödevler Hazır! Çözümler için 10_Cozumler.py dosyasına bakın ===")
    
    return img1, img2, img3, img4, img5, img6

if __name__ == "__main__":
    main()