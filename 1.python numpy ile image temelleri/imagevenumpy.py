"""
Görüntü ve NumPy - NumPy ile Görüntü İşleme Temelleri
Bu dosya NumPy dizileri ve görüntüler arasındaki ilişkiyi gösterir
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt

def numpy_goruntu_temelleri():
    """NumPy ile görüntü temellerini öğrenme"""
    print("=== NumPy ile Görüntü Temelleri ===\n")
    
    # 1. Boş görüntü oluşturma
    print("1. Boş Görüntü Oluşturma:")
    
    # Siyah görüntü (tüm piksel değerleri 0)
    siyah_goruntu = np.zeros((300, 300, 3), dtype=np.uint8)
    print(f"Siyah görüntü şekli: {siyah_goruntu.shape}")
    print(f"Siyah görüntü veri tipi: {siyah_goruntu.dtype}")
    
    # Beyaz görüntü (tüm piksel değerleri 255)
    beyaz_goruntu = np.ones((300, 300, 3), dtype=np.uint8) * 255
    print(f"Beyaz görüntü maksimum değer: {np.max(beyaz_goruntu)}")
    
    # Renkli görüntü
    kirmizi_goruntu = np.zeros((300, 300, 3), dtype=np.uint8)
    kirmizi_goruntu[:, :, 2] = 255  # BGR formatında kırmızı kanal
    
    # 2. Görüntüleri gösterme
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(siyah_goruntu, cv2.COLOR_BGR2RGB))
    plt.title('Siyah Görüntü')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(cv2.cvtColor(beyaz_goruntu, cv2.COLOR_BGR2RGB))
    plt.title('Beyaz Görüntü')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(kirmizi_goruntu, cv2.COLOR_BGR2RGB))
    plt.title('Kırmızı Görüntü')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def piksel_manipulasyonu():
    """Piksel seviyesinde görüntü manipülasyonu"""
    print("\n2. Piksel Manipülasyonu:")
    
    # Gradient görüntü oluşturma
    goruntu = np.zeros((200, 200, 3), dtype=np.uint8)
    
    for i in range(200):
        for j in range(200):
            # Yatay gradient (soldan sağa koyudan açığa)
            goruntu[i, j, 0] = int((j / 200) * 255)  # Mavi kanal
            # Dikey gradient (yukarıdan aşağıya)
            goruntu[i, j, 1] = int((i / 200) * 255)  # Yeşil kanal
            # Çapraz gradient
            goruntu[i, j, 2] = int(((i + j) / 400) * 255)  # Kırmızı kanal
    
    print(f"Gradient görüntü oluşturuldu: {goruntu.shape}")
    
    # Belirli bir pikselin değerini değiştirme
    goruntu[100, 100] = [255, 255, 255]  # Merkeze beyaz nokta
    
    # Bir bölgeyi değiştirme
    goruntu[90:110, 90:110] = [0, 0, 255]  # Kırmızı kare
    
    plt.figure(figsize=(8, 6))
    plt.imshow(cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB))
    plt.title('Gradient Görüntü + Manipülasyon')
    plt.colorbar()
    plt.show()

def geometrik_sekillerle_goruntu():
    """Geometrik şekillerle görüntü oluşturma"""
    print("\n3. Geometrik Şekillerle Görüntü:")
    
    # Canvas oluştur
    canvas = np.zeros((400, 400, 3), dtype=np.uint8)
    
    # Daire oluşturma (NumPy ile)
    merkez_x, merkez_y = 200, 200
    yaricap = 80
    
    for i in range(400):
        for j in range(400):
            # Merkeze olan mesafe
            mesafe = np.sqrt((i - merkez_y)**2 + (j - merkez_x)**2)
            if mesafe <= yaricap:
                canvas[i, j] = [255, 100, 100]  # Açık kırmızı
    
    # Kare oluşturma
    canvas[50:150, 50:150] = [100, 255, 100]  # Yeşil kare
    
    # Çizgi oluşturma (diagonal)
    for i in range(400):
        if i < 400:
            canvas[i, i] = [100, 100, 255]  # Mavi çizgi
    
    plt.figure(figsize=(8, 8))
    plt.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    plt.title('Geometrik Şekillerle Oluşturulan Görüntü')
    plt.grid(True, alpha=0.3)
    plt.show()

def goruntu_analizi():
    """Görüntü analizi ve istatistikleri"""
    print("\n4. Görüntü Analizi:")
    
    # Rastgele görüntü oluştur
    np.random.seed(42)  # Tekrarlanabilir sonuçlar için
    rastgele_goruntu = np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)
    
    # İstatistikleri hesapla
    ortalama = np.mean(rastgele_goruntu)
    medyan = np.median(rastgele_goruntu)
    standart_sapma = np.std(rastgele_goruntu)
    minimum = np.min(rastgele_goruntu)
    maksimum = np.max(rastgele_goruntu)
    
    print(f"Görüntü İstatistikleri:")
    print(f"Ortalama: {ortalama:.2f}")
    print(f"Medyan: {medyan:.2f}")
    print(f"Standart Sapma: {standart_sapma:.2f}")
    print(f"Minimum: {minimum}")
    print(f"Maksimum: {maksimum}")
    
    # Histogram
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 4, 1)
    plt.imshow(cv2.cvtColor(rastgele_goruntu, cv2.COLOR_BGR2RGB))
    plt.title('Rastgele Görüntü')
    plt.axis('off')
    
    # Her kanal için histogram
    renkler = ['red', 'green', 'blue']
    kanal_isimleri = ['Kırmızı', 'Yeşil', 'Mavi']
    
    for i in range(3):
        plt.subplot(1, 4, i+2)
        plt.hist(rastgele_goruntu[:, :, 2-i].flatten(), bins=50, 
                color=renkler[i], alpha=0.7)
        plt.title(f'{kanal_isimleri[i]} Kanal')
        plt.xlabel('Piksel Değeri')
        plt.ylabel('Frekans')
    
    plt.tight_layout()
    plt.show()

def maskeleme_ornekleri():
    """Maskeleme örnekleri"""
    print("\n5. Maskeleme Örnekleri:")
    
    # Test görüntüsü oluştur
    goruntu = np.zeros((300, 300, 3), dtype=np.uint8)
    
    # Renkli bölgeler ekle
    goruntu[50:150, 50:150] = [255, 0, 0]    # Kırmızı
    goruntu[100:200, 100:200] = [0, 255, 0]  # Yeşil
    goruntu[150:250, 150:250] = [0, 0, 255]  # Mavi
    
    # Dairesel maske oluştur
    merkez = (150, 150)
    yaricap = 100
    y, x = np.ogrid[:300, :300]
    maske = (x - merkez[0])**2 + (y - merkez[1])**2 <= yaricap**2
    
    # Maskeyi uygula
    maskelenmis_goruntu = goruntu.copy()
    maskelenmis_goruntu[~maske] = [100, 100, 100]  # Maske dışını gri yap
    
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(maske, cmap='gray')
    plt.title('Dairesel Maske')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(maskelenmis_goruntu, cv2.COLOR_BGR2RGB))
    plt.title('Maskelenmiş Görüntü')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def numpy_ile_filtreleme():
    """NumPy ile basit filtreleme işlemleri"""
    print("\n6. NumPy ile Filtreleme:")
    
    # Gürültülü görüntü oluştur
    temiz_goruntu = np.zeros((200, 200), dtype=np.uint8)
    temiz_goruntu[75:125, 75:125] = 255  # Beyaz kare
    
    # Gürültü ekle
    gurultu = np.random.normal(0, 50, (200, 200))
    gurultulu_goruntu = np.clip(temiz_goruntu.astype(np.float64) + gurultu, 0, 255).astype(np.uint8)
    
    # Basit ortalama filtresi (3x3)
    filtreli_goruntu = np.zeros_like(gurultulu_goruntu)
    for i in range(1, 199):
        for j in range(1, 199):
            # 3x3 çevre piksellerin ortalaması
            filtreli_goruntu[i, j] = np.mean(gurultulu_goruntu[i-1:i+2, j-1:j+2])
    
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(temiz_goruntu, cmap='gray')
    plt.title('Orijinal (Temiz)')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(gurultulu_goruntu, cmap='gray')
    plt.title('Gürültülü')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(filtreli_goruntu, cmap='gray')
    plt.title('Filtrelenmiş')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def numpy_performans_testi():
    """NumPy performans testleri"""
    print("\n7. NumPy Performans Testleri:")
    
    import time
    
    # Büyük bir görüntü oluştur
    buyuk_goruntu = np.random.randint(0, 256, (1000, 1000, 3), dtype=np.uint8)
    
    # Döngü ile işlem
    start_time = time.time()
    sonuc1 = np.zeros_like(buyuk_goruntu)
    for i in range(1000):
        for j in range(1000):
            sonuc1[i, j] = buyuk_goruntu[i, j] // 2
    dongu_suresi = time.time() - start_time
    
    # NumPy vektörleştirme ile işlem
    start_time = time.time()
    sonuc2 = buyuk_goruntu // 2
    vektorlestirme_suresi = time.time() - start_time
    
    print(f"Döngü ile işlem süresi: {dongu_suresi:.4f} saniye")
    print(f"NumPy vektörleştirme süresi: {vektorlestirme_suresi:.4f} saniye")
    print(f"Hızlanma oranı: {dongu_suresi/vektorlestirme_suresi:.1f}x")
    
    # Sonuçların aynı olduğunu doğrula
    print(f"Sonuçlar aynı mı? {np.array_equal(sonuc1, sonuc2)}")

if __name__ == "__main__":
    print("NumPy ile Görüntü İşleme Temelleri")
    print("=" * 50)
    
    # Tüm örnekleri çalıştır
    numpy_goruntu_temelleri()
    piksel_manipulasyonu()
    geometrik_sekillerle_goruntu()
    goruntu_analizi()
    maskeleme_ornekleri()
    numpy_ile_filtreleme()
    numpy_performans_testi()
    
    print("\nTüm örnekler tamamlandı!")
