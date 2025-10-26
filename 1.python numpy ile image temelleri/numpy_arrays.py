"""
NumPy Arrays - NumPy Dizi İşlemleri ve Temel Kavramlar
Bu dosya NumPy dizilerinin temel özelliklerini ve kullanımını gösterir
"""

import numpy as np
import matplotlib.pyplot as plt

def numpy_temel_kavramlar():
    """NumPy'ın temel kavramlarını öğrenme"""
    print("=== NumPy Temel Kavramları ===\n")
    
    # 1. Dizi oluşturma yöntemleri
    print("1. Dizi Oluşturma Yöntemleri:")
    
    # Liste den dizi oluşturma
    liste = [1, 2, 3, 4, 5]
    dizi1 = np.array(liste)
    print(f"Liste den: {dizi1}")
    print(f"Veri tipi: {dizi1.dtype}")
    print(f"Şekil: {dizi1.shape}")
    print(f"Boyut: {dizi1.ndim}")
    print(f"Eleman sayısı: {dizi1.size}")
    print()
    
    # 2D dizi
    liste_2d = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    dizi2d = np.array(liste_2d)
    print(f"2D dizi:\n{dizi2d}")
    print(f"Şekil: {dizi2d.shape}")
    print(f"Boyut: {dizi2d.ndim}")
    print()
    
    # Özel diziler
    sifirlar = np.zeros((3, 4))
    birler = np.ones((2, 3))
    birim_matris = np.eye(3)
    aralik = np.arange(0, 10, 2)
    linspace = np.linspace(0, 1, 5)
    
    print("Özel Diziler:")
    print(f"Sıfırlar (3x4):\n{sifirlar}")
    print(f"Birler (2x3):\n{birler}")
    print(f"Birim matris (3x3):\n{birim_matris}")
    print(f"Aralık (0-10, adım 2): {aralik}")
    print(f"Linspace (0-1, 5 eleman): {linspace}")
    print()

def dizi_indeksleme_ve_dilimleme():
    """Dizi indeksleme ve dilimleme işlemleri"""
    print("2. Dizi İndeksleme ve Dilimleme:")
    
    # 1D dizi
    dizi = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90])
    print(f"Orijinal dizi: {dizi}")
    print(f"İlk eleman: {dizi[0]}")
    print(f"Son eleman: {dizi[-1]}")
    print(f"İlk 3 eleman: {dizi[:3]}")
    print(f"Son 3 eleman: {dizi[-3:]}")
    print(f"Çift indeksler: {dizi[::2]}")
    print()
    
    # 2D dizi indeksleme
    matris = np.array([[1, 2, 3, 4],
                       [5, 6, 7, 8],
                       [9, 10, 11, 12]])
    
    print(f"2D Matris:\n{matris}")
    print(f"1. satır: {matris[0]}")
    print(f"1. sütun: {matris[:, 0]}")
    print(f"2x2 alt matris:\n{matris[1:3, 1:3]}")
    print(f"Köşe elemanları: {matris[[0, 0, 2, 2], [0, 3, 0, 3]]}")
    print()

def dizi_matematiksel_islemleri():
    """Dizilerle matematiksel işlemler"""
    print("3. Matematiksel İşlemler:")
    
    # Temel işlemler
    a = np.array([1, 2, 3, 4, 5])
    b = np.array([10, 20, 30, 40, 50])
    
    print(f"a = {a}")
    print(f"b = {b}")
    print(f"a + b = {a + b}")
    print(f"a * b = {a * b}")
    print(f"a ** 2 = {a ** 2}")
    print(f"np.sqrt(b) = {np.sqrt(b)}")
    print()
    
    # İstatistiksel işlemler
    rastgele_dizi = np.random.randint(1, 101, 20)
    print(f"Rastgele dizi (20 eleman): {rastgele_dizi}")
    print(f"Toplam: {np.sum(rastgele_dizi)}")
    print(f"Ortalama: {np.mean(rastgele_dizi):.2f}")
    print(f"Medyan: {np.median(rastgele_dizi):.2f}")
    print(f"Standart sapma: {np.std(rastgele_dizi):.2f}")
    print(f"Minimum: {np.min(rastgele_dizi)}")
    print(f"Maksimum: {np.max(rastgele_dizi)}")
    print(f"Minimum indeks: {np.argmin(rastgele_dizi)}")
    print(f"Maksimum indeks: {np.argmax(rastgele_dizi)}")
    print()

def dizi_sekil_degistirme():
    """Dizi şekil değiştirme işlemleri"""
    print("4. Şekil Değiştirme İşlemleri:")
    
    # Reshape işlemleri
    dizi = np.arange(12)
    print(f"Orijinal dizi: {dizi}")
    print(f"Şekil: {dizi.shape}")
    
    # Farklı şekillere dönüştürme
    dizi_2x6 = dizi.reshape(2, 6)
    dizi_3x4 = dizi.reshape(3, 4)
    dizi_2x2x3 = dizi.reshape(2, 2, 3)
    
    print(f"\n2x6 şekli:\n{dizi_2x6}")
    print(f"\n3x4 şekli:\n{dizi_3x4}")
    print(f"\n2x2x3 şekli:\n{dizi_2x2x3}")
    
    # Flatten ve ravel
    duzlestir1 = dizi_3x4.flatten()
    duzlestir2 = dizi_3x4.ravel()
    
    print(f"\nFlatten: {duzlestir1}")
    print(f"Ravel: {duzlestir2}")
    
    # Transpose
    print(f"\n3x4 matris:\n{dizi_3x4}")
    print(f"Transpose (4x3):\n{dizi_3x4.T}")
    print()

def dizi_birlestirme_ve_ayirma():
    """Dizi birleştirme ve ayırma işlemleri"""
    print("5. Dizi Birleştirme ve Ayırma:")
    
    # Birleştirme işlemleri
    dizi1 = np.array([1, 2, 3])
    dizi2 = np.array([4, 5, 6])
    dizi3 = np.array([7, 8, 9])
    
    # Concatenate
    birlesmis = np.concatenate([dizi1, dizi2, dizi3])
    print(f"Concatenate: {birlesmis}")
    
    # Stack işlemleri
    yatay_stack = np.hstack([dizi1, dizi2])
    dikey_stack = np.vstack([dizi1, dizi2, dizi3])
    
    print(f"Horizontal stack: {yatay_stack}")
    print(f"Vertical stack:\n{dikey_stack}")
    
    # 2D dizilerle birleştirme
    matris1 = np.array([[1, 2], [3, 4]])
    matris2 = np.array([[5, 6], [7, 8]])
    
    yatay_birlestir = np.hstack([matris1, matris2])
    dikey_birlestir = np.vstack([matris1, matris2])
    
    print(f"\nMatris 1:\n{matris1}")
    print(f"Matris 2:\n{matris2}")
    print(f"Yatay birleştirme:\n{yatay_birlestir}")
    print(f"Dikey birleştirme:\n{dikey_birlestir}")
    
    # Ayırma işlemleri
    print("\nAyırma İşlemleri:")
    ayrilmis = np.split(birlesmis, 3)
    print(f"3 parçaya ayırma: {ayrilmis}")
    print()

def mantiksal_islemler():
    """Mantıksal işlemler ve boolean indeksleme"""
    print("6. Mantıksal İşlemler:")
    
    dizi = np.array([1, 5, 10, 15, 20, 25, 30])
    print(f"Orijinal dizi: {dizi}")
    
    # Mantıksal karşılaştırmalar
    print(f"5'ten büyük: {dizi > 5}")
    print(f"20'den küçük: {dizi < 20}")
    print(f"10'a eşit: {dizi == 10}")
    
    # Boolean indeksleme
    buyuk_elemanlar = dizi[dizi > 15]
    print(f"15'ten büyük elemanlar: {buyuk_elemanlar}")
    
    # Çoklu koşullar
    orta_elemanlar = dizi[(dizi >= 10) & (dizi <= 20)]
    print(f"10-20 arası elemanlar: {orta_elemanlar}")
    
    # Where fonksiyonu
    yeni_dizi = np.where(dizi > 15, dizi, 0)
    print(f"15'ten büyük olanlar aynı, diğerleri 0: {yeni_dizi}")
    print()

def gorsel_ornekler():
    """Görsel örneklerle NumPy dizileri"""
    print("7. Görsel Örnekler:")
    
    # Sinüs dalgası
    x = np.linspace(0, 4*np.pi, 100)
    y1 = np.sin(x)
    y2 = np.cos(x)
    y3 = np.sin(x) * np.cos(x)
    
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(x, y1, 'b-', label='sin(x)')
    plt.plot(x, y2, 'r-', label='cos(x)')
    plt.plot(x, y3, 'g-', label='sin(x)*cos(x)')
    plt.title('Trigonometrik Fonksiyonlar')
    plt.legend()
    plt.grid(True)
    
    # 2D görselleştirme
    x_grid = np.linspace(-2, 2, 100)
    y_grid = np.linspace(-2, 2, 100)
    X, Y = np.meshgrid(x_grid, y_grid)
    Z = np.sin(X) * np.cos(Y)
    
    plt.subplot(2, 2, 2)
    plt.contourf(X, Y, Z, levels=20, cmap='viridis')
    plt.colorbar()
    plt.title('2D Sinüs-Kosinüs Fonksiyonu')
    
    # Histogram
    rastgele_sayilar = np.random.normal(0, 1, 1000)
    plt.subplot(2, 2, 3)
    plt.hist(rastgele_sayilar, bins=30, alpha=0.7, edgecolor='black')
    plt.title('Normal Dağılım Histogramı')
    plt.xlabel('Değer')
    plt.ylabel('Frekans')
    
    # Scatter plot
    n = 100
    x_scatter = np.random.randn(n)
    y_scatter = 2 * x_scatter + np.random.randn(n) * 0.5
    
    plt.subplot(2, 2, 4)
    plt.scatter(x_scatter, y_scatter, alpha=0.6)
    plt.title('Rastgele Dağılım')
    plt.xlabel('X')
    plt.ylabel('Y')
    
    plt.tight_layout()
    plt.show()

def numpy_performans_ornekleri():
    """NumPy performans örnekleri"""
    print("8. NumPy Performans Örnekleri:")
    
    import time
    
    # Büyük dizilerle işlemler
    n = 1000000
    python_liste = list(range(n))
    numpy_dizi = np.arange(n)
    
    # Python liste ile işlem
    start_time = time.time()
    python_sonuc = [x * 2 for x in python_liste]
    python_sure = time.time() - start_time
    
    # NumPy ile işlem
    start_time = time.time()
    numpy_sonuc = numpy_dizi * 2
    numpy_sure = time.time() - start_time
    
    print(f"Python liste işlem süresi: {python_sure:.4f} saniye")
    print(f"NumPy dizi işlem süresi: {numpy_sure:.4f} saniye")
    print(f"NumPy hızlanma faktörü: {python_sure/numpy_sure:.1f}x")
    
    # Bellek kullanımı
    import sys
    python_bellek = sys.getsizeof(python_liste)
    numpy_bellek = numpy_dizi.nbytes
    
    print(f"Python liste bellek kullanımı: {python_bellek:,} byte")
    print(f"NumPy dizi bellek kullanımı: {numpy_bellek:,} byte")
    print(f"Bellek tasarrufu: {python_bellek/numpy_bellek:.1f}x")
    print()

def numpy_ileri_konular():
    """NumPy'ın daha ileri konuları"""
    print("9. İleri NumPy Konuları:")
    
    # Broadcasting
    print("Broadcasting:")
    a = np.array([[1], [2], [3]])  # 3x1
    b = np.array([10, 20, 30])     # 1x3
    c = a + b  # Broadcasting ile 3x3 olur
    
    print(f"a (3x1):\n{a}")
    print(f"b (1x3): {b}")
    print(f"a + b (broadcasting):\n{c}")
    print()
    
    # Fancy indexing
    print("Fancy Indexing:")
    dizi = np.array([10, 20, 30, 40, 50])
    indeksler = [0, 2, 4]
    secilmis = dizi[indeksler]
    print(f"Dizi: {dizi}")
    print(f"İndeksler {indeksler}: {secilmis}")
    
    # 2D fancy indexing
    matris = np.random.randint(1, 10, (4, 4))
    print(f"\nMatris:\n{matris}")
    secili_elemanlar = matris[[0, 2], [1, 3]]
    print(f"(0,1) ve (2,3) elemanları: {secili_elemanlar}")
    print()
    
    # Einsum (Einstein summation)
    print("Einsum Örnekleri:")
    A = np.random.randint(1, 5, (3, 4))
    B = np.random.randint(1, 5, (4, 2))
    
    # Matris çarpımı
    C1 = np.dot(A, B)
    C2 = np.einsum('ij,jk->ik', A, B)
    
    print(f"Matris çarpımı eşitliği: {np.allclose(C1, C2)}")
    
    # Trace (köşegen toplamı)
    kare_matris = np.random.randint(1, 10, (3, 3))
    trace1 = np.trace(kare_matris)
    trace2 = np.einsum('ii->', kare_matris)
    
    print(f"Trace eşitliği: {trace1 == trace2}")
    print()

if __name__ == "__main__":
    print("NumPy Dizileri - Kapsamlı Rehber")
    print("=" * 50)
    
    # Tüm örnekleri çalıştır
    numpy_temel_kavramlar()
    dizi_indeksleme_ve_dilimleme()
    dizi_matematiksel_islemleri()
    dizi_sekil_degistirme()
    dizi_birlestirme_ve_ayirma()
    mantiksal_islemler()
    gorsel_ornekler()
    numpy_performans_ornekleri()
    numpy_ileri_konular()
    
    print("NumPy dizileri rehberi tamamlandı!")
