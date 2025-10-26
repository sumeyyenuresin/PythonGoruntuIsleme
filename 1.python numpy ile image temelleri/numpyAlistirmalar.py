import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

print("NumPy ve Image Temelleri Ödev Çözümleri")
print("="*50)

# 1. NumPy modülünü içe aktarma
print("\n1. NumPy modülü içe aktarıldı")
print("→ import numpy as np")

# 2. 5x5 boyutunda birim matris (1'lerden oluşan dizi) oluşturma
print("\n2. 5x5 boyutunda birim matris oluşturma:")
ones_matrix = np.ones((5,5))
print("→ np.ones((5,5))")
print(ones_matrix)

# 3. Diziyi 10 ile çarparak ölçekleme işlemi
print("\n3. Diziyi 10 ile çarparak ölçekleme:")
scaled_matrix = ones_matrix * 10
print("→ arr * 10")
print(scaled_matrix)

# 4. Rastgele sayılarla 5x5 boyutunda bir dizi oluşturma
print("\n4. Rastgele sayılarla 5x5 dizi oluşturma:")
np.random.seed(101)
random_array = np.random.randint(0, 100, size=(5,5))
print("→ np.random.seed(101)")
print("→ np.random.randint(0, 100, size=(5,5))")
print(random_array)

# 5. Dizinin maksimum ve minimum değerlerini bulma
print("\n5. Dizinin maksimum ve minimum değerleri:")
print(f"→ arr.max(): {random_array.max()}")
print(f"→ arr.min(): {random_array.min()}")

# 6. Matplotlib ve PIL modüllerini içe aktarma
print("\n6. Matplotlib ve PIL modülleri içe aktarıldı")
print("→ import matplotlib.pyplot as plt")
print("→ from PIL import Image")

# 7. Bir görüntü dosyası açma (örnek için test görüntüsü oluşturalım)
print("\n7. Görüntü dosyası açma:")
print("→ Image.open('elma.jpg')")

# Test için örnek bir görüntü oluşturalım
test_image = np.random.randint(0, 255, size=(100, 100, 3), dtype=np.uint8)

# Eğer elma.jpg dosyası varsa onu kullan, yoksa test görüntüsünü kullan
try:
    pic = Image.open('elma.jpg')
    print("elma.jpg dosyası başarıyla açıldı")
except FileNotFoundError:
    print("elma.jpg dosyası bulunamadı, test görüntüsü kullanılıyor")
    pic = Image.fromarray(test_image)

# 8. Görüntüyü NumPy dizisine dönüştürme
print("\n8. Görüntüyü NumPy dizisine dönüştürme:")
arr = np.asarray(pic)
print("→ np.asarray(pic)")
print(f"Dizi tipi: {type(arr)}")

# 9. Görüntünün boyutunu öğrenme
print("\n9. Görüntünün boyutu:")
print(f"→ arr.shape: {arr.shape}")

# 10. Görüntüyü matplotlib ile gösterme
print("\n10. Görüntüyü matplotlib ile gösterme:")
print("→ plt.imshow(arr)")
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(arr)
plt.title('Orijinal Görüntü')
plt.axis('off')

# 11. Görüntü dizisini kopyalama
print("\n11. Görüntü dizisini kopyalama:")
mycopy = arr.copy()
print("→ mycopy = arr.copy()")

# 12. Renk kanallarıyla oynama (R ve G kanallarını sıfırlama)
print("\n12. Renk kanallarıyla oynama:")
print("→ mycopy[:,:,0] = 0  # Kırmızı kanalı sıfırla")
print("→ mycopy[:,:,1] = 0  # Yeşil kanalı sıfırla")

# Kırmızı kanalı sıfırla
mycopy[:,:,0] = 0
# Yeşil kanalı sıfırla  
mycopy[:,:,1] = 0

# 13. Sadece mavi kanalın kalmasıyla yeni görüntüyü gösterme
print("\n13. Sadece mavi kanal ile görüntü:")
print("→ plt.imshow(mycopy)")

plt.subplot(1, 3, 2)
plt.imshow(mycopy)
plt.title('Sadece Mavi Kanal')
plt.axis('off')

# Bonus: Diğer kanal kombinasyonları
print("\nBonus: Diğer kanal kombinasyonları")

# Sadece kırmızı kanal
red_only = arr.copy()
red_only[:,:,1] = 0  # Yeşil kanalı sıfırla
red_only[:,:,2] = 0  # Mavi kanalı sıfırla

plt.subplot(1, 3, 3)
plt.imshow(red_only)
plt.title('Sadece Kırmızı Kanal')
plt.axis('off')

plt.tight_layout()
plt.show()

# Ek örnekler ve alıştırmalar
print("\n" + "="*50)
print("EK ALIŞTIRMALAR")
print("="*50)

# Array işlemleri
print("\nArray İşlemleri:")
arr1 = np.array([1, 2, 3, 4, 5])
arr2 = np.array([6, 7, 8, 9, 10])
print(f"arr1: {arr1}")
print(f"arr2: {arr2}")
print(f"Toplama: {arr1 + arr2}")
print(f"Çarpma: {arr1 * arr2}")
print(f"Ortalama: {np.mean(arr1)}")

# Matris işlemleri
print("\nMatris İşlemleri:")
matrix_a = np.random.randint(1, 10, size=(3, 3))
matrix_b = np.random.randint(1, 10, size=(3, 3))
print(f"Matris A:\n{matrix_a}")
print(f"Matris B:\n{matrix_b}")
print(f"Matris çarpımı:\n{np.dot(matrix_a, matrix_b)}")

# İndeksleme ve dilimleme
print("\nİndeksleme ve Dilimleme:")
big_array = np.random.randint(0, 100, size=(10, 10))
print(f"10x10 rastgele dizi oluşturuldu")
print(f"İlk satır: {big_array[0]}")
print(f"Son sütun: {big_array[:, -1]}")
print(f"Ortadaki 4x4 bölge:\n{big_array[3:7, 3:7]}")

print("\nÖdev çözümleri tamamlandı!")
