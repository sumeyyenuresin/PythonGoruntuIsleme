import numpy as np
import cv2
import matplotlib.pyplot as plt
# %matplotlib inline  (Jupyter komutu; .py dosyasında çalışmaz)

# 1. Çizim için bir tuval (boş görüntü) oluşturma
# 500x500 boyutunda, 3 kanallı (renkli) ve beyaz renkli (255) bir NumPy dizisi oluştur.
# OpenCV BGR kullandığı için (255, 255, 255) beyazdır.
img = np.full(shape=(500, 500, 3), fill_value=255, dtype=np.uint8)


# --- ÇOKGEN (POLYGON) ÇİZDİRME ---

# 2. Çokgen Köşe Noktalarını Tanımlama (Bir Üçgen)
# Çokgen, NumPy dizisi şeklinde köşe koordinatları (x, y) olarak tanımlanır.
# Köşe noktaları: (50, 450), (250, 150), (450, 450)
noktalar = np.array([[50, 450], [250, 150], [450, 450]], np.int32)
# Köşeleri polylines veya fillPoly'ye vermek için şekli (N, 1, 2) olmalıdır.
pts = noktalar.reshape((-1, 1, 2))

# 3. Dolu Çokgen (Üçgen) Çizdirme
# Üçgenin içini mavi (BGR: 255, 0, 0) renkle doldur.
mavi = (255, 0, 0) 
cv2.fillPoly(img, [pts], color=mavi)


# 4. Çokgenin Çevresini Çizdirme (İsteğe bağlı: Farklı renkte kenarlık)
# Siyah kenarlık (BGR: 0, 0, 0) ve 3 kalınlık. True, şeklin kapalı olduğunu belirtir.
siyah = (0, 0, 0)
cv2.polylines(img, [pts], isClosed=True, color=siyah, thickness=3)


# --- METİN (TEXT) ÇİZDİRME ---

# 5. Metin Çizdirme
yazi = "OpenCV - Polygon ve Text"
# Başlangıç koordinatı (sol alt köşe)
koordinat = (50, 50) 
# Yazı Tipi
font = cv2.FONT_HERSHEY_SIMPLEX 
# Font Boyutu
scale = 1.0 
# Renk (Yeşil: BGR 0, 255, 0)
renk = (0, 128, 0) 
# Kalınlık
kalinlik = 2

cv2.putText(img, 
            yazi, 
            koordinat, 
            font, 
            scale, 
            renk, 
            kalinlik, 
            cv2.LINE_AA) # LINE_AA (Anti-aliasing) ile daha pürüzsüz yazı


# --- SONUÇLARI GÖSTERME ---

# OpenCV BGR kullandığı için, Matplotlib'de doğru göstermek için RGB'ye çevir.
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(6, 6))
plt.imshow(img_rgb)
plt.title("OpenCV Text ve Polygon Çizimi")
plt.axis('off')
plt.show()

# İsteğe bağlı: OpenCV penceresinde gösterme (Jupyter/Colab ortamında çalışmayabilir)
# cv2.imshow('Cizim', img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()