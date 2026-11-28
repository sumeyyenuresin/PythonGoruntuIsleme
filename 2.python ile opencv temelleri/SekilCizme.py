import numpy as np
import cv2
import matplotlib.pyplot as plt
# %matplotlib inline  (Jupyter komutu; .py dosyasında çalışmaz)

img = cv2.imread('kopek.jpg')
plt.imshow(img)

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
plt.imshow(img_rgb)

#resim kopyalama
new_img = img_rgb.copy()

#resmin ters döndürülmesi
flipped_img = cv2.flip(new_img, -0)
plt.imshow(flipped_img)

#kare çizilmesi
cv2.rectangle(img_rgb, pt1=(600,0), pt2=(1100,400), color=(255,0,0), thickness=5)
plt.imshow(img_rgb)

noktalar = np.array ([[600,400], [850,0],[1100,400]])
noktalar
np.array ([[ 600, 400],
       [ 850,   0],
       [1100, 400]])
noktalar.shape
(3,2)

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
cv2.polylines(img_rgb, [noktalar], isClosed=True, color=(0,255,0), thickness=5)
plt.imshow(img_rgb)

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
cv2.fillPoly(img_rgb, [noktalar], color=(0,0,255))
plt.imshow(img_rgb)


# --- MOUSE ETKİLEŞİMİ İLE DAİRE ÇİZİMİ ---

# Kütüphanelerin içeri aktarılması
import cv2
import numpy as np

# Daire oluşturan fonksiyon
def daire_olustur(event, x, y, flags, param):
    """
    Mouse callback fonksiyonu - mouse click olayında daire çizer
    """
    global img_mouse
    
    # Sol mouse tuşuna tıklandığında daire çiz
    if event == cv2.EVENT_LBUTTONDOWN:
        # Tıklanan noktaya mavi daire çiz (radius=50)
        cv2.circle(img_mouse, (x, y), 50, (255, 0, 0), -1)  # -1 = dolu daire

# Mouse etkileşimi için ana fonksiyon
def mouse_etkilesimi():
    global img_mouse
    
    # Resimi okuma, eğer yoksa boş bir canvas oluştur
    try:
        img_mouse = cv2.imread('kopek.jpg')
        if img_mouse is None:
            # Eğer resim yoksa boş bir canvas oluştur
            img_mouse = np.zeros((512, 512, 3), np.uint8)
            img_mouse.fill(255)  # Beyaz arka plan
    except:
        # Hata durumunda boş canvas oluştur
        img_mouse = np.zeros((512, 512, 3), np.uint8) 
        img_mouse.fill(255)  # Beyaz arka plan
    
    # Resimi okuma, ekrana isim verme, mouse hareketini çağırma
    cv2.namedWindow('kopek resmi')
    cv2.setMouseCallback('kopek resmi', daire_olustur)
    
    # Resmin görüntüleme işlemi
    while True:
        cv2.imshow('kopek resmi', img_mouse)
        
        # 'q' tuşuna basıldığında çık
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Pencereleri kapat
    cv2.destroyAllWindows()

# Mouse etkileşimini başlat (bu satırı çalıştırmak için yorum satırını kaldırın)
# mouse_etkilesimi()

print("Mouse etkileşimi kodu eklendi!")
print("mouse_etkilesimi() fonksiyonunu çağırarak mouse ile daire çizmeyi başlatabilirsiniz.")
print("Sol mouse tuşu ile tıklayarak mavi daireler çizebilirsiniz.")
print("'q' tuşu ile çıkış yapabilirsiniz.")