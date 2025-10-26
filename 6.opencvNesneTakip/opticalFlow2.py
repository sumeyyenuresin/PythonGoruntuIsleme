import cv2
import numpy as np

# Kamerayı başlat
cap = cv2.VideoCapture(0)

# İlk kareyi al
ret, frame1 = cap.read()
if not ret:
    print("Kamera açılamadı.")
    cap.release()
    exit()

# İlk kareyi griye dönüştür
prvsImg = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)

# HSV maske oluştur (renkli flow gösterimi için)
hsv_mask = np.zeros_like(frame1)
hsv_mask[:, :, 1] = 255  # saturation (renk doygunluğu)

while True:
    # Yeni kareyi oku
    ret, frame2 = cap.read()
    if not ret:
        break

    # Griye dönüştür
    nextImg = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    # Farneback Optical Flow hesapla
    flow = cv2.calcOpticalFlowFarneback(
        prvsImg, nextImg, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )

    # Flow’un büyüklük (magnitude) ve yön (angle) bileşenlerini bul
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

    # Renkli gösterim için hue değerini açıya göre ayarla
    hsv_mask[:, :, 0] = ang * 180 / np.pi / 2
    # Value (parlaklık) değerini hareket miktarına göre ayarla
    hsv_mask[:, :, 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)

    # HSV'yi BGR'ye çevir
    rgb_flow = cv2.cvtColor(hsv_mask, cv2.COLOR_HSV2BGR)

    # Sonucu göster
    cv2.imshow('Dense Optical Flow (Farneback)', rgb_flow)

    # Bir sonraki frame'e geç
    prvsImg = nextImg

    # Çıkış tuşu
    if cv2.waitKey(1) & 0xFF == 27:  # ESC tuşu
        break

# Kaynakları serbest bırak
cap.release()
cv2.destroyAllWindows()
