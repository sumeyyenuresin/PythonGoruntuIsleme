"""
Kameraya Bağlanma - OpenCV ile Web Kamerası Kullanımı
Bu dosya web kamerasını kullanarak video akışını yakalamayı gösterir
"""

import cv2
import numpy as np

def kameraya_baglan():
    """Web kamerasına bağlanma ve video akışını görüntüleme"""
    print("Kameraya bağlanılıyor...")
    
    # Video yakalama nesnesi oluştur (0 = varsayılan kamera)
    cap = cv2.VideoCapture(0)
    
    # Kamera açılabildi mi kontrol et
    if not cap.isOpened():
        print("Hata: Kamera açılamadı!")
        return
    
    # Kamera çözünürlüğünü ayarla
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("Kameraya başarıyla bağlanıldı!")
    print("Çıkmak için 'q' tuşuna basın")
    
    while True:
        # Kameradan bir kare yakala
        ret, frame = cap.read()
        
        # Kare başarıyla yakalandı mı?
        if not ret:
            print("Kare yakalanamadı!")
            break
        
        # Kareyi göster
        cv2.imshow('Kamera Görüntüsü', frame)
        
        # 'q' tuşuna basılırsa döngüyü kır
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Kaynakları serbest bırak
    cap.release()
    cv2.destroyAllWindows()
    print("Kamera bağlantısı kapatıldı.")

def kamera_bilgilerini_al():
    """Kamera özelliklerini öğrenme"""
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Kamera açılamadı!")
        return
    
    print("=== Kamera Bilgileri ===")
    print(f"Genişlik: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}")
    print(f"Yükseklik: {int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"FPS: {int(cap.get(cv2.CAP_PROP_FPS))}")
    print(f"Parlaklık: {cap.get(cv2.CAP_PROP_BRIGHTNESS)}")
    print(f"Kontrast: {cap.get(cv2.CAP_PROP_CONTRAST)}")
    print(f"Doygunluk: {cap.get(cv2.CAP_PROP_SATURATION)}")
    
    cap.release()

def kamera_ayarlarini_degistir():
    """Kamera ayarlarını değiştirme örneği"""
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Kamera açılamadı!")
        return
    
    # Çözünürlüğü değiştir
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Parlaklık ayarla (0-1 arası)
    cap.set(cv2.CAP_PROP_BRIGHTNESS, 0.5)
    
    # Kontrast ayarla (0-1 arası)
    cap.set(cv2.CAP_PROP_CONTRAST, 0.5)
    
    print("Kamera ayarları değiştirildi")
    print("Çıkmak için 'q' tuşuna basın")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Ekranda bilgi göster
        cv2.putText(frame, f"Boyut: {frame.shape[1]}x{frame.shape[0]}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Ayarlanmış Kamera', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def ayna_efekti():
    """Kamera görüntüsünü ayna gibi gösterme"""
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Görüntüyü yatay olarak çevir (ayna efekti)
        mirrored = cv2.flip(frame, 1)
        
        cv2.imshow('Ayna Efekti', mirrored)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("OpenCV Kamera Bağlantısı Örnekleri")
    print("1. Temel kamera bağlantısı")
    print("2. Kamera bilgilerini öğrenme")
    print("3. Kamera ayarlarını değiştirme")
    print("4. Ayna efekti")
    
    secim = input("Hangi örneği çalıştırmak istiyorsunuz? (1-4): ")
    
    if secim == "1":
        kameraya_baglan()
    elif secim == "2":
        kamera_bilgilerini_al()
    elif secim == "3":
        kamera_ayarlarini_degistir()
    elif secim == "4":
        ayna_efekti()
    else:
        print("Geçersiz seçim!")
        kameraya_baglan()  # Varsayılan olarak temel örneği çalıştır
