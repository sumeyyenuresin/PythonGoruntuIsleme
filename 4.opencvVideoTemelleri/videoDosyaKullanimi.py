"""
Video Dosya Kullanımı - OpenCV ile Video Dosyalarını İşleme
Bu dosya video dosyalarını okuma, işleme ve kaydetmeyi gösterir
"""

import cv2
import numpy as np
import os

def video_dosyasi_oku(video_path):
    """Video dosyasını okuma ve görüntüleme"""
    print(f"Video dosyası okunuyor: {video_path}")
    
    # Video yakalama nesnesi oluştur
    cap = cv2.VideoCapture(video_path)
    
    # Video açılabildi mi kontrol et
    if not cap.isOpened():
        print("Hata: Video dosyası açılamadı!")
        return
    
    # Video bilgilerini al
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video Bilgileri:")
    print(f"FPS: {fps}")
    print(f"Boyut: {width}x{height}")
    print(f"Toplam Kare: {frame_count}")
    print(f"Süre: {frame_count/fps:.2f} saniye")
    
    print("Video oynatılıyor... Çıkmak için 'q' tuşuna basın")
    
    while True:
        ret, frame = cap.read()
        
        # Video bitmiş mi?
        if not ret:
            print("Video sona erdi.")
            break
        
        # Kareyi göster
        cv2.imshow('Video Oynatıcı', frame)
        
        # FPS'e uygun bekleme süresi (milisaniye)
        wait_time = int(1000/fps) if fps > 0 else 30
        
        if cv2.waitKey(wait_time) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def video_kaydet_ornegi():
    """Kameradan aldığı görüntüyü video dosyasına kaydetme"""
    print("Video kaydı başlatılıyor...")
    
    # Kameraya bağlan
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Kamera açılamadı!")
        return
    
    # Video codec ve yazıcı ayarları
    fourcc = cv2.VideoWriter_fourcc(*'XVID')  # Codec
    fps = 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Video yazıcı oluştur
    out = cv2.VideoWriter('kayit.avi', fourcc, fps, (width, height))
    
    print("Kayıt başladı. Durdurmak için 'q' tuşuna basın")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Kaydedildiğini belirten yazı ekle
        cv2.putText(frame, 'KAYIT', (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Kareyi video dosyasına yaz
        out.write(frame)
        
        # Ekranda göster
        cv2.imshow('Video Kaydı', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Kaynakları serbest bırak
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    print("Video kaydı tamamlandı: kayit.avi")

def video_uzerinde_islemler(video_path):
    """Video üzerinde çeşitli işlemler yapma"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("Video açılamadı!")
        return
    
    print("Video işlemleri:")
    print("1 - Gri tonlama")
    print("2 - Kenar algılama") 
    print("3 - Bulanıklaştırma")
    print("4 - Histogram eşitleme")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Başa sar
            continue
        
        # Orijinal
        cv2.imshow('Orijinal', frame)
        
        # Gri tonlama
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cv2.imshow('Gri Tonlama', gray)
        
        # Kenar algılama
        edges = cv2.Canny(gray, 100, 200)
        cv2.imshow('Kenar Algılama', edges)
        
        # Bulanıklaştırma
        blur = cv2.GaussianBlur(frame, (15, 15), 0)
        cv2.imshow('Bulanıklaştırma', blur)
        
        # Histogram eşitleme
        gray_eq = cv2.equalizeHist(gray)
        cv2.imshow('Histogram Eşitleme', gray_eq)
        
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def video_kare_kare_analiz(video_path):
    """Video'yu kare kare analiz etme"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("Video açılamadı!")
        return
    
    frame_number = 0
    
    print("Kare kare analiz:")
    print("'n' - Sonraki kare")
    print("'p' - Önceki kare") 
    print("'q' - Çıkış")
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("Video sona erdi.")
            break
        
        # Kare numarasını göster
        cv2.putText(frame, f'Kare: {frame_number}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Kare Kare Analiz', frame)
        
        key = cv2.waitKey(0) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('n'):  # Sonraki kare
            frame_number += 1
        elif key == ord('p'):  # Önceki kare
            if frame_number > 0:
                frame_number -= 1
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    
    cap.release()
    cv2.destroyAllWindows()

def ornek_video_olustur():
    """Test için basit bir örnek video oluşturma"""
    print("Örnek video oluşturuluyor...")
    
    # Video ayarları
    width, height = 640, 480
    fps = 30
    duration = 5  # saniye
    total_frames = fps * duration
    
    # Video yazıcı
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter('ornek_video.avi', fourcc, fps, (width, height))
    
    for i in range(total_frames):
        # Renkli arka plan oluştur
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Renk geçişi
        color_r = int(255 * (i / total_frames))
        color_g = int(255 * (1 - i / total_frames))
        color_b = 128
        
        frame[:, :] = [color_b, color_g, color_r]
        
        # Hareket eden daire
        center_x = int(width * (i / total_frames))
        center_y = height // 2
        cv2.circle(frame, (center_x, center_y), 50, (255, 255, 255), -1)
        
        # Kare numarası
        cv2.putText(frame, f'Kare: {i+1}/{total_frames}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        
        out.write(frame)
    
    out.release()
    print("Örnek video oluşturuldu: ornek_video.avi")

if __name__ == "__main__":
    print("OpenCV Video Dosya İşlemleri")
    print("1. Örnek video oluştur")
    print("2. Video dosyası oku")
    print("3. Video kaydet (kameradan)")
    print("4. Video üzerinde işlemler")
    print("5. Video kare kare analiz")
    
    secim = input("Hangi işlemi yapmak istiyorsunuz? (1-5): ")
    
    if secim == "1":
        ornek_video_olustur()
    elif secim == "2":
        video_path = input("Video dosyasının yolunu girin (veya 'ornek_video.avi' için Enter): ")
        if not video_path:
            video_path = "ornek_video.avi"
        video_dosyasi_oku(video_path)
    elif secim == "3":
        video_kaydet_ornegi()
    elif secim == "4":
        video_path = input("Video dosyasının yolunu girin: ")
        video_uzerinde_islemler(video_path)
    elif secim == "5":
        video_path = input("Video dosyasının yolunu girin: ")
        video_kare_kare_analiz(video_path)
    else:
        print("Geçersiz seçim!")
        ornek_video_olustur()  # Varsayılan
