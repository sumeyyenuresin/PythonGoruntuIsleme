"""
Webcam Alıştırma - OpenCV ile Web Kamerası Uygulamaları
Bu dosya web kamerası ile çeşitli alıştırmalar ve pratik uygulamalar içerir
"""

import cv2
import numpy as np
import time

def renk_filtresi_uygulamasi():
    """Gerçek zamanlı renk filtresi uygulaması"""
    print("Renk Filtresi Uygulaması")
    print("Tuşlar:")
    print("'r' - Kırmızı filtre")
    print("'g' - Yeşil filtre") 
    print("'b' - Mavi filtre")
    print("'o' - Orijinal")
    print("'q' - Çıkış")
    
    cap = cv2.VideoCapture(0)
    filtre_modu = 'o'  # Varsayılan: orijinal
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Filtre uygula
        if filtre_modu == 'r':  # Kırmızı filtre
            frame[:, :, 0] = 0  # Mavi kanalı sıfırla
            frame[:, :, 1] = 0  # Yeşil kanalı sıfırla
        elif filtre_modu == 'g':  # Yeşil filtre
            frame[:, :, 0] = 0  # Mavi kanalı sıfırla
            frame[:, :, 2] = 0  # Kırmızı kanalı sıfırla
        elif filtre_modu == 'b':  # Mavi filtre
            frame[:, :, 1] = 0  # Yeşil kanalı sıfırla
            frame[:, :, 2] = 0  # Kırmızı kanalı sıfırla
        
        # Mevcut filtreyi göster
        cv2.putText(frame, f'Filtre: {filtre_modu.upper()}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        cv2.imshow('Renk Filtresi', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            filtre_modu = 'r'
        elif key == ord('g'):
            filtre_modu = 'g'
        elif key == ord('b'):
            filtre_modu = 'b'
        elif key == ord('o'):
            filtre_modu = 'o'
    
    cap.release()
    cv2.destroyAllWindows()

def hareket_algılama():
    """Basit hareket algılama uygulaması"""
    print("Hareket Algılama Uygulaması")
    print("İlk kare referans olarak kaydedilecek")
    print("Çıkmak için 'q' tuşuna basın")
    
    cap = cv2.VideoCapture(0)
    
    # İlk kareyi al
    ret, ilk_kare = cap.read()
    if not ret:
        print("Kamera açılamadı!")
        return
    
    ilk_kare_gri = cv2.cvtColor(ilk_kare, cv2.COLOR_BGR2GRAY)
    ilk_kare_gri = cv2.GaussianBlur(ilk_kare_gri, (21, 21), 0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Mevcut kareyi gri yapve bulanıklaştır
        gri_kare = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gri_kare = cv2.GaussianBlur(gri_kare, (21, 21), 0)
        
        # Fark hesapla
        fark = cv2.absdiff(ilk_kare_gri, gri_kare)
        
        # Eşikleme uygula
        _, esik = cv2.threshold(fark, 25, 255, cv2.THRESH_BINARY)
        
        # Morfolojik işlemler
        esik = cv2.dilate(esik, None, iterations=2)
        
        # Konturları bul
        konturlar, _ = cv2.findContours(esik, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        hareket_var = False
        for kontur in konturlar:
            if cv2.contourArea(kontur) < 1000:  # Küçük konturları yoksay
                continue
            
            hareket_var = True
            (x, y, w, h) = cv2.boundingRect(kontur)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Hareket durumunu göster
        durum = "HAREKET VAR!" if hareket_var else "Hareket Yok"
        renk = (0, 0, 255) if hareket_var else (0, 255, 0)
        cv2.putText(frame, durum, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, renk, 2)
        
        cv2.imshow('Orijinal', frame)
        cv2.imshow('Hareket Algılama', esik)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def fps_sayici():
    """FPS (Frames Per Second) sayıcı uygulaması"""
    print("FPS Sayıcı Uygulaması")
    
    cap = cv2.VideoCapture(0)
    
    # FPS hesaplama değişkenleri
    fps_counter = 0
    fps_start_time = time.time()
    fps = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        fps_counter += 1
        
        # Her saniye FPS'i güncelle
        if time.time() - fps_start_time >= 1.0:
            fps = fps_counter
            fps_counter = 0
            fps_start_time = time.time()
        
        # FPS'i ekranda göster
        cv2.putText(frame, f'FPS: {fps}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Kare sayısını göster
        cv2.putText(frame, f'Toplam Kare: {fps_counter}', (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        cv2.imshow('FPS Sayıcı', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def ekran_goruntusu_alma():
    """Webcam'den ekran görüntüsü alma"""
    print("Ekran Görüntüsü Alma")
    print("'s' tuşuna basarak fotoğraf çekin")
    print("'q' ile çıkış")
    
    cap = cv2.VideoCapture(0)
    foto_sayisi = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Çekilecek fotoğraf sayısını göster
        cv2.putText(frame, f'Foto Sayisi: {foto_sayisi}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, "Foto icin 'S' basin", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Ekran Görüntüsü Alma', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Fotoğrafı kaydet
            dosya_adi = f'webcam_foto_{foto_sayisi:03d}.jpg'
            cv2.imwrite(dosya_adi, frame)
            print(f"Fotoğraf kaydedildi: {dosya_adi}")
            foto_sayisi += 1
            
            # Flaş efekti
            flash = np.ones_like(frame) * 255
            cv2.imshow('Ekran Görüntüsü Alma', flash)
            cv2.waitKey(100)
    
    cap.release()
    cv2.destroyAllWindows()

def gece_gorusu_modu():
    """Gece görüşü modu simülasyonu"""
    print("Gece Görüşü Modu")
    
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Gri tonlama
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Kontrast artırma
        enhanced = cv2.equalizeHist(gray)
        
        # Yeşil renk tonlaması (gece görüşü efekti)
        gece_gorusu = cv2.applyColorMap(enhanced, cv2.COLORMAP_WINTER)
        
        # Orijinal ve gece görüşünü yan yana göster
        karsilastirma = np.hstack((frame, gece_gorusu))
        
        cv2.putText(karsilastirma, 'Orijinal', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(karsilastirma, 'Gece Gorusu', (frame.shape[1] + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        cv2.imshow('Gece Görüşü Modu', karsilastirma)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def webcam_filtreler():
    """Çeşitli webcam filtreleri"""
    print("Webcam Filtreleri")
    print("1-9 tuşlarıyla farklı filtreler")
    print("'q' ile çıkış")
    
    cap = cv2.VideoCapture(0)
    filtre = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        processed_frame = frame.copy()
        filtre_adi = "Orijinal"
        
        if filtre == 1:  # Blur
            processed_frame = cv2.GaussianBlur(frame, (15, 15), 0)
            filtre_adi = "Blur"
        elif filtre == 2:  # Kenar algılama
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            processed_frame = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            filtre_adi = "Kenar Algilama"
        elif filtre == 3:  # Siyah beyaz
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            processed_frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            filtre_adi = "Siyah Beyaz"
        elif filtre == 4:  # Sepia
            sepia_filter = np.array([[0.272, 0.534, 0.131],
                                   [0.349, 0.686, 0.168],
                                   [0.393, 0.769, 0.189]])
            processed_frame = cv2.transform(frame, sepia_filter)
            filtre_adi = "Sepia"
        elif filtre == 5:  # Negatif
            processed_frame = 255 - frame
            filtre_adi = "Negatif"
        elif filtre == 6:  # Poster efekti
            processed_frame = cv2.edgePreservingFilter(frame, flags=2, sigma_s=50, sigma_r=0.4)
            filtre_adi = "Poster"
        
        cv2.putText(processed_frame, f'Filtre: {filtre_adi}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        cv2.imshow('Webcam Filtreleri', processed_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key >= ord('0') and key <= ord('9'):
            filtre = key - ord('0')
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("OpenCV Webcam Alıştırmaları")
    print("1. Renk filtresi uygulaması")
    print("2. Hareket algılama")
    print("3. FPS sayıcı")
    print("4. Ekran görüntüsü alma")
    print("5. Gece görüşü modu")
    print("6. Webcam filtreleri")
    
    secim = input("Hangi uygulamayı çalıştırmak istiyorsunuz? (1-6): ")
    
    if secim == "1":
        renk_filtresi_uygulamasi()
    elif secim == "2":
        hareket_algılama()
    elif secim == "3":
        fps_sayici()
    elif secim == "4":
        ekran_goruntusu_alma()
    elif secim == "5":
        gece_gorusu_modu()
    elif secim == "6":
        webcam_filtreler()
    else:
        print("Geçersiz seçim!")
        renk_filtresi_uygulamasi()  # Varsayılan
