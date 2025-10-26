"""
Optical Flow - OpenCV ile Optik Akış Takibi
Bu dosya Lucas-Kanade ve Farneback optical flow algoritmalarını kullanır
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def lucas_kanade_optical_flow():
    """Lucas-Kanade Optical Flow ile nokta takibi"""
    print("Lucas-Kanade Optical Flow başlatılıyor...")
    
    cap = cv2.VideoCapture(0)
    
    # ShiTomasi corner detection parametreleri
    feature_params = dict(
        maxCorners=100,
        qualityLevel=0.3,
        minDistance=7,
        blockSize=7
    )
    
    # Lucas-Kanade optical flow parametreleri
    lk_params = dict(
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
    )
    
    # Rastgele renkler oluştur
    colors = np.random.randint(0, 255, (100, 3))
    
    # İlk kareyi al
    ret, old_frame = cap.read()
    if not ret:
        print("Kamera açılamadı!")
        return
    
    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
    
    # İlk karede takip edilecek noktaları bul
    p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)
    
    # İzleri çizmek için maske oluştur
    mask = np.zeros_like(old_frame)
    
    print("Takip başladı. Çıkmak için 'q', yeniden başlatmak için 'r' tuşuna basın")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if p0 is not None and len(p0) > 0:
            # Optical flow hesapla
            p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)
            
            # İyi noktaları seç
            if p1 is not None:
                good_new = p1[st == 1]
                good_old = p0[st == 1]
                
                # İzleri çiz
                for i, (tr, to) in enumerate(zip(good_new, good_old)):
                    a, b = tr.ravel().astype(int)
                    c, d = to.ravel().astype(int)
                    mask = cv2.line(mask, (a, b), (c, d), colors[i].tolist(), 2)
                    frame = cv2.circle(frame, (a, b), 5, colors[i].tolist(), -1)
                
                img = cv2.add(frame, mask)
                
                # Takip edilen nokta sayısını göster
                cv2.putText(img, f'Takip Edilen: {len(good_new)}', (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(img, "R: Yenile, Q: Cikis", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow('Lucas-Kanade Optical Flow', img)
                
                # Güncelle
                old_gray = frame_gray.copy()
                p0 = good_new.reshape(-1, 1, 2)
        else:
            cv2.imshow('Lucas-Kanade Optical Flow', frame)
        
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):  # Yeniden başlat
            # Yeni noktaları bul
            old_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)
            mask = np.zeros_like(frame)
            print("Takip noktaları yenilendi")
    
    cap.release()
    cv2.destroyAllWindows()

def farneback_optical_flow():
    """Farneback Optical Flow ile yoğun optik akış"""
    print("Farneback Dense Optical Flow başlatılıyor...")
    
    cap = cv2.VideoCapture(0)
    
    ret, frame1 = cap.read()
    if not ret:
        print("Kamera açılamadı!")
        return
    
    prvs = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    hsv = np.zeros_like(frame1)
    hsv[..., 1] = 255  # Doygunluğu maksimum yap
    
    print("Dense optical flow başladı. Çıkmak için 'q' tuşuna basın")
    
    while True:
        ret, frame2 = cap.read()
        if not ret:
            break
        
        next_gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        # Farneback optical flow hesapla
        flow = cv2.calcOpticalFlowFarneback(
            prvs, next_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        
        # Polar koordinatlara çevir
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        # HSV renk uzayında göster
        hsv[..., 0] = ang * 180 / np.pi / 2  # Hue (renk)
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)  # Value (parlaklık)
        
        # BGR'ye çevir
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        # Orijinal ve optical flow görüntülerini yan yana göster
        combined = np.hstack((frame2, bgr))
        
        cv2.putText(combined, 'Orijinal', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(combined, 'Optical Flow', (frame2.shape[1] + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        cv2.imshow('Farneback Dense Optical Flow', combined)
        
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
        
        prvs = next_gray
    
    cap.release()
    cv2.destroyAllWindows()

def optik_akis_analizi():
    """Optik akış analizi ve istatistikleri"""
    print("Optik Akış Analizi başlatılıyor...")
    
    cap = cv2.VideoCapture(0)
    
    ret, frame1 = cap.read()
    if not ret:
        print("Kamera açılamadı!")
        return
    
    prvs = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    
    # Analiz verileri
    flow_history = []
    frame_count = 0
    
    print("Analiz başladı. 'q' ile çıkış, 's' ile istatistikleri göster")
    
    while True:
        ret, frame2 = cap.read()
        if not ret:
            break
        
        next_gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        # Optical flow hesapla
        flow = cv2.calcOpticalFlowFarneback(
            prvs, next_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        
        # Büyüklük ve yön hesapla
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        # İstatistikler
        avg_magnitude = np.mean(magnitude)
        max_magnitude = np.max(magnitude)
        flow_density = np.count_nonzero(magnitude > 0.5)  # Belirli eşiğin üstündeki piksel sayısı
        
        flow_history.append({
            'frame': frame_count,
            'avg_mag': avg_magnitude,
            'max_mag': max_magnitude,
            'density': flow_density
        })
        
        # Son 10 karelik ortalamayı hesapla
        if len(flow_history) > 10:
            flow_history.pop(0)
        
        recent_avg = np.mean([f['avg_mag'] for f in flow_history])
        
        # Görsel gösterim
        # Magnitude'ü görselleştir
        mag_vis = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        mag_vis = cv2.applyColorMap(mag_vis, cv2.COLORMAP_JET)
        
        # Bilgileri ekranda göster
        cv2.putText(frame2, f'Ort Akis: {avg_magnitude:.2f}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame2, f'Max Akis: {max_magnitude:.2f}', (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame2, f'Yogunluk: {flow_density}', (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame2, f'10 Kare Ort: {recent_avg:.2f}', (10, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # Hareket yoğunluğuna göre uyarı
        if avg_magnitude > 2.0:
            cv2.putText(frame2, 'YUKSEK HAREKET!', (10, 160),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        
        combined = np.hstack((frame2, mag_vis))
        cv2.imshow('Optik Akış Analizi', combined)
        
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # İstatistikleri yazdır
            print(f"\n=== İstatistikler (Kare {frame_count}) ===")
            print(f"Ortalama Akış: {avg_magnitude:.3f}")
            print(f"Maksimum Akış: {max_magnitude:.3f}")
            print(f"Hareket Yoğunluğu: {flow_density}")
            print(f"Son 10 Kare Ortalaması: {recent_avg:.3f}")
        
        prvs = next_gray
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Final istatistikleri
    if flow_history:
        print("\n=== Final İstatistikleri ===")
        avg_values = [f['avg_mag'] for f in flow_history]
        print(f"Genel Ortalama Akış: {np.mean(avg_values):.3f}")
        print(f"Maksimum Akış: {max([f['max_mag'] for f in flow_history]):.3f}")
        print(f"Minimum Akış: {min([f['max_mag'] for f in flow_history]):.3f}")

def karsilastirmali_optik_akis():
    """Lucas-Kanade ve Farneback yöntemlerini karşılaştırma"""
    print("Karşılaştırmalı Optik Akış başlatılıyor...")
    
    cap = cv2.VideoCapture(0)
    
    # Lucas-Kanade parametreleri
    feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
    lk_params = dict(winSize=(15, 15), maxLevel=2,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
    
    ret, old_frame = cap.read()
    if not ret:
        print("Kamera açılamadı!")
        return
    
    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
    p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)
    
    colors = np.random.randint(0, 255, (100, 3))
    lk_mask = np.zeros_like(old_frame)
    
    print("Karşılaştırma başladı. 'q' ile çıkış")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Lucas-Kanade
        lk_frame = frame.copy()
        if p0 is not None and len(p0) > 0:
            p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)
            
            if p1 is not None:
                good_new = p1[st == 1]
                good_old = p0[st == 1]
                
                for i, (tr, to) in enumerate(zip(good_new, good_old)):
                    a, b = tr.ravel().astype(int)
                    c, d = to.ravel().astype(int)
                    lk_mask = cv2.line(lk_mask, (a, b), (c, d), colors[i].tolist(), 2)
                    lk_frame = cv2.circle(lk_frame, (a, b), 5, colors[i].tolist(), -1)
                
                lk_frame = cv2.add(lk_frame, lk_mask)
                p0 = good_new.reshape(-1, 1, 2)
        
        # Farneback
        flow = cv2.calcOpticalFlowFarneback(old_gray, frame_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        hsv = np.zeros_like(frame)
        hsv[..., 1] = 255
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        farneback_frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        # Başlıklar ekle
        cv2.putText(lk_frame, 'Lucas-Kanade', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(farneback_frame, 'Farneback', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Yan yana göster
        comparison = np.hstack((lk_frame, farneback_frame))
        cv2.imshow('Optik Akış Karşılaştırması', comparison)
        
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
        
        old_gray = frame_gray.copy()
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("OpenCV Optical Flow Uygulamaları")
    print("1. Lucas-Kanade Optical Flow")
    print("2. Farneback Dense Optical Flow")
    print("3. Optik Akış Analizi")
    print("4. Karşılaştırmalı Optik Akış")
    
    secim = input("Hangi uygulamayı çalıştırmak istiyorsunuz? (1-4): ")
    
    if secim == "1":
        lucas_kanade_optical_flow()
    elif secim == "2":
        farneback_optical_flow()
    elif secim == "3":
        optik_akis_analizi()
    elif secim == "4":
        karsilastirmali_optik_akis()
    else:
        print("Geçersiz seçim!")
        lucas_kanade_optical_flow()  # Varsayılan
