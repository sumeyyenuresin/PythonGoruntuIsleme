"""
10. Görüntü İşleme Bölüm Sonu Ödev Çözümleri
9_Odev.py dosyasındaki ödevlerin detaylı çözümleri
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def cozum_1_renk_filtreleme():
    """ÖDEV 1 ÇÖZÜMÜ: Renk Bazlı Nesne Tespiti"""
    print("=== ÇÖZÜM 1: Renk Bazlı Nesne Tespiti ===")
    
    # Örnek görüntü oluştur
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (120, 120), (0, 0, 255), -1)
    cv2.circle(img, (200, 100), 40, (0, 255, 0), -1)
    cv2.rectangle(img, (280, 150), (350, 220), (255, 0, 0), -1)
    cv2.circle(img, (100, 200), 30, (0, 255, 255), -1)
    
    noise = np.random.normal(0, 10, img.shape)
    img_noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # 1. HSV'ye dönüştür
    hsv = cv2.cvtColor(img_noisy, cv2.COLOR_BGR2HSV)
    
    # 2. Kırmızı renk aralığını tanımla (iki aralık gerekli)
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    
    # 3. Maske oluştur
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(mask1, mask2)
    
    # 4. Morfolojik işlemlerle temizle
    kernel = np.ones((5, 5), np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
    
    # 5. Contour bul ve çerçeve çiz
    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = img_noisy.copy()
    
    for contour in contours:
        if cv2.contourArea(contour) > 500:  # Küçük nesneleri filtrele
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(result, (x, y), (x+w, y+h), (255, 255, 255), 2)
            cv2.putText(result, 'RED', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    # Sonuçları göster
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 4, 1)
    plt.imshow(cv2.cvtColor(img_noisy, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Gürültülü')
    plt.axis('off')
    
    plt.subplot(1, 4, 2)
    plt.imshow(red_mask, cmap='gray')
    plt.title('Kırmızı Maske')
    plt.axis('off')
    
    plt.subplot(1, 4, 3)
    red_objects = cv2.bitwise_and(img_noisy, img_noisy, mask=red_mask)
    plt.imshow(cv2.cvtColor(red_objects, cv2.COLOR_BGR2RGB))
    plt.title('Tespit Edilen Kırmızı')
    plt.axis('off')
    
    plt.subplot(1, 4, 4)
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title('İşaretlenmiş Sonuç')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("✓ Kırmızı nesneler başarıyla tespit edildi!")

def cozum_2_kenar_tespiti():
    """ÖDEV 2 ÇÖZÜMÜ: Gelişmiş Kenar Tespiti"""
    print("\\n=== ÇÖZÜM 2: Gelişmiş Kenar Tespiti ===")
    
    # Test görüntüsü
    img = np.zeros((300, 400), dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (150, 150), 180, -1)
    cv2.circle(img, (300, 100), 60, 120, -1)
    cv2.ellipse(img, (200, 220), (80, 40), 45, 0, 360, 200, -1)
    cv2.line(img, (20, 250), (380, 280), 100, 3)
    
    # 1. Sobel X ve Y gradyanları
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=5)
    sobel_combined = np.sqrt(sobelx**2 + sobely**2)
    
    # 2. Laplacian
    laplacian = cv2.Laplacian(img, cv2.CV_64F)
    
    # 3. Canny - parametre optimizasyonu
    canny_low = cv2.Canny(img, 30, 100)
    canny_medium = cv2.Canny(img, 50, 150)
    canny_high = cv2.Canny(img, 100, 200)
    
    # 4. En iyi sonucu değerlendirme
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 4, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Orijinal')
    plt.axis('off')
    
    plt.subplot(2, 4, 2)
    plt.imshow(np.abs(sobelx), cmap='gray')
    plt.title('Sobel X')
    plt.axis('off')
    
    plt.subplot(2, 4, 3)
    plt.imshow(np.abs(sobely), cmap='gray')
    plt.title('Sobel Y')
    plt.axis('off')
    
    plt.subplot(2, 4, 4)
    plt.imshow(sobel_combined, cmap='gray')
    plt.title('Sobel Birleşik')
    plt.axis('off')
    
    plt.subplot(2, 4, 5)
    plt.imshow(np.abs(laplacian), cmap='gray')
    plt.title('Laplacian')
    plt.axis('off')
    
    plt.subplot(2, 4, 6)
    plt.imshow(canny_low, cmap='gray')
    plt.title('Canny (30,100)')
    plt.axis('off')
    
    plt.subplot(2, 4, 7)
    plt.imshow(canny_medium, cmap='gray')
    plt.title('Canny (50,150) - EN İYİ')
    plt.axis('off')
    
    plt.subplot(2, 4, 8)
    plt.imshow(canny_high, cmap='gray')
    plt.title('Canny (100,200)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("✓ Canny (50,150) parametreleri en iyi sonucu verdi!")

def cozum_3_goruntu_iyilestirme():
    """ÖDEV 3 ÇÖZÜMÜ: Görüntü İyileştirme Pipeline"""
    print("\\n=== ÇÖZÜM 3: Görüntü İyileştirme Pipeline ===")
    
    # Düşük kaliteli görüntü oluştur
    img = np.zeros((250, 350, 3), dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (200, 200), (100, 120, 140), -1)
    cv2.circle(img, (250, 150), 70, (80, 100, 120), -1)
    
    noise = np.random.normal(0, 25, img.shape)
    noisy_img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(noisy_img, (3, 3), 0)
    low_quality = cv2.convertScaleAbs(blurred, alpha=0.7, beta=20)
    
    # İyileştirme pipeline
    # 1. Gürültü azaltma
    denoised = cv2.bilateralFilter(low_quality, 15, 80, 80)
    
    # 2. Kontrast artırma (CLAHE)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    
    # 3. Keskinlik artırma (Unsharp Masking)
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
    sharpened = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)
    
    # 4. Renk dengesi (isteğe bağlı)
    final_result = cv2.convertScaleAbs(sharpened, alpha=1.1, beta=5)
    
    # Sonuçları göster
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(low_quality, cv2.COLOR_BGR2RGB))
    plt.title('Düşük Kaliteli Orijinal')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB))
    plt.title('1. Gürültü Azaltılmış')
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))
    plt.title('2. Kontrast Artırılmış')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.imshow(cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB))
    plt.title('3. Keskinlik Artırılmış')
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(final_result, cv2.COLOR_BGR2RGB))
    plt.title('4. Final Sonuç')
    plt.axis('off')
    
    # Karşılaştırma
    plt.subplot(2, 3, 6)
    comparison = np.hstack((low_quality, final_result))
    plt.imshow(cv2.cvtColor(comparison, cv2.COLOR_BGR2RGB))
    plt.title('Önce | Sonra')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("✓ Görüntü kalitesi başarıyla iyileştirildi!")

def cozum_4_morfolojik_analiz():
    """ÖDEV 4 ÇÖZÜMÜ: Morfolojik Şekil Analizi"""
    print("\\n=== ÇÖZÜM 4: Morfolojik Şekil Analizi ===")
    
    # Karmaşık binary görüntü
    img = np.zeros((300, 400), dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (120, 120), 255, -1)
    cv2.circle(img, (200, 100), 40, 255, -1)
    cv2.ellipse(img, (320, 80), (30, 50), 0, 0, 360, 255, -1)
    cv2.rectangle(img, (80, 180), (140, 240), 255, -1)
    cv2.circle(img, (250, 200), 35, 255, -1)
    
    # Gürültü
    for i in range(20):
        x, y = np.random.randint(0, 400), np.random.randint(0, 300)
        cv2.circle(img, (x, y), 3, 255, -1)
    
    cv2.line(img, (120, 85), (160, 85), 255, 5)
    cv2.line(img, (200, 140), (200, 165), 255, 5)
    
    # Morfolojik işlemler
    # 1. Gürültü temizleme
    kernel_small = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel_small)
    
    # 2. Bağlantı onarma
    kernel_large = np.ones((7, 7), np.uint8)
    connected = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_large)
    
    # 3. Connected components analizi
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(connected)
    
    # 4. Sonuçları analiz et
    result_colored = cv2.applyColorMap((labels * 255 // num_labels).astype(np.uint8), cv2.COLORMAP_JET)
    result_analysis = cv2.cvtColor(connected, cv2.COLOR_GRAY2BGR)
    
    print(f"Toplam tespit edilen şekil sayısı: {num_labels - 1}")  # Background hariç
    
    for i in range(1, num_labels):  # 0 background olduğu için 1'den başla
        area = stats[i, cv2.CC_STAT_AREA]
        if area > 100:  # Küçük gürültüleri filtrele
            x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            
            # Alan ve çevre hesapla
            mask = (labels == i).astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                perimeter = cv2.arcLength(contours[0], True)
                
                # Sonuç görüntüsüne ekle
                cv2.rectangle(result_analysis, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(result_analysis, f'A:{area:.0f}', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                cv2.putText(result_analysis, f'P:{perimeter:.0f}', (x, y+h+15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                
                print(f"Şekil {i}: Alan={area:.0f}, Çevre={perimeter:.1f}")
    
    # Sonuçları göster
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Orijinal Gürültülü')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(cleaned, cmap='gray')
    plt.title('Gürültü Temizlenmiş')
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    plt.imshow(connected, cmap='gray')
    plt.title('Bağlantılar Onarılmış')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.imshow(cv2.cvtColor(result_colored, cv2.COLOR_BGR2RGB))
    plt.title(f'Renkli Etiketler ({num_labels-1} şekil)')
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(result_analysis, cv2.COLOR_BGR2RGB))
    plt.title('Alan & Çevre Analizi')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("✓ Morfolojik analiz tamamlandı!")

def bonus_cozum_panorama():
    """BONUS ÇÖZÜM: Mini Panorama"""
    print("\\n=== BONUS ÇÖZÜM: Mini Panorama ===")
    
    # İki görüntü oluştur
    img1 = np.zeros((200, 300, 3), dtype=np.uint8)
    img2 = np.zeros((200, 300, 3), dtype=np.uint8)
    
    # Ortak alanı olan görüntüler
    cv2.rectangle(img1, (50, 50), (150, 150), (100, 100, 255), -1)
    cv2.circle(img1, (200, 100), 50, (100, 255, 100), -1)
    cv2.rectangle(img1, (200, 120), (280, 170), (255, 100, 100), -1)
    
    cv2.circle(img2, (100, 100), 50, (100, 255, 100), -1)
    cv2.rectangle(img2, (80, 120), (160, 170), (255, 100, 100), -1)
    cv2.ellipse(img2, (220, 80), (40, 60), 0, 0, 360, (255, 255, 100), -1)
    
    # Basit panorama birleştirme
    # 1. Panorama boyutunu belirle
    panorama_width = img1.shape[1] + img2.shape[1] - 100  # 100 piksel overlap
    panorama_height = max(img1.shape[0], img2.shape[0])
    panorama = np.zeros((panorama_height, panorama_width, 3), dtype=np.uint8)
    
    # 2. İlk görüntüyü yerleştir
    panorama[0:img1.shape[0], 0:img1.shape[1]] = img1
    
    # 3. İkinci görüntüyü blend ederek yerleştir
    offset_x = img1.shape[1] - 100  # 100 piksel overlap
    
    # Overlap alanını blend et
    for x in range(100):
        alpha = x / 100.0  # 0'dan 1'e geçiş
        blend_x = offset_x + x
        
        if blend_x < panorama.shape[1] and x < img2.shape[1]:
            panorama[0:img2.shape[0], blend_x] = (
                (1 - alpha) * panorama[0:img2.shape[0], blend_x] + 
                alpha * img2[0:img2.shape[0], x]
            ).astype(np.uint8)
    
    # 4. Kalan kısmı doğrudan kopyala
    remaining_start = offset_x + 100
    remaining_img2_start = 100
    
    if remaining_start < panorama.shape[1]:
        end_x = min(remaining_start + img2.shape[1] - remaining_img2_start, panorama.shape[1])
        panorama[0:img2.shape[0], remaining_start:end_x] = img2[0:img2.shape[0], remaining_img2_start:remaining_img2_start + (end_x - remaining_start)]
    
    # Sonuçları göster
    plt.figure(figsize=(15, 8))
    
    plt.subplot(2, 2, 1)
    plt.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
    plt.title('Sol Görüntü')
    plt.axis('off')
    
    plt.subplot(2, 2, 2)
    plt.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
    plt.title('Sağ Görüntü')
    plt.axis('off')
    
    plt.subplot(2, 1, 2)
    plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
    plt.title('Birleştirilmiş Panorama')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print("✓ Panorama başarıyla oluşturuldu!")

def main():
    """Tüm çözümleri göster"""
    print("=== OpenCV Görüntü İşleme Ödev Çözümleri ===\\n")
    
    cozum_1_renk_filtreleme()
    cozum_2_kenar_tespiti()
    cozum_3_goruntu_iyilestirme()
    cozum_4_morfolojik_analiz()
    bonus_cozum_panorama()
    
    print("\\n🎉 Tüm ödevler başarıyla çözüldü!")
    print("Bu çözümler OpenCV'nin temel özelliklerini kapsamaktadır.")

if __name__ == "__main__":
    main()