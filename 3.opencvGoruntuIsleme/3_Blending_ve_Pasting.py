"""
3. Blending ve Pasting - Görüntü Harmanlama ve Yapıştırma İşlemleri
OpenCV ile görüntü karıştırma, alfa karışımı ve görüntü birleştirme teknikleri
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def temel_blending():
    """
    Temel görüntü harmanlama işlemleri
    """
    print("=== Temel Blending İşlemleri ===\n")
    
    # İki görüntü oluştur
    img1 = np.zeros((300, 400, 3), dtype=np.uint8)
    img2 = np.zeros((300, 400, 3), dtype=np.uint8)
    
    # İlk görüntüye şekiller çiz
    cv2.rectangle(img1, (50, 50), (200, 200), (255, 0, 0), -1)    # Mavi kare
    cv2.circle(img1, (300, 150), 80, (0, 255, 0), -1)             # Yeşil daire
    
    # İkinci görüntüye şekiller çiz
    cv2.rectangle(img2, (150, 100), (350, 250), (0, 0, 255), -1)  # Kırmızı kare
    cv2.circle(img2, (100, 200), 70, (255, 255, 0), -1)           # Sarı daire
    
    # Farklı karışım oranları
    alpha_values = [0.0, 0.3, 0.5, 0.7, 1.0]
    
    plt.figure(figsize=(15, 6))
    
    for i, alpha in enumerate(alpha_values):
        beta = 1.0 - alpha
        blended = cv2.addWeighted(img1, alpha, img2, beta, 0)
        
        plt.subplot(1, 5, i+1)
        plt.imshow(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
        plt.title(f'α={alpha:.1f}, β={beta:.1f}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return img1, img2

def maske_ile_blending(img1, img2):
    """
    Maske kullanarak seçmeli harmanlama
    """
    print("\n--- Maske ile Blending ---")
    
    # Farklı maskeler oluştur
    height, width = img1.shape[:2]
    
    # Dairesel maske
    mask_circle = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(mask_circle, (width//2, height//2), 100, 255, -1)
    
    # Gradient maske
    mask_gradient = np.zeros((height, width), dtype=np.uint8)
    for i in range(width):
        mask_gradient[:, i] = int(255 * i / width)
    
    # Kare maske
    mask_rect = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(mask_rect, (50, 50), (350, 250), 255, -1)
    
    # Çizgili maske
    mask_stripes = np.zeros((height, width), dtype=np.uint8)
    for i in range(0, height, 20):
        mask_stripes[i:i+10, :] = 255
    
    masks = [
        (mask_circle, 'Dairesel Maske'),
        (mask_gradient, 'Gradient Maske'),
        (mask_rect, 'Kare Maske'),
        (mask_stripes, 'Çizgili Maske')
    ]
    
    plt.figure(figsize=(16, 10))
    
    # Orijinal görüntüleri göster
    plt.subplot(3, 4, 1)
    plt.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
    plt.title('Görüntü 1')
    plt.axis('off')
    
    plt.subplot(3, 4, 2)
    plt.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
    plt.title('Görüntü 2')
    plt.axis('off')
    
    # Her maske için blending işlemi
    for i, (mask, title) in enumerate(masks):
        # Maskeyi 3 kanala genişlet
        mask_3channel = cv2.merge([mask, mask, mask])
        
        # Normalize et (0-1 arasına getir)
        mask_norm = mask_3channel.astype(float) / 255
        
        # Weighted blending with mask
        blended = (img1.astype(float) * (1 - mask_norm) + 
                  img2.astype(float) * mask_norm).astype(np.uint8)
        
        # Maskeyi göster
        plt.subplot(3, 4, i+5)
        plt.imshow(mask, cmap='gray')
        plt.title(title)
        plt.axis('off')
        
        # Blended sonucu göster
        plt.subplot(3, 4, i+9)
        plt.imshow(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
        plt.title(f'Blended - {title.split()[0]}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def goruntu_yapistirma():
    """
    Görüntü yapıştırma ve birleştirme işlemleri
    """
    print("\n--- Görüntü Yapıştırma ---")
    
    # Ana görüntü (arka plan)
    background = np.ones((400, 600, 3), dtype=np.uint8) * 100  # Gri arka plan
    
    # Küçük görüntüler oluştur
    small_img1 = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.circle(small_img1, (50, 50), 40, (255, 0, 0), -1)  # Mavi daire
    
    small_img2 = np.zeros((80, 120, 3), dtype=np.uint8)
    cv2.rectangle(small_img2, (10, 10), (110, 70), (0, 255, 0), -1)  # Yeşil kare
    
    small_img3 = np.zeros((90, 90, 3), dtype=np.uint8)
    points = np.array([[45, 10], [10, 70], [80, 70]], np.int32)
    cv2.fillPoly(small_img3, [points], (0, 0, 255))  # Kırmızı üçgen
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal arka plan
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(background.copy(), cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Arka Plan')
    plt.axis('off')
    
    # Basit yapıştırma (ROI - Region of Interest)
    result1 = background.copy()
    y1, y2 = 50, 150
    x1, x2 = 50, 150
    result1[y1:y2, x1:x2] = small_img1
    
    plt.subplot(2, 3, 2)
    plt.imshow(cv2.cvtColor(result1, cv2.COLOR_BGR2RGB))
    plt.title('Basit Yapıştırma')
    plt.axis('off')
    
    # Çoklu yapıştırma
    result2 = background.copy()
    # İlk görüntü
    result2[50:150, 50:150] = small_img1
    # İkinci görüntü
    result2[200:280, 100:220] = small_img2
    # Üçüncü görüntü
    result2[100:190, 300:390] = small_img3
    
    plt.subplot(2, 3, 3)
    plt.imshow(cv2.cvtColor(result2, cv2.COLOR_BGR2RGB))
    plt.title('Çoklu Yapıştırma')
    plt.axis('off')
    
    # Alfa kanallı yapıştırma simülasyonu
    result3 = background.copy()
    alpha = 0.7
    
    # İlk görüntü için alfa karışımı
    roi1 = result3[50:150, 50:150]
    blended_roi1 = cv2.addWeighted(roi1, 1-alpha, small_img1, alpha, 0)
    result3[50:150, 50:150] = blended_roi1
    
    # İkinci görüntü için alfa karışımı
    roi2 = result3[200:280, 100:220]
    blended_roi2 = cv2.addWeighted(roi2, 1-alpha, small_img2, alpha, 0)
    result3[200:280, 100:220] = blended_roi2
    
    plt.subplot(2, 3, 4)
    plt.imshow(cv2.cvtColor(result3, cv2.COLOR_BGR2RGB))
    plt.title(f'Alfa Karışımlı (α={alpha})')
    plt.axis('off')
    
    # Maske ile yapıştırma
    result4 = background.copy()
    
    # Dairesel maske oluştur
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(mask, (50, 50), 40, 255, -1)
    
    # Maske ile yapıştırma
    roi = result4[50:150, 50:150]
    masked_img = cv2.bitwise_and(small_img1, small_img1, mask=mask)
    mask_inv = cv2.bitwise_not(mask)
    roi_bg = cv2.bitwise_and(roi, roi, mask=mask_inv)
    dst = cv2.add(roi_bg, masked_img)
    result4[50:150, 50:150] = dst
    
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(result4, cv2.COLOR_BGR2RGB))
    plt.title('Maske ile Yapıştırma')
    plt.axis('off')
    
    # Seamless cloning simülasyonu (basit karışım)
    result5 = background.copy()
    
    # Gaussian blur ile yumuşak geçiş
    blurred_img = cv2.GaussianBlur(small_img1, (15, 15), 0)
    
    # Merkez bölgeyi orijinal, kenar bölgeleri bulanık tut
    center_mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(center_mask, (50, 50), 30, 255, -1)
    
    roi = result5[50:150, 50:150]
    
    # Merkez için orijinal görüntü
    center_part = cv2.bitwise_and(small_img1, small_img1, mask=center_mask)
    
    # Kenar için bulanık görüntü
    edge_mask = cv2.bitwise_not(center_mask)
    edge_part = cv2.bitwise_and(blurred_img, blurred_img, mask=edge_mask)
    
    # Birleştir
    combined = cv2.add(center_part, edge_part)
    
    # Alfa karışımı uygula
    final_roi = cv2.addWeighted(roi, 0.3, combined, 0.7, 0)
    result5[50:150, 50:150] = final_roi
    
    plt.subplot(2, 3, 6)
    plt.imshow(cv2.cvtColor(result5, cv2.COLOR_BGR2RGB))
    plt.title('Seamless Karışım')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def piramit_blending():
    """
    Piramit tabanlı görüntü harmanlama
    """
    print("\n--- Piramit Blending ---")
    
    # İki görüntü oluştur
    img1 = np.zeros((256, 256, 3), dtype=np.uint8)
    img2 = np.zeros((256, 256, 3), dtype=np.uint8)
    
    # İlk görüntü - sol yarı
    img1[:, :128] = [255, 0, 0]  # Kırmızı
    img1[:, 128:] = [0, 0, 255]  # Mavi
    
    # İkinci görüntü - üst alt
    img2[:128, :] = [0, 255, 0]  # Yeşil
    img2[128:, :] = [255, 255, 0]  # Sarı
    
    # Basit karışım
    simple_blend = cv2.addWeighted(img1, 0.5, img2, 0.5, 0)
    
    # Gaussian piramit oluşturma fonksiyonu
    def create_gaussian_pyramid(img, levels):
        pyramid = [img.copy()]
        current = img.copy()
        
        for i in range(levels):
            current = cv2.pyrDown(current)
            pyramid.append(current)
        
        return pyramid
    
    # Laplacian piramit oluşturma fonksiyonu
    def create_laplacian_pyramid(gaussian_pyramid):
        laplacian_pyramid = []
        
        for i in range(len(gaussian_pyramid)-1):
            # Bir sonraki seviyeyi büyüt
            expanded = cv2.pyrUp(gaussian_pyramid[i+1])
            
            # Boyut uyumsuzluğunu düzelt
            if expanded.shape[:2] != gaussian_pyramid[i].shape[:2]:
                expanded = cv2.resize(expanded, 
                                    (gaussian_pyramid[i].shape[1], gaussian_pyramid[i].shape[0]))
            
            # Laplacian = Gaussian[i] - expanded(Gaussian[i+1])
            laplacian = cv2.subtract(gaussian_pyramid[i], expanded)
            laplacian_pyramid.append(laplacian)
        
        # En küçük seviyeyi ekle
        laplacian_pyramid.append(gaussian_pyramid[-1])
        
        return laplacian_pyramid
    
    # Piramitları oluştur
    levels = 4
    gaussian_pyramid1 = create_gaussian_pyramid(img1, levels)
    gaussian_pyramid2 = create_gaussian_pyramid(img2, levels)
    
    laplacian_pyramid1 = create_laplacian_pyramid(gaussian_pyramid1)
    laplacian_pyramid2 = create_laplacian_pyramid(gaussian_pyramid2)
    
    # Karışık piramit oluştur
    blended_pyramid = []
    for i in range(len(laplacian_pyramid1)):
        if i < len(laplacian_pyramid1) - 1:
            # Laplacian seviyeleri için ağırlıklı karışım
            blended = cv2.addWeighted(laplacian_pyramid1[i], 0.5, laplacian_pyramid2[i], 0.5, 0)
        else:
            # En küçük seviye için direkt karışım
            blended = cv2.addWeighted(laplacian_pyramid1[i], 0.5, laplacian_pyramid2[i], 0.5, 0)
        
        blended_pyramid.append(blended)
    
    # Piramidi yeniden birleştir
    pyramid_blend = blended_pyramid[-1].copy()
    for i in range(len(blended_pyramid)-2, -1, -1):
        pyramid_blend = cv2.pyrUp(pyramid_blend)
        
        # Boyut uyumsuzluğunu düzelt
        if pyramid_blend.shape[:2] != blended_pyramid[i].shape[:2]:
            pyramid_blend = cv2.resize(pyramid_blend, 
                                     (blended_pyramid[i].shape[1], blended_pyramid[i].shape[0]))
        
        pyramid_blend = cv2.add(pyramid_blend, blended_pyramid[i])
    
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 4, 1)
    plt.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
    plt.title('Görüntü 1')
    plt.axis('off')
    
    plt.subplot(1, 4, 2)
    plt.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
    plt.title('Görüntü 2')
    plt.axis('off')
    
    plt.subplot(1, 4, 3)
    plt.imshow(cv2.cvtColor(simple_blend, cv2.COLOR_BGR2RGB))
    plt.title('Basit Karışım')
    plt.axis('off')
    
    plt.subplot(1, 4, 4)
    plt.imshow(cv2.cvtColor(pyramid_blend.astype(np.uint8), cv2.COLOR_BGR2RGB))
    plt.title('Piramit Karışımı')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """
    Ana fonksiyon - tüm blending ve pasting işlemlerini çalıştırır
    """
    print("=== OpenCV Blending ve Pasting ===\n")
    
    # Temel blending
    img1, img2 = temel_blending()
    
    # Maske ile blending
    maske_ile_blending(img1, img2)
    
    # Görüntü yapıştırma
    goruntu_yapistirma()
    
    # Piramit blending
    piramit_blending()
    
    print("\n=== Blending ve Pasting Tamamlandı ===")

if __name__ == "__main__":
    main()