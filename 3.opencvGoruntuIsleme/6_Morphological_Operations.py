"""
6. Morphological Operations - Morfolojik İşlemler
OpenCV ile binary görüntülerde şekil tabanlı işlemler
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def temel_morfolojik_islemler():
    """Temel morfolojik işlemler: erosion, dilation, opening, closing"""
    print("=== Temel Morfolojik İşlemler ===\n")
    
    # Binary örnek görüntü oluştur
    img = np.zeros((300, 400), dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (150, 150), 255, -1)
    cv2.circle(img, (300, 100), 50, 255, -1)
    cv2.ellipse(img, (200, 220), (60, 30), 0, 0, 360, 255, -1)
    
    # Gürültü ekle
    noise_points = [(80, 200), (120, 250), (250, 180), (320, 200)]
    for point in noise_points:
        cv2.circle(img, point, 5, 255, -1)
    
    # Kernel tanımla
    kernel = np.ones((5, 5), np.uint8)
    
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Orijinal Binary Görüntü')
    plt.axis('off')
    
    # Erosion - aşındırma
    erosion = cv2.erode(img, kernel, iterations=1)
    plt.subplot(2, 3, 2)
    plt.imshow(erosion, cmap='gray')
    plt.title('Erosion (Aşındırma)')
    plt.axis('off')
    
    # Dilation - genişletme
    dilation = cv2.dilate(img, kernel, iterations=1)
    plt.subplot(2, 3, 3)
    plt.imshow(dilation, cmap='gray')
    plt.title('Dilation (Genişletme)')
    plt.axis('off')
    
    # Opening - önce erosion sonra dilation
    opening = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
    plt.subplot(2, 3, 4)
    plt.imshow(opening, cmap='gray')
    plt.title('Opening (Gürültü Temizleme)')
    plt.axis('off')
    
    # Closing - önce dilation sonra erosion  
    closing = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
    plt.subplot(2, 3, 5)
    plt.imshow(closing, cmap='gray')
    plt.title('Closing (Boşluk Doldurma)')
    plt.axis('off')
    
    # Gradient - dilation - erosion
    gradient = cv2.morphologyEx(img, cv2.MORPH_GRADIENT, kernel)
    plt.subplot(2, 3, 6)
    plt.imshow(gradient, cmap='gray')
    plt.title('Morphological Gradient')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return img

def kernel_sekilleri():
    """Farklı kernel şekilleri ve etkileri"""
    print("\n--- Farklı Kernel Şekilleri ---")
    
    # Test görüntüsü
    img = np.zeros((200, 300), dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (120, 120), 255, -1)
    cv2.circle(img, (200, 100), 40, 255, -1)
    
    # Farklı kernel tipleri
    kernels = {
        'Rectangular': cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)),
        'Elliptical': cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        'Cross': cv2.getStructuringElement(cv2.MORPH_CROSS, (7, 7)),
        'Custom L': np.array([[0,0,1], [0,1,1], [1,1,1]], dtype=np.uint8)
    }
    
    plt.figure(figsize=(16, 8))
    
    plt.subplot(2, 5, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Orijinal')
    plt.axis('off')
    
    for i, (name, kernel) in enumerate(kernels.items(), 2):
        # Opening işlemi uygula
        result = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
        
        plt.subplot(2, 5, i)
        plt.imshow(result, cmap='gray')
        plt.title(f'Opening - {name}')
        plt.axis('off')
        
        # Kernel'i görselleştir
        plt.subplot(2, 5, i+4)
        plt.imshow(kernel*255, cmap='gray')
        plt.title(f'{name} Kernel')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def ileri_morfolojik_islemler():
    """İleri seviye morfolojik işlemler"""
    print("\n--- İleri Morfolojik İşlemler ---")
    
    # Karmaşık binary görüntü oluştur
    img = np.zeros((300, 400), dtype=np.uint8)
    
    # Ana şekiller
    cv2.rectangle(img, (50, 50), (150, 150), 255, -1)
    cv2.circle(img, (300, 100), 60, 255, -1)
    
    # İç boşluklar
    cv2.rectangle(img, (80, 80), (120, 120), 0, -1)
    cv2.circle(img, (300, 100), 30, 0, -1)
    
    # Bağlantı çizgileri
    cv2.line(img, (150, 100), (240, 100), 255, 10)
    cv2.line(img, (200, 50), (200, 250), 255, 8)
    
    kernel = np.ones((5, 5), np.uint8)
    
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 4, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Karmaşık Binary Görüntü')
    plt.axis('off')
    
    # Top Hat - orijinal - opening
    tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
    plt.subplot(2, 4, 2)
    plt.imshow(tophat, cmap='gray')
    plt.title('Top Hat')
    plt.axis('off')
    
    # Black Hat - closing - orijinal
    blackhat = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, kernel)
    plt.subplot(2, 4, 3)
    plt.imshow(blackhat, cmap='gray')
    plt.title('Black Hat')
    plt.axis('off')
    
    # Hit-or-Miss transform
    hit_miss_kernel = np.array([[-1, -1, -1],
                               [-1,  1, -1],  
                               [-1, -1, -1]], dtype=np.int8)
    hit_miss = cv2.morphologyEx(img, cv2.MORPH_HITMISS, hit_miss_kernel)
    plt.subplot(2, 4, 4)
    plt.imshow(hit_miss, cmap='gray')
    plt.title('Hit-or-Miss')
    plt.axis('off')
    
    # Skeletonization (thinning simulation)
    skeleton = img.copy()
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    
    # Basitleştirilmiş skeletonization
    for _ in range(5):
        skeleton = cv2.erode(skeleton, element)
    
    plt.subplot(2, 4, 5)
    plt.imshow(skeleton, cmap='gray')
    plt.title('Skeleton (Basit)')
    plt.axis('off')
    
    # Boundary extraction
    boundary = img - cv2.erode(img, kernel)
    plt.subplot(2, 4, 6)
    plt.imshow(boundary, cmap='gray')
    plt.title('Boundary Extraction')
    plt.axis('off')
    
    # Hole filling simulation
    filled = img.copy()
    filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    plt.subplot(2, 4, 7)
    plt.imshow(filled, cmap='gray')
    plt.title('Hole Filling')
    plt.axis('off')
    
    # Connected component labeling
    num_labels, labels = cv2.connectedComponents(img)
    label_img = np.uint8(255 * labels / np.max(labels))
    plt.subplot(2, 4, 8)
    plt.imshow(label_img, cmap='jet')
    plt.title(f'Connected Components ({num_labels-1})')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """Ana fonksiyon"""
    print("=== OpenCV Morphological Operations ===\n")
    
    img = temel_morfolojik_islemler()
    kernel_sekilleri()
    ileri_morfolojik_islemler()
    
    print("\n=== Morphological Operations Tamamlandı ===")

if __name__ == "__main__":
    main()