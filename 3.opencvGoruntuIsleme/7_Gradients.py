"""
7. Gradients - Gradyan Hesaplamaları ve Kenar Tespiti
OpenCV ile gradyan operatörleri ve kenar tespit teknikleri
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def temel_gradyan_operatorleri():
    """Temel gradyan operatörleri: Sobel, Scharr, Laplacian"""
    print("=== Temel Gradyan Operatörleri ===\n")
    
    # Görüntü okuma veya oluşturma
    img = cv2.imread('kopek.jpg')
    if img is None:
        # Test görüntüsü oluştur
        img = np.zeros((300, 400, 3), dtype=np.uint8)
        cv2.rectangle(img, (50, 50), (200, 200), (255, 255, 255), -1)
        cv2.circle(img, (300, 150), 80, (128, 128, 128), -1)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(2, 4, 1)
    plt.imshow(gray, cmap='gray')
    plt.title('Orijinal Gri Görüntü')
    plt.axis('off')
    
    # Sobel X (Dikey kenarlar)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
    plt.subplot(2, 4, 2)
    plt.imshow(np.abs(sobelx), cmap='gray')
    plt.title('Sobel X (Dikey Kenarlar)')
    plt.axis('off')
    
    # Sobel Y (Yatay kenarlar)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
    plt.subplot(2, 4, 3)
    plt.imshow(np.abs(sobely), cmap='gray')
    plt.title('Sobel Y (Yatay Kenarlar)')
    plt.axis('off')
    
    # Sobel Magnitude
    sobel_mag = np.sqrt(sobelx**2 + sobely**2)
    plt.subplot(2, 4, 4)
    plt.imshow(sobel_mag, cmap='gray')
    plt.title('Sobel Magnitude')
    plt.axis('off')
    
    # Laplacian
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    plt.subplot(2, 4, 5)
    plt.imshow(np.abs(laplacian), cmap='gray')
    plt.title('Laplacian')
    plt.axis('off')
    
    # Canny Edge Detection
    edges = cv2.Canny(gray, 50, 150)
    plt.subplot(2, 4, 6)
    plt.imshow(edges, cmap='gray')
    plt.title('Canny Edges')
    plt.axis('off')
    
    # Scharr X
    scharrx = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
    plt.subplot(2, 4, 7)
    plt.imshow(np.abs(scharrx), cmap='gray')
    plt.title('Scharr X')
    plt.axis('off')
    
    # Scharr Y
    scharry = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
    plt.subplot(2, 4, 8)
    plt.imshow(np.abs(scharry), cmap='gray')
    plt.title('Scharr Y')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return gray

def canny_detayli_inceleme(gray):
    """Canny kenar tespitinin detaylı incelenmesi"""
    print("\n--- Canny Edge Detection Detaylı ---")
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal
    plt.subplot(2, 4, 1)
    plt.imshow(gray, cmap='gray')
    plt.title('Orijinal')
    plt.axis('off')
    
    # Farklı threshold değerleri
    threshold_pairs = [(50, 150), (30, 100), (100, 200), (20, 60)]
    
    for i, (low, high) in enumerate(threshold_pairs):
        edges = cv2.Canny(gray, low, high)
        plt.subplot(2, 4, i+2)
        plt.imshow(edges, cmap='gray')
        plt.title(f'Canny ({low}, {high})')
        plt.axis('off')
    
    # Blur + Canny
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges_blur = cv2.Canny(blurred, 50, 150)
    plt.subplot(2, 4, 6)
    plt.imshow(edges_blur, cmap='gray')
    plt.title('Blur + Canny')
    plt.axis('off')
    
    # Dilated edges
    edges_dilated = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3,3), np.uint8))
    plt.subplot(2, 4, 7)
    plt.imshow(edges_dilated, cmap='gray')
    plt.title('Dilated Edges')
    plt.axis('off')
    
    # Histogram
    plt.subplot(2, 4, 8)
    plt.hist(gray.ravel(), 256, [0, 256], color='black')
    plt.title('Histogram')
    plt.xlabel('Pixel Value')
    plt.ylabel('Frequency')
    
    plt.tight_layout()
    plt.show()

def main():
    """Ana fonksiyon"""
    print("=== OpenCV Gradients ===\n")
    
    gray = temel_gradyan_operatorleri()
    canny_detayli_inceleme(gray)
    
    print("\n=== Gradients Tamamlandı ===")

if __name__ == "__main__":
    main()