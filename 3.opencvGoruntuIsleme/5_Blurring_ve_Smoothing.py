"""
5. Blurring ve Smoothing - Bulanıklaştırma ve Yumuşatma İşlemleri  
OpenCV ile farklı filtreleme teknikleri ve gürültü azaltma yöntemleri
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def temel_blurring():
    """
    Temel bulanıklaştırma işlemleri
    """
    print("=== Temel Blurring İşlemleri ===\n")
    
    # Görüntü okuma veya oluşturma
    img = cv2.imread('kopek.jpg')
    
    if img is None:
        print("Görüntü bulunamadı! Örnek görüntü oluşturuluyor...")
        # Detaylı örnek görüntü oluştur
        img = np.zeros((300, 400, 3), dtype=np.uint8)
        
        # Keskin kenarlar ve detaylar
        cv2.rectangle(img, (50, 50), (150, 150), (255, 100, 100), -1)
        cv2.rectangle(img, (200, 50), (300, 150), (100, 255, 100), -1)
        cv2.circle(img, (125, 225), 50, (100, 100, 255), -1)
        cv2.circle(img, (275, 225), 30, (255, 255, 100), -1)
        
        # Çizgiler ve detaylar
        for i in range(10, 390, 20):
            cv2.line(img, (i, 280), (i, 299), (255, 255, 255), 2)
        
        # Text ekle
        cv2.putText(img, 'BLUR TEST', (80, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    plt.figure(figsize=(15, 12))
    
    # Orijinal görüntü
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    # Average/Box Blur
    avg_blur = cv2.blur(img, (15, 15))
    plt.subplot(3, 3, 2)
    plt.imshow(cv2.cvtColor(avg_blur, cv2.COLOR_BGR2RGB))
    plt.title('Average Blur (15x15)')
    plt.axis('off')
    
    # Gaussian Blur
    gaussian_blur = cv2.GaussianBlur(img, (15, 15), 0)
    plt.subplot(3, 3, 3)
    plt.imshow(cv2.cvtColor(gaussian_blur, cv2.COLOR_BGR2RGB))
    plt.title('Gaussian Blur (15x15)')
    plt.axis('off')
    
    # Median Blur
    median_blur = cv2.medianBlur(img, 15)
    plt.subplot(3, 3, 4)
    plt.imshow(cv2.cvtColor(median_blur, cv2.COLOR_BGR2RGB))
    plt.title('Median Blur (15)')
    plt.axis('off')
    
    # Bilateral Filter
    bilateral = cv2.bilateralFilter(img, 15, 50, 50)
    plt.subplot(3, 3, 5)
    plt.imshow(cv2.cvtColor(bilateral, cv2.COLOR_BGR2RGB))
    plt.title('Bilateral Filter')
    plt.axis('off')
    
    # Farklı kernel boyutları ile Gaussian
    gaussian_small = cv2.GaussianBlur(img, (5, 5), 0)
    gaussian_large = cv2.GaussianBlur(img, (35, 35), 0)
    
    plt.subplot(3, 3, 6)
    plt.imshow(cv2.cvtColor(gaussian_small, cv2.COLOR_BGR2RGB))
    plt.title('Gaussian Blur (5x5)')
    plt.axis('off')
    
    plt.subplot(3, 3, 7)
    plt.imshow(cv2.cvtColor(gaussian_large, cv2.COLOR_BGR2RGB))
    plt.title('Gaussian Blur (35x35)')
    plt.axis('off')
    
    # Karşılaştırma - aynı kernel boyutu
    comparison = np.hstack((avg_blur, gaussian_blur, median_blur))
    plt.subplot(3, 3, 8)
    plt.imshow(cv2.cvtColor(comparison, cv2.COLOR_BGR2RGB))
    plt.title('Karşılaştırma: Average | Gaussian | Median')
    plt.axis('off')
    
    # Motion Blur simülasyonu
    kernel_motion = np.zeros((15, 15))
    kernel_motion[int((15-1)/2), :] = np.ones(15)
    kernel_motion = kernel_motion / 15
    motion_blur = cv2.filter2D(img, -1, kernel_motion)
    
    plt.subplot(3, 3, 9)
    plt.imshow(cv2.cvtColor(motion_blur, cv2.COLOR_BGR2RGB))
    plt.title('Motion Blur (Yatay)')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return img

def gaussian_blur_detayli(img):
    """
    Gaussian blur ile detaylı çalışma
    """
    print("\n--- Gaussian Blur Detaylı İnceleme ---")
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal
    plt.subplot(2, 4, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal')
    plt.axis('off')
    
    # Farklı kernel boyutları
    kernel_sizes = [(5, 5), (15, 15), (31, 31)]
    sigma_values = [0, 5, 10]
    
    for i, ksize in enumerate(kernel_sizes):
        blur = cv2.GaussianBlur(img, ksize, 0)
        plt.subplot(2, 4, i+2)
        plt.imshow(cv2.cvtColor(blur, cv2.COLOR_BGR2RGB))
        plt.title(f'Kernel: {ksize[0]}x{ksize[1]}')
        plt.axis('off')
    
    # Farklı sigma değerleri (sabit kernel: 21x21)
    for i, sigma in enumerate(sigma_values):
        blur = cv2.GaussianBlur(img, (21, 21), sigma)
        plt.subplot(2, 4, i+5)
        plt.imshow(cv2.cvtColor(blur, cv2.COLOR_BGR2RGB))
        plt.title(f'Sigma: {sigma}')
        plt.axis('off')
    
    # Gaussian kernel'i görselleştir
    plt.subplot(2, 4, 8)
    kernel_size = 31
    sigma = 5
    ax = np.arange(-kernel_size//2 + 1, kernel_size//2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel = kernel / np.sum(kernel)
    
    plt.imshow(kernel, cmap='hot')
    plt.title('Gaussian Kernel')
    plt.colorbar()
    
    plt.tight_layout()
    plt.show()

def gurultu_azaltma(img):
    """
    Gürültü azaltma teknikleri
    """
    print("\n--- Gürültü Azaltma Teknikleri ---")
    
    # Farklı türde gürültüler ekle
    # Salt and pepper gürültüsü
    noise_sp = np.random.random(img.shape[:2])
    img_sp = img.copy()
    img_sp[noise_sp < 0.05] = 0      # Salt (siyah noktalar)
    img_sp[noise_sp > 0.95] = 255    # Pepper (beyaz noktalar)
    
    # Gaussian gürültüsü
    noise_gaussian = np.random.normal(0, 25, img.shape)
    img_gaussian_noise = np.clip(img.astype(np.int16) + noise_gaussian, 0, 255).astype(np.uint8)
    
    # Uniform gürültüsü
    noise_uniform = np.random.uniform(-30, 30, img.shape)
    img_uniform_noise = np.clip(img.astype(np.int16) + noise_uniform, 0, 255).astype(np.uint8)
    
    plt.figure(figsize=(16, 12))
    
    # Orijinal ve gürültülü görüntüler
    plt.subplot(3, 4, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    plt.subplot(3, 4, 2)
    plt.imshow(cv2.cvtColor(img_sp, cv2.COLOR_BGR2RGB))
    plt.title('Salt & Pepper Gürültüsü')
    plt.axis('off')
    
    plt.subplot(3, 4, 3)
    plt.imshow(cv2.cvtColor(img_gaussian_noise, cv2.COLOR_BGR2RGB))
    plt.title('Gaussian Gürültüsü')
    plt.axis('off')
    
    plt.subplot(3, 4, 4)
    plt.imshow(cv2.cvtColor(img_uniform_noise, cv2.COLOR_BGR2RGB))
    plt.title('Uniform Gürültüsü')
    plt.axis('off')
    
    # Salt & Pepper için filtreleme
    # Median filter - salt & pepper için en iyi
    sp_median = cv2.medianBlur(img_sp, 5)
    sp_gaussian = cv2.GaussianBlur(img_sp, (5, 5), 0)
    sp_bilateral = cv2.bilateralFilter(img_sp, 9, 75, 75)
    
    plt.subplot(3, 4, 5)
    plt.imshow(cv2.cvtColor(sp_median, cv2.COLOR_BGR2RGB))
    plt.title('S&P - Median Filter')
    plt.axis('off')
    
    plt.subplot(3, 4, 6)
    plt.imshow(cv2.cvtColor(sp_gaussian, cv2.COLOR_BGR2RGB))
    plt.title('S&P - Gaussian Filter')
    plt.axis('off')
    
    plt.subplot(3, 4, 7)
    plt.imshow(cv2.cvtColor(sp_bilateral, cv2.COLOR_BGR2RGB))
    plt.title('S&P - Bilateral Filter')
    plt.axis('off')
    
    # Gaussian gürültüsü için filtreleme
    gauss_gaussian = cv2.GaussianBlur(img_gaussian_noise, (5, 5), 0)
    gauss_median = cv2.medianBlur(img_gaussian_noise, 5)
    gauss_bilateral = cv2.bilateralFilter(img_gaussian_noise, 9, 75, 75)
    
    plt.subplot(3, 4, 9)
    plt.imshow(cv2.cvtColor(gauss_gaussian, cv2.COLOR_BGR2RGB))
    plt.title('Gaussian Noise - Gaussian Filter')
    plt.axis('off')
    
    plt.subplot(3, 4, 10)
    plt.imshow(cv2.cvtColor(gauss_median, cv2.COLOR_BGR2RGB))
    plt.title('Gaussian Noise - Median Filter')
    plt.axis('off')
    
    plt.subplot(3, 4, 11)
    plt.imshow(cv2.cvtColor(gauss_bilateral, cv2.COLOR_BGR2RGB))
    plt.title('Gaussian Noise - Bilateral Filter')
    plt.axis('off')
    
    # Non-local means denoising
    try:
        nlm_denoised = cv2.fastNlMeansDenoisingColored(img_gaussian_noise, None, 10, 10, 7, 21)
        plt.subplot(3, 4, 12)
        plt.imshow(cv2.cvtColor(nlm_denoised, cv2.COLOR_BGR2RGB))
        plt.title('Non-Local Means')
        plt.axis('off')
    except:
        plt.subplot(3, 4, 12)
        plt.text(0.5, 0.5, 'NLM Not Available', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Non-Local Means')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def ozel_filtreler(img):
    """
    Özel filtre kernelleri ve custom smoothing
    """
    print("\n--- Özel Filtreler ve Custom Kerneller ---")
    
    plt.figure(figsize=(16, 12))
    
    # Orijinal
    plt.subplot(3, 4, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    # Box filter (Average)
    box_kernel = np.ones((7, 7), np.float32) / 49
    box_filtered = cv2.filter2D(img, -1, box_kernel)
    
    plt.subplot(3, 4, 2)
    plt.imshow(cv2.cvtColor(box_filtered, cv2.COLOR_BGR2RGB))
    plt.title('Box Filter (7x7)')
    plt.axis('off')
    
    # Weighted average (merkez daha ağırlıklı)
    weighted_kernel = np.array([[1, 2, 1],
                               [2, 4, 2],
                               [1, 2, 1]], np.float32) / 16
    weighted_filtered = cv2.filter2D(img, -1, weighted_kernel)
    
    plt.subplot(3, 4, 3)
    plt.imshow(cv2.cvtColor(weighted_filtered, cv2.COLOR_BGR2RGB))
    plt.title('Weighted Average')
    plt.axis('off')
    
    # Circular kernel
    circular_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)).astype(np.float32)
    circular_kernel = circular_kernel / np.sum(circular_kernel)
    circular_filtered = cv2.filter2D(img, -1, circular_kernel)
    
    plt.subplot(3, 4, 4)
    plt.imshow(cv2.cvtColor(circular_filtered, cv2.COLOR_BGR2RGB))
    plt.title('Circular Kernel')
    plt.axis('off')
    
    # Motion blur - yatay
    motion_h_kernel = np.zeros((1, 15))
    motion_h_kernel[0, :] = np.ones(15)
    motion_h_kernel = motion_h_kernel / 15
    motion_h = cv2.filter2D(img, -1, motion_h_kernel)
    
    plt.subplot(3, 4, 5)
    plt.imshow(cv2.cvtColor(motion_h, cv2.COLOR_BGR2RGB))
    plt.title('Motion Blur - Yatay')
    plt.axis('off')
    
    # Motion blur - dikey
    motion_v_kernel = np.zeros((15, 1))
    motion_v_kernel[:, 0] = np.ones(15)
    motion_v_kernel = motion_v_kernel / 15
    motion_v = cv2.filter2D(img, -1, motion_v_kernel)
    
    plt.subplot(3, 4, 6)
    plt.imshow(cv2.cvtColor(motion_v, cv2.COLOR_BGR2RGB))
    plt.title('Motion Blur - Dikey')
    plt.axis('off')
    
    # Motion blur - çapraz
    motion_d_kernel = np.eye(11, dtype=np.float32)
    motion_d_kernel = motion_d_kernel / 11
    motion_d = cv2.filter2D(img, -1, motion_d_kernel)
    
    plt.subplot(3, 4, 7)
    plt.imshow(cv2.cvtColor(motion_d, cv2.COLOR_BGR2RGB))
    plt.title('Motion Blur - Çapraz')
    plt.axis('off')
    
    # Emboss filter
    emboss_kernel = np.array([[-2, -1, 0],
                             [-1,  1, 1],
                             [ 0,  1, 2]], np.float32)
    emboss = cv2.filter2D(img, -1, emboss_kernel)
    emboss = cv2.convertScaleAbs(emboss)
    
    plt.subplot(3, 4, 8)
    plt.imshow(cv2.cvtColor(emboss, cv2.COLOR_BGR2RGB))
    plt.title('Emboss Filter')
    plt.axis('off')
    
    # Sharpen filter (inverse of blur)
    sharpen_kernel = np.array([[ 0, -1,  0],
                              [-1,  5, -1],
                              [ 0, -1,  0]], np.float32)
    sharpened = cv2.filter2D(img, -1, sharpen_kernel)
    
    plt.subplot(3, 4, 9)
    plt.imshow(cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB))
    plt.title('Sharpen Filter')
    plt.axis('off')
    
    # Edge preserving filter (bilateral benzeri)
    # Recursive filtering simulation
    recursive = cv2.bilateralFilter(img, 15, 80, 80)
    recursive = cv2.bilateralFilter(recursive, 15, 80, 80)
    
    plt.subplot(3, 4, 10)
    plt.imshow(cv2.cvtColor(recursive, cv2.COLOR_BGR2RGB))
    plt.title('Recursive Bilateral')
    plt.axis('off')
    
    # Anisotropic diffusion simulation (iterative bilateral)
    anisotropic = img.copy().astype(np.float32)
    for i in range(5):
        anisotropic = cv2.bilateralFilter(anisotropic.astype(np.uint8), 5, 20, 20).astype(np.float32)
    
    plt.subplot(3, 4, 11)
    plt.imshow(cv2.cvtColor(anisotropic.astype(np.uint8), cv2.COLOR_BGR2RGB))
    plt.title('Anisotropic Diffusion')
    plt.axis('off')
    
    # Kernelleri görselleştir
    plt.subplot(3, 4, 12)
    
    # Farklı kernelleri yan yana göster
    kernels_display = np.zeros((50, 200))
    
    # Box kernel
    box_display = np.ones((10, 10)) * 255
    kernels_display[5:15, 10:20] = box_display
    
    # Gaussian approximation
    gauss_approx = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) * 20
    kernels_display[25:28, 10:13] = gauss_approx
    
    # Sharpen kernel
    sharp_display = np.array([[0, 50, 0], [50, 255, 50], [0, 50, 0]])
    kernels_display[5:8, 50:53] = sharp_display
    
    plt.imshow(kernels_display, cmap='gray')
    plt.title('Filter Kernelleri')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def bilateral_filter_detayli(img):
    """
    Bilateral filter'ın detaylı incelenmesi
    """
    print("\n--- Bilateral Filter Detaylı İnceleme ---")
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal
    plt.subplot(2, 4, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal')
    plt.axis('off')
    
    # Gaussian blur (karşılaştırma için)
    gaussian = cv2.GaussianBlur(img, (15, 15), 0)
    plt.subplot(2, 4, 2)
    plt.imshow(cv2.cvtColor(gaussian, cv2.COLOR_BGR2RGB))
    plt.title('Gaussian Blur')
    plt.axis('off')
    
    # Bilateral - farklı parametreler
    bilateral_params = [
        (9, 50, 50, 'Standart'),
        (9, 20, 20, 'Düşük Sigma'),
        (9, 100, 100, 'Yüksek Sigma'),
        (15, 50, 50, 'Büyük Kernel'),
        (5, 50, 50, 'Küçük Kernel')
    ]
    
    for i, (d, sigma_color, sigma_space, title) in enumerate(bilateral_params):
        bilateral = cv2.bilateralFilter(img, d, sigma_color, sigma_space)
        plt.subplot(2, 4, i+3)
        plt.imshow(cv2.cvtColor(bilateral, cv2.COLOR_BGR2RGB))
        plt.title(f'{title}\n(d={d}, σc={sigma_color}, σs={sigma_space})')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Bilateral vs Gaussian karşılaştırması - edge preservation
    plt.figure(figsize=(12, 4))
    
    # Keskin kenarları olan test görüntüsü oluştur
    test_img = np.zeros((200, 300, 3), dtype=np.uint8)
    cv2.rectangle(test_img, (50, 50), (150, 150), (255, 255, 255), -1)
    cv2.rectangle(test_img, (100, 100), (200, 180), (128, 128, 128), -1)
    
    # Gürültü ekle
    noise = np.random.normal(0, 20, test_img.shape)
    noisy_test = np.clip(test_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    plt.subplot(1, 4, 1)
    plt.imshow(cv2.cvtColor(noisy_test, cv2.COLOR_BGR2RGB))
    plt.title('Gürültülü Test Görüntüsü')
    plt.axis('off')
    
    plt.subplot(1, 4, 2)
    gaussian_test = cv2.GaussianBlur(noisy_test, (15, 15), 0)
    plt.imshow(cv2.cvtColor(gaussian_test, cv2.COLOR_BGR2RGB))
    plt.title('Gaussian Blur\n(Kenarlar Bulanık)')
    plt.axis('off')
    
    plt.subplot(1, 4, 3)
    bilateral_test = cv2.bilateralFilter(noisy_test, 15, 80, 80)
    plt.imshow(cv2.cvtColor(bilateral_test, cv2.COLOR_BGR2RGB))
    plt.title('Bilateral Filter\n(Kenarlar Korundu)')
    plt.axis('off')
    
    # Kenar farkını göster
    edges_gaussian = cv2.Canny(cv2.cvtColor(gaussian_test, cv2.COLOR_BGR2GRAY), 50, 150)
    edges_bilateral = cv2.Canny(cv2.cvtColor(bilateral_test, cv2.COLOR_BGR2GRAY), 50, 150)
    
    plt.subplot(1, 4, 4)
    edge_comparison = np.hstack((edges_gaussian, edges_bilateral))
    plt.imshow(edge_comparison, cmap='gray')
    plt.title('Kenar Karşılaştırma\nGaussian | Bilateral')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """
    Ana fonksiyon - tüm blurring ve smoothing işlemlerini çalıştırır
    """
    print("=== OpenCV Blurring ve Smoothing ===\n")
    
    # Temel blurring işlemleri
    img = temel_blurring()
    
    # Gaussian blur detaylı
    gaussian_blur_detayli(img)
    
    # Gürültü azaltma
    gurultu_azaltma(img)
    
    # Özel filtreler
    ozel_filtreler(img)
    
    # Bilateral filter detaylı
    bilateral_filter_detayli(img)
    
    print("\n=== Blurring ve Smoothing Tamamlandı ===")

if __name__ == "__main__":
    main()