"""
Python Script ile Görüntü İşlemleri - Komple Görüntü İşleme Uygulamaları
Bu dosya Python script'i içinde çeşitli görüntü işleme tekniklerini gösterir
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

class GoruntuIsleme:
    """Görüntü işleme sınıfı - çeşitli işlemleri içerir"""
    
    def __init__(self):
        self.goruntu = None
        self.orijinal_goruntu = None
        self.islem_gecmisi = []
    
    def goruntu_yukle(self, dosya_yolu=None):
        """Görüntü yükleme fonksiyonu"""
        if dosya_yolu:
            self.goruntu = cv2.imread(dosya_yolu)
            if self.goruntu is not None:
                self.orijinal_goruntu = self.goruntu.copy()
                print(f"Görüntü yüklendi: {dosya_yolu}")
                print(f"Boyut: {self.goruntu.shape}")
                return True
            else:
                print("Görüntü yüklenemedi!")
                return False
        else:
            # Örnek görüntü oluştur
            self.ornek_goruntu_olustur()
            return True
    
    def ornek_goruntu_olustur(self):
        """Test için örnek görüntü oluştur"""
        print("Örnek görüntü oluşturuluyor...")
        
        # 600x400 boyutunda görüntü
        self.goruntu = np.zeros((400, 600, 3), dtype=np.uint8)
        
        # Arka plan gradient
        for i in range(400):
            for j in range(600):
                self.goruntu[i, j] = [
                    int(100 + 100 * np.sin(i * 0.01)),
                    int(150 + 50 * np.cos(j * 0.01)),
                    int(200 + 55 * np.sin((i + j) * 0.005))
                ]
        
        # Şekiller ekle
        cv2.rectangle(self.goruntu, (50, 50), (200, 150), (255, 100, 50), -1)
        cv2.circle(self.goruntu, (400, 100), 60, (50, 255, 100), -1)
        cv2.ellipse(self.goruntu, (300, 250), (80, 50), 45, 0, 360, (100, 50, 255), -1)
        
        # Üçgen
        triangle = np.array([[450, 200], [500, 300], [400, 300]], np.int32)
        cv2.fillPoly(self.goruntu, [triangle], (255, 255, 100))
        
        # Metin ekle
        cv2.putText(self.goruntu, 'OpenCV Test', (50, 350), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        
        # Gürültü ekle
        gurultu = np.random.normal(0, 25, self.goruntu.shape)
        self.goruntu = np.clip(self.goruntu.astype(np.int16) + gurultu, 0, 255).astype(np.uint8)
        
        self.orijinal_goruntu = self.goruntu.copy()
        self.islem_gecmisi.append("Örnek görüntü oluşturuldu")
    
    def renk_uzayi_donusumleri(self):
        """Çeşitli renk uzayı dönüşümleri"""
        print("\\nRenk uzayı dönüşümleri uygulanıyor...")
        
        if self.goruntu is None:
            print("Önce bir görüntü yükleyin!")
            return
        
        # Farklı renk uzaylarına dönüştür
        rgb = cv2.cvtColor(self.goruntu, cv2.COLOR_BGR2RGB)
        hsv = cv2.cvtColor(self.goruntu, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(self.goruntu, cv2.COLOR_BGR2LAB)
        yuv = cv2.cvtColor(self.goruntu, cv2.COLOR_BGR2YUV)
        gri = cv2.cvtColor(self.goruntu, cv2.COLOR_BGR2GRAY)
        
        # Sonuçları göster
        plt.figure(figsize=(15, 10))
        
        plt.subplot(2, 3, 1)
        plt.imshow(rgb)
        plt.title('RGB')
        plt.axis('off')
        
        plt.subplot(2, 3, 2)
        plt.imshow(hsv)
        plt.title('HSV')
        plt.axis('off')
        
        plt.subplot(2, 3, 3)
        plt.imshow(lab)
        plt.title('LAB')
        plt.axis('off')
        
        plt.subplot(2, 3, 4)
        plt.imshow(yuv)
        plt.title('YUV')
        plt.axis('off')
        
        plt.subplot(2, 3, 5)
        plt.imshow(gri, cmap='gray')
        plt.title('Gri Tonlamalı')
        plt.axis('off')
        
        # HSV kanallarını ayrı göster
        h, s, v = cv2.split(hsv)
        plt.subplot(2, 3, 6)
        combined_hsv = np.hstack([h, s, v])
        plt.imshow(combined_hsv, cmap='gray')
        plt.title('HSV Kanalları (H-S-V)')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        self.islem_gecmisi.append("Renk uzayı dönüşümleri")
    
    def filtreleme_islemleri(self):
        """Çeşitli filtreleme işlemleri"""
        print("\\nFiltreleme işlemleri uygulanıyor...")
        
        if self.goruntu is None:
            print("Önce bir görüntü yükleyin!")
            return
        
        # Farklı filtreler uygula
        ortalama = cv2.blur(self.goruntu, (15, 15))
        gaussian = cv2.GaussianBlur(self.goruntu, (15, 15), 0)
        medyan = cv2.medianBlur(self.goruntu, 15)
        bilateral = cv2.bilateralFilter(self.goruntu, 15, 80, 80)
        
        # Özel kernel ile filtreleme
        kernel_sharpen = np.array([[-1, -1, -1], 
                                  [-1, 9, -1], 
                                  [-1, -1, -1]])
        sharpen = cv2.filter2D(self.goruntu, -1, kernel_sharpen)
        
        # Kenar vurgulama
        kernel_edge = np.array([[-1, -1, -1], 
                               [-1, 8, -1], 
                               [-1, -1, -1]])
        edge_enhance = cv2.filter2D(self.goruntu, -1, kernel_edge)
        
        # Sonuçları göster
        plt.figure(figsize=(20, 12))
        
        plt.subplot(2, 4, 1)
        plt.imshow(cv2.cvtColor(self.goruntu, cv2.COLOR_BGR2RGB))
        plt.title('Orijinal')
        plt.axis('off')
        
        plt.subplot(2, 4, 2)
        plt.imshow(cv2.cvtColor(ortalama, cv2.COLOR_BGR2RGB))
        plt.title('Ortalama Filtre')
        plt.axis('off')
        
        plt.subplot(2, 4, 3)
        plt.imshow(cv2.cvtColor(gaussian, cv2.COLOR_BGR2RGB))
        plt.title('Gaussian Filtre')
        plt.axis('off')
        
        plt.subplot(2, 4, 4)
        plt.imshow(cv2.cvtColor(medyan, cv2.COLOR_BGR2RGB))
        plt.title('Medyan Filtre')
        plt.axis('off')
        
        plt.subplot(2, 4, 5)
        plt.imshow(cv2.cvtColor(bilateral, cv2.COLOR_BGR2RGB))
        plt.title('Bilateral Filtre')
        plt.axis('off')
        
        plt.subplot(2, 4, 6)
        plt.imshow(cv2.cvtColor(sharpen, cv2.COLOR_BGR2RGB))
        plt.title('Keskinleştirme')
        plt.axis('off')
        
        plt.subplot(2, 4, 7)
        plt.imshow(cv2.cvtColor(edge_enhance, cv2.COLOR_BGR2RGB))
        plt.title('Kenar Vurgulama')
        plt.axis('off')
        
        plt.subplot(2, 4, 8)
        # Filtre öncesi/sonrası karşılaştırma
        comparison = np.hstack([self.goruntu[:200, :300], gaussian[:200, :300]])
        plt.imshow(cv2.cvtColor(comparison, cv2.COLOR_BGR2RGB))
        plt.title('Önce/Sonra')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        # En iyi filtreyi seç
        self.goruntu = gaussian
        self.islem_gecmisi.append("Gaussian filtre uygulandı")
    
    def kenar_algilama(self):
        """Kenar algılama işlemleri"""
        print("\\nKenar algılama işlemleri...")
        
        if self.goruntu is None:
            print("Önce bir görüntü yükleyin!")
            return
        
        # Gri tonlamalıya çevir
        gri = cv2.cvtColor(self.goruntu, cv2.COLOR_BGR2GRAY)
        
        # Farklı kenar algılama yöntemleri
        canny = cv2.Canny(gri, 50, 150)
        canny_strong = cv2.Canny(gri, 100, 200)
        
        # Sobel kenar algılama
        sobel_x = cv2.Sobel(gri, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gri, cv2.CV_64F, 0, 1, ksize=3)
        sobel_combined = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # Laplacian
        laplacian = cv2.Laplacian(gri, cv2.CV_64F)
        
        # Scharr
        scharr_x = cv2.Scharr(gri, cv2.CV_64F, 1, 0)
        scharr_y = cv2.Scharr(gri, cv2.CV_64F, 0, 1)
        scharr_combined = np.sqrt(scharr_x**2 + scharr_y**2)
        
        plt.figure(figsize=(15, 10))
        
        plt.subplot(2, 4, 1)
        plt.imshow(gri, cmap='gray')
        plt.title('Orijinal (Gri)')
        plt.axis('off')
        
        plt.subplot(2, 4, 2)
        plt.imshow(canny, cmap='gray')
        plt.title('Canny (50-150)')
        plt.axis('off')
        
        plt.subplot(2, 4, 3)
        plt.imshow(canny_strong, cmap='gray')
        plt.title('Canny (100-200)')
        plt.axis('off')
        
        plt.subplot(2, 4, 4)
        plt.imshow(sobel_combined, cmap='gray')
        plt.title('Sobel')
        plt.axis('off')
        
        plt.subplot(2, 4, 5)
        plt.imshow(sobel_x, cmap='gray')
        plt.title('Sobel X')
        plt.axis('off')
        
        plt.subplot(2, 4, 6)
        plt.imshow(sobel_y, cmap='gray')
        plt.title('Sobel Y')
        plt.axis('off')
        
        plt.subplot(2, 4, 7)
        plt.imshow(np.abs(laplacian), cmap='gray')
        plt.title('Laplacian')
        plt.axis('off')
        
        plt.subplot(2, 4, 8)
        plt.imshow(scharr_combined, cmap='gray')
        plt.title('Scharr')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        self.islem_gecmisi.append("Kenar algılama uygulandı")
    
    def morfolojik_islemler(self):
        """Morfolojik işlemler"""
        print("\\nMorfolojik işlemler...")
        
        if self.goruntu is None:
            print("Önce bir görüntü yükleyin!")
            return
        
        # Binary görüntü oluştur
        gri = cv2.cvtColor(self.goruntu, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gri, 127, 255, cv2.THRESH_BINARY)
        
        # Kerneller
        kernel_3 = np.ones((3, 3), np.uint8)
        kernel_5 = np.ones((5, 5), np.uint8)
        kernel_ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        kernel_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (5, 5))
        
        # Morfolojik işlemler
        erosion = cv2.erode(binary, kernel_3, iterations=1)
        dilation = cv2.dilate(binary, kernel_3, iterations=1)
        opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_5)
        closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_5)
        gradient = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel_3)
        tophat = cv2.morphologyEx(binary, cv2.MORPH_TOPHAT, kernel_5)
        blackhat = cv2.morphologyEx(binary, cv2.MORPH_BLACKHAT, kernel_5)
        
        plt.figure(figsize=(20, 12))
        
        plt.subplot(2, 4, 1)
        plt.imshow(binary, cmap='gray')
        plt.title('Binary Orijinal')
        plt.axis('off')
        
        plt.subplot(2, 4, 2)
        plt.imshow(erosion, cmap='gray')
        plt.title('Erosion (Aşındırma)')
        plt.axis('off')
        
        plt.subplot(2, 4, 3)
        plt.imshow(dilation, cmap='gray')
        plt.title('Dilation (Genişletme)')
        plt.axis('off')
        
        plt.subplot(2, 4, 4)
        plt.imshow(opening, cmap='gray')
        plt.title('Opening')
        plt.axis('off')
        
        plt.subplot(2, 4, 5)
        plt.imshow(closing, cmap='gray')
        plt.title('Closing')
        plt.axis('off')
        
        plt.subplot(2, 4, 6)
        plt.imshow(gradient, cmap='gray')
        plt.title('Gradient')
        plt.axis('off')
        
        plt.subplot(2, 4, 7)
        plt.imshow(tophat, cmap='gray')
        plt.title('Top Hat')
        plt.axis('off')
        
        plt.subplot(2, 4, 8)
        plt.imshow(blackhat, cmap='gray')
        plt.title('Black Hat')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        self.islem_gecmisi.append("Morfolojik işlemler uygulandı")
    
    def histogram_analizi(self):
        """Histogram analizi ve eşitleme"""
        print("\\nHistogram analizi...")
        
        if self.goruntu is None:
            print("Önce bir görüntü yükleyin!")
            return
        
        # Gri tonlamalı görüntü
        gri = cv2.cvtColor(self.goruntu, cv2.COLOR_BGR2GRAY)
        
        # Histogram hesapla
        hist = cv2.calcHist([gri], [0], None, [256], [0, 256])
        
        # Histogram eşitleme
        equalized = cv2.equalizeHist(gri)
        hist_eq = cv2.calcHist([equalized], [0], None, [256], [0, 256])
        
        # CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        clahe_img = clahe.apply(gri)
        hist_clahe = cv2.calcHist([clahe_img], [0], None, [256], [0, 256])
        
        # Renkli görüntü için histogram
        colors = ('b', 'g', 'r')
        
        plt.figure(figsize=(20, 12))
        
        # Gri görüntüler
        plt.subplot(3, 4, 1)
        plt.imshow(gri, cmap='gray')
        plt.title('Orijinal Gri')
        plt.axis('off')
        
        plt.subplot(3, 4, 2)
        plt.plot(hist)
        plt.title('Orijinal Histogram')
        plt.xlabel('Piksel Değeri')
        plt.ylabel('Frekans')
        
        plt.subplot(3, 4, 3)
        plt.imshow(equalized, cmap='gray')
        plt.title('Histogram Eşitlenmiş')
        plt.axis('off')
        
        plt.subplot(3, 4, 4)
        plt.plot(hist_eq)
        plt.title('Eşitlenmiş Histogram')
        plt.xlabel('Piksel Değeri')
        plt.ylabel('Frekans')
        
        plt.subplot(3, 4, 5)
        plt.imshow(clahe_img, cmap='gray')
        plt.title('CLAHE')
        plt.axis('off')
        
        plt.subplot(3, 4, 6)
        plt.plot(hist_clahe)
        plt.title('CLAHE Histogram')
        plt.xlabel('Piksel Değeri')
        plt.ylabel('Frekans')
        
        # Renkli histogram
        plt.subplot(3, 4, 7)
        plt.imshow(cv2.cvtColor(self.goruntu, cv2.COLOR_BGR2RGB))
        plt.title('Renkli Orijinal')
        plt.axis('off')
        
        plt.subplot(3, 4, 8)
        for i, color in enumerate(colors):
            hist_color = cv2.calcHist([self.goruntu], [i], None, [256], [0, 256])
            plt.plot(hist_color, color=color)
        plt.title('Renkli Histogram')
        plt.xlabel('Piksel Değeri')
        plt.ylabel('Frekans')
        
        # İstatistikler
        plt.subplot(3, 4, 9)
        plt.axis('off')
        stats_text = f'''
        Orijinal:
        Ortalama: {np.mean(gri):.1f}
        Std: {np.std(gri):.1f}
        Min: {np.min(gri)}
        Max: {np.max(gri)}
        
        Eşitlenmiş:
        Ortalama: {np.mean(equalized):.1f}
        Std: {np.std(equalized):.1f}
        '''
        plt.text(0.1, 0.5, stats_text, fontsize=10, verticalalignment='center')
        plt.title('İstatistikler')
        
        plt.tight_layout()
        plt.show()
        
        self.islem_gecmisi.append("Histogram analizi yapıldı")
    
    def geometrik_donusumler(self):
        """Geometrik dönüşümler"""
        print("\\nGeometrik dönüşümler...")
        
        if self.goruntu is None:
            print("Önce bir görüntü yükleyin!")
            return
        
        h, w = self.goruntu.shape[:2]
        
        # Döndürme
        M_rotate = cv2.getRotationMatrix2D((w/2, h/2), 30, 1)
        rotated = cv2.warpAffine(self.goruntu, M_rotate, (w, h))
        
        # Ölçekleme
        scaled = cv2.resize(self.goruntu, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_CUBIC)
        
        # Çevirme
        flipped_h = cv2.flip(self.goruntu, 1)  # Yatay
        flipped_v = cv2.flip(self.goruntu, 0)  # Dikey
        
        # Perspektif dönüşümü
        pts1 = np.float32([[50, 50], [w-50, 50], [50, h-50], [w-50, h-50]])
        pts2 = np.float32([[0, 0], [w, 0], [100, h], [w-100, h]])
        M_perspective = cv2.getPerspectiveTransform(pts1, pts2)
        perspective = cv2.warpPerspective(self.goruntu, M_perspective, (w, h))
        
        # Affine dönüşümü
        pts1_affine = np.float32([[50, 50], [200, 50], [50, 200]])
        pts2_affine = np.float32([[10, 100], [200, 50], [100, 250]])
        M_affine = cv2.getAffineTransform(pts1_affine, pts2_affine)
        affine = cv2.warpAffine(self.goruntu, M_affine, (w, h))
        
        plt.figure(figsize=(15, 10))
        
        plt.subplot(2, 4, 1)
        plt.imshow(cv2.cvtColor(self.goruntu, cv2.COLOR_BGR2RGB))
        plt.title('Orijinal')
        plt.axis('off')
        
        plt.subplot(2, 4, 2)
        plt.imshow(cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB))
        plt.title('30° Döndürülmüş')
        plt.axis('off')
        
        plt.subplot(2, 4, 3)
        plt.imshow(cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB))
        plt.title('Ölçeklenmiş (0.7x)')
        plt.axis('off')
        
        plt.subplot(2, 4, 4)
        plt.imshow(cv2.cvtColor(flipped_h, cv2.COLOR_BGR2RGB))
        plt.title('Yatay Çevrilmiş')
        plt.axis('off')
        
        plt.subplot(2, 4, 5)
        plt.imshow(cv2.cvtColor(flipped_v, cv2.COLOR_BGR2RGB))
        plt.title('Dikey Çevrilmiş')
        plt.axis('off')
        
        plt.subplot(2, 4, 6)
        plt.imshow(cv2.cvtColor(perspective, cv2.COLOR_BGR2RGB))
        plt.title('Perspektif Dönüşümü')
        plt.axis('off')
        
        plt.subplot(2, 4, 7)
        plt.imshow(cv2.cvtColor(affine, cv2.COLOR_BGR2RGB))
        plt.title('Affine Dönüşümü')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        self.islem_gecmisi.append("Geometrik dönüşümler uygulandı")
    
    def kontur_analizi(self):
        """Kontur analizi"""
        print("\\nKontur analizi...")
        
        if self.goruntu is None:
            print("Önce bir görüntü yükleyin!")
            return
        
        # Binary görüntü oluştur
        gri = cv2.cvtColor(self.goruntu, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gri, 127, 255, cv2.THRESH_BINARY)
        
        # Konturları bul
        contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Kontur analizi için kopyalar oluştur
        img_contours = self.goruntu.copy()
        img_filled = self.goruntu.copy()
        img_approx = self.goruntu.copy()
        img_hull = self.goruntu.copy()
        
        # Konturları çiz ve analiz et
        for i, contour in enumerate(contours):
            # Alan kontrolü - küçük konturları yoksay
            area = cv2.contourArea(contour)
            if area < 500:
                continue
            
            # Kontur çiz
            cv2.drawContours(img_contours, [contour], -1, (0, 255, 0), 2)
            
            # Dolu kontur
            cv2.fillPoly(img_filled, [contour], (0, 0, 255))
            
            # Kontur yaklaşımı
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            cv2.drawContours(img_approx, [approx], -1, (255, 0, 0), 3)
            
            # Convex hull
            hull = cv2.convexHull(contour)
            cv2.drawContours(img_hull, [hull], -1, (0, 255, 255), 2)
            
            # Bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(img_contours, (x, y), (x+w, y+h), (255, 0, 255), 2)
            
            # Minimum enclosing circle
            (x_c, y_c), radius = cv2.minEnclosingCircle(contour)
            center = (int(x_c), int(y_c))
            radius = int(radius)
            cv2.circle(img_contours, center, radius, (255, 255, 0), 2)
            
            # Kontur özellikleri
            perimeter = cv2.arcLength(contour, True)
            print(f"Kontur {i+1}: Alan={area:.0f}, Çevre={perimeter:.0f}")
        
        plt.figure(figsize=(15, 10))
        
        plt.subplot(2, 3, 1)
        plt.imshow(binary, cmap='gray')
        plt.title('Binary Görüntü')
        plt.axis('off')
        
        plt.subplot(2, 3, 2)
        plt.imshow(cv2.cvtColor(img_contours, cv2.COLOR_BGR2RGB))
        plt.title('Konturlar + Bounding Box + Circle')
        plt.axis('off')
        
        plt.subplot(2, 3, 3)
        plt.imshow(cv2.cvtColor(img_filled, cv2.COLOR_BGR2RGB))
        plt.title('Dolu Konturlar')
        plt.axis('off')
        
        plt.subplot(2, 3, 4)
        plt.imshow(cv2.cvtColor(img_approx, cv2.COLOR_BGR2RGB))
        plt.title('Kontur Yaklaşımı')
        plt.axis('off')
        
        plt.subplot(2, 3, 5)
        plt.imshow(cv2.cvtColor(img_hull, cv2.COLOR_BGR2RGB))
        plt.title('Convex Hull')
        plt.axis('off')
        
        plt.subplot(2, 3, 6)
        plt.imshow(cv2.cvtColor(self.goruntu, cv2.COLOR_BGR2RGB))
        plt.title('Orijinal')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        self.islem_gecmisi.append("Kontur analizi yapıldı")
    
    def rapor_olustur(self):
        """İşlem raporu oluştur"""
        print("\\n" + "="*50)
        print("GÖRÜNTÜ İŞLEME RAPORU")
        print("="*50)
        print(f"Tarih: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        if self.goruntu is not None:
            print(f"Görüntü boyutu: {self.goruntu.shape}")
            print(f"Veri tipi: {self.goruntu.dtype}")
            print(f"Kanal sayısı: {self.goruntu.shape[2] if len(self.goruntu.shape) == 3 else 1}")
        
        print("\\nUygulanan işlemler:")
        for i, islem in enumerate(self.islem_gecmisi, 1):
            print(f"{i}. {islem}")
        
        print("\\nGörüntü istatistikleri:")
        if self.goruntu is not None:
            if len(self.goruntu.shape) == 3:
                for i, kanal in enumerate(['Mavi', 'Yeşil', 'Kırmızı']):
                    print(f"{kanal} kanal - Ort: {np.mean(self.goruntu[:,:,i]):.1f}, "
                          f"Std: {np.std(self.goruntu[:,:,i]):.1f}")
            else:
                print(f"Ortalama: {np.mean(self.goruntu):.1f}")
                print(f"Standart sapma: {np.std(self.goruntu):.1f}")
        
        print("="*50)
    
    def kaydet(self, dosya_adi=None):
        """Görüntüyü kaydet"""
        if self.goruntu is None:
            print("Kaydedilecek görüntü yok!")
            return
        
        if dosya_adi is None:
            dosya_adi = f"islenmis_goruntu_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        
        cv2.imwrite(dosya_adi, self.goruntu)
        print(f"Görüntü kaydedildi: {dosya_adi}")
        self.islem_gecmisi.append(f"Görüntü kaydedildi: {dosya_adi}")

def main():
    """Ana fonksiyon - interaktif menü"""
    print("Python Script ile Görüntü İşlemleri")
    print("=" * 50)
    
    processor = GoruntuIsleme()
    
    while True:
        print("\\n" + "="*50)
        print("MENÜ")
        print("="*50)
        print("1. Görüntü yükle (dosyadan)")
        print("2. Örnek görüntü oluştur")
        print("3. Renk uzayı dönüşümleri")
        print("4. Filtreleme işlemleri")
        print("5. Kenar algılama")
        print("6. Morfolojik işlemler")
        print("7. Histogram analizi")
        print("8. Geometrik dönüşümler")
        print("9. Kontur analizi")
        print("10. Tüm işlemleri uygula")
        print("11. Rapor oluştur")
        print("12. Görüntüyü kaydet")
        print("0. Çıkış")
        
        secim = input("\\nSeçiminizi yapın (0-12): ")
        
        if secim == "0":
            print("Programdan çıkılıyor...")
            break
        elif secim == "1":
            dosya_yolu = input("Dosya yolunu girin: ")
            processor.goruntu_yukle(dosya_yolu)
        elif secim == "2":
            processor.goruntu_yukle()
        elif secim == "3":
            processor.renk_uzayi_donusumleri()
        elif secim == "4":
            processor.filtreleme_islemleri()
        elif secim == "5":
            processor.kenar_algilama()
        elif secim == "6":
            processor.morfolojik_islemler()
        elif secim == "7":
            processor.histogram_analizi()
        elif secim == "8":
            processor.geometrik_donusumler()
        elif secim == "9":
            processor.kontur_analizi()
        elif secim == "10":
            if processor.goruntu is None:
                processor.goruntu_yukle()
            processor.renk_uzayi_donusumleri()
            processor.filtreleme_islemleri()
            processor.kenar_algilama()
            processor.morfolojik_islemler()
            processor.histogram_analizi()
            processor.geometrik_donusumler()
            processor.kontur_analizi()
            print("\\nTüm işlemler tamamlandı!")
        elif secim == "11":
            processor.rapor_olustur()
        elif secim == "12":
            dosya_adi = input("Kayıt dosya adı (boş bırakırsanız otomatik): ")
            if not dosya_adi:
                dosya_adi = None
            processor.kaydet(dosya_adi)
        else:
            print("Geçersiz seçim!")

if __name__ == "__main__":
    main()
