"""
7. Feature Matching - Özellik Eşleştirme
OpenCV ile SIFT, SURF, ORB gibi feature detection ve matching algoritmları
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def sift_feature_detection():
    """SIFT (Scale-Invariant Feature Transform) özellik tespiti"""
    print("=== SIFT Feature Detection ===\n")
    
    # Test görüntüsü oluştur
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Farklı ölçeklerde şekiller
    cv2.rectangle(img, (50, 50), (150, 150), (255, 255, 255), -1)
    cv2.rectangle(img, (70, 70), (130, 130), (100, 100, 100), -1)
    
    # Daireler
    cv2.circle(img, (250, 100), 50, (255, 255, 255), -1)
    cv2.circle(img, (250, 100), 30, (150, 150, 150), -1)
    cv2.circle(img, (250, 100), 15, (200, 200, 200), -1)
    
    # Köşeli şekil
    points = np.array([[400, 50], [500, 80], [480, 150], [420, 140]], np.int32)
    cv2.fillPoly(img, [points], (255, 255, 255))
    
    # Tekstür benzeri pattern
    for i in range(20, 180, 10):
        for j in range(250, 380, 10):
            if (i + j) % 20 == 0:
                cv2.rectangle(img, (50 + i, j), (55 + i, j + 5), (255, 255, 255), -1)
    
    # Çizgiler ve köşeler
    cv2.line(img, (350, 200), (550, 250), (255, 255, 255), 3)
    cv2.line(img, (350, 300), (550, 250), (255, 255, 255), 3)
    cv2.line(img, (400, 350), (500, 250), (255, 255, 255), 3)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # SIFT detector oluştur
    sift = cv2.SIFT_create()
    
    # Keypoint'leri tespit et
    keypoints = sift.detect(gray, None)
    
    # Keypoint'leri ve descriptorları hesapla
    keypoints, descriptors = sift.compute(gray, keypoints)
    
    plt.figure(figsize=(15, 12))
    
    # Orijinal görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    # SIFT keypoints
    img_sift = cv2.drawKeypoints(img, keypoints, None, 
                                flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    
    plt.subplot(2, 3, 2)
    plt.imshow(cv2.cvtColor(img_sift, cv2.COLOR_BGR2RGB))
    plt.title(f'SIFT Keypoints ({len(keypoints)} adet)')
    plt.axis('off')
    
    # Keypoint özellikleri analizi
    if keypoints:
        # Keypoint'lerin boyut dağılımı
        sizes = [kp.size for kp in keypoints]
        responses = [kp.response for kp in keypoints]
        angles = [kp.angle for kp in keypoints]
        
        plt.subplot(2, 3, 3)
        plt.hist(sizes, bins=20, alpha=0.7, color='blue', label='Size')
        plt.xlabel('Keypoint Size')
        plt.ylabel('Frequency')
        plt.title('SIFT Keypoint Size Distribution')
        plt.legend()
        
        plt.subplot(2, 3, 4)
        plt.hist(responses, bins=20, alpha=0.7, color='green', label='Response')
        plt.xlabel('Response Strength')
        plt.ylabel('Frequency')
        plt.title('SIFT Response Distribution')
        plt.legend()
        
        plt.subplot(2, 3, 5)
        plt.hist(angles, bins=36, alpha=0.7, color='red', label='Angle')
        plt.xlabel('Orientation (degrees)')
        plt.ylabel('Frequency')
        plt.title('SIFT Orientation Distribution')
        plt.legend()
        
        # En güçlü keypoint'leri göster
        strong_keypoints = sorted(keypoints, key=lambda x: x.response, reverse=True)[:10]
        img_strong = img.copy()
        
        for i, kp in enumerate(strong_keypoints):
            x, y = int(kp.pt[0]), int(kp.pt[1])
            size = int(kp.size)
            angle = kp.angle
            
            # Keypoint çember
            cv2.circle(img_strong, (x, y), size//2, (0, 255, 0), 2)
            
            # Yön çizgisi
            end_x = int(x + size//2 * np.cos(np.radians(angle)))
            end_y = int(y + size//2 * np.sin(np.radians(angle)))
            cv2.line(img_strong, (x, y), (end_x, end_y), (0, 0, 255), 2)
            
            # Numara
            cv2.putText(img_strong, str(i+1), (x-5, y-size//2-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        
        plt.subplot(2, 3, 6)
        plt.imshow(cv2.cvtColor(img_strong, cv2.COLOR_BGR2RGB))
        plt.title('En Güçlü 10 SIFT Keypoint')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"SIFT: {len(keypoints)} keypoint tespit edildi")
    if descriptors is not None:
        print(f"Descriptor boyutu: {descriptors.shape}")
        print(f"Ortalama response: {np.mean([kp.response for kp in keypoints]):.4f}")
        print(f"Ortalama size: {np.mean([kp.size for kp in keypoints]):.2f}")
    
    return img, keypoints, descriptors

def orb_feature_detection(img):
    """ORB (Oriented FAST and Rotated BRIEF) özellik tespiti"""
    print("\n--- ORB Feature Detection ---")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # ORB detector oluştur - farklı parametreler
    orb_configs = [
        {'nfeatures': 500, 'scaleFactor': 1.2, 'nlevels': 8},
        {'nfeatures': 1000, 'scaleFactor': 1.5, 'nlevels': 10},
        {'nfeatures': 1500, 'scaleFactor': 2.0, 'nlevels': 12}
    ]
    
    plt.figure(figsize=(15, 10))
    
    # Orijinal görüntü
    plt.subplot(2, 3, 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Orijinal Görüntü')
    plt.axis('off')
    
    orb_results = []
    
    for i, config in enumerate(orb_configs):
        orb = cv2.ORB_create(
            nfeatures=config['nfeatures'],
            scaleFactor=config['scaleFactor'],
            nlevels=config['nlevels']
        )
        
        keypoints = orb.detect(gray, None)
        keypoints, descriptors = orb.compute(gray, keypoints)
        
        orb_results.append((keypoints, descriptors))
        
        # Keypoints göster
        img_orb = cv2.drawKeypoints(img, keypoints, None, color=(0, 255, 0), flags=0)
        
        plt.subplot(2, 3, i + 2)
        plt.imshow(cv2.cvtColor(img_orb, cv2.COLOR_BGR2RGB))
        plt.title(f'ORB Config {i+1}\\n{len(keypoints)} keypoints\\nScale:{config["scaleFactor"]}, Levels:{config["nlevels"]}')
        plt.axis('off')
        
        print(f"ORB Config {i+1}: {len(keypoints)} keypoint")
        if descriptors is not None:
            print(f"  Descriptor shape: {descriptors.shape}")
    
    # ORB vs SIFT karşılaştırması
    sift = cv2.SIFT_create()
    sift_kp = sift.detect(gray, None)
    
    # En iyi ORB konfigürasyonu
    best_orb_kp = orb_results[0][0]  # İlk konfigurasyon
    
    plt.subplot(2, 3, 5)
    
    # Karşılaştırma grafiği
    methods = ['SIFT', 'ORB Config 1', 'ORB Config 2', 'ORB Config 3']
    counts = [len(sift_kp)] + [len(result[0]) for result in orb_results]
    colors = ['red', 'blue', 'green', 'orange']
    
    bars = plt.bar(methods, counts, color=colors, alpha=0.7)
    plt.title('Feature Detection Karşılaştırma')
    plt.ylabel('Keypoint Sayısı')
    plt.xticks(rotation=45)
    
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                str(count), ha='center', va='bottom')
    
    # Algoritma özellikleri
    plt.subplot(2, 3, 6)
    
    comparison_text = [
        "SIFT vs ORB Karşılaştırma:",
        "",
        "SIFT Özellikleri:",
        "• Ölçek değişmez",
        "• Rotasyon değişmez", 
        "• Yüksek kalite",
        "• 128-boyutlu descriptor",
        "• Yavaş",
        "",
        "ORB Özellikleri:",
        "• FAST + BRIEF tabanlı",
        "• Çok hızlı",
        "• 256-bit binary descriptor",
        "• Rotasyon değişmez",
        "• Patent-free",
        "",
        f"Bu görüntüde:",
        f"• SIFT: {len(sift_kp)} keypoint",
        f"• ORB: {counts[1]}-{counts[-1]} keypoint",
    ]
    
    plt.text(0.05, 0.95, '\\n'.join(comparison_text), fontsize=8,
            verticalalignment='top')
    plt.title('Algoritma Karşılaştırması')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return orb_results[0]  # En iyi ORB sonucunu döndür

def feature_matching():
    """İki görüntü arasında feature matching"""
    print("\n--- Feature Matching ---")
    
    # İlk görüntü (referans)
    img1 = np.zeros((300, 400, 3), dtype=np.uint8)
    cv2.rectangle(img1, (50, 50), (150, 150), (255, 255, 255), -1)
    cv2.circle(img1, (250, 100), 40, (255, 255, 255), -1)
    cv2.rectangle(img1, (100, 200), (300, 250), (255, 255, 255), -1)
    
    # İkinci görüntü (transform + gürültü)
    img2 = np.zeros((350, 450, 3), dtype=np.uint8)
    
    # Aynı şekilleri farklı pozisyonlarda ve ölçeklerde
    cv2.rectangle(img2, (100, 80), (220, 200), (255, 255, 255), -1)  # Büyütülmüş kare
    cv2.circle(img2, (300, 150), 35, (255, 255, 255), -1)           # Biraz küçük daire
    cv2.rectangle(img2, (80, 250), (320, 300), (255, 255, 255), -1) # Genişletilmiş dikdörtgen
    
    # Ekstra şekil (sadece img2'de)
    triangle = np.array([[350, 50], [300, 120], [400, 120]], np.int32)
    cv2.fillPoly(img2, [triangle], (255, 255, 255))
    
    # Gürültü ekle
    noise1 = np.random.randint(0, 30, img1.shape, dtype=np.uint8)
    noise2 = np.random.randint(0, 30, img2.shape, dtype=np.uint8)
    img1 = cv2.add(img1, noise1)
    img2 = cv2.add(img2, noise2)
    
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    plt.figure(figsize=(15, 12))
    
    # Görüntüleri göster
    plt.subplot(3, 3, 1)
    plt.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
    plt.title('Görüntü 1 (Referans)')
    plt.axis('off')
    
    plt.subplot(3, 3, 2)
    plt.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
    plt.title('Görüntü 2 (Transformed)')
    plt.axis('off')
    
    # SIFT ile eşleştirme
    sift = cv2.SIFT_create()
    
    kp1, desc1 = sift.detectAndCompute(gray1, None)
    kp2, desc2 = sift.detectAndCompute(gray2, None)
    
    print(f"Görüntü 1: {len(kp1)} SIFT keypoint")
    print(f"Görüntü 2: {len(kp2)} SIFT keypoint")
    
    # FLANN matcher
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    
    if desc1 is not None and desc2 is not None:
        matches = flann.knnMatch(desc1, desc2, k=2)
        
        # Lowe's ratio test ile iyi eşleşmeleri filtrele
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)
        
        print(f"Toplam eşleşme: {len(matches)}")
        print(f"İyi eşleşme (Lowe's test): {len(good_matches)}")
        
        # Eşleşmeleri görselleştir
        img_matches = cv2.drawMatches(img1, kp1, img2, kp2, good_matches, None,
                                     flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        
        plt.subplot(3, 3, 3)
        plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
        plt.title(f'SIFT Matches ({len(good_matches)} iyi eşleşme)')
        plt.axis('off')
        
        # ORB ile eşleştirme
        orb = cv2.ORB_create()
        kp1_orb, desc1_orb = orb.detectAndCompute(gray1, None)
        kp2_orb, desc2_orb = orb.detectAndCompute(gray2, None)
        
        # BFMatcher for ORB (binary descriptors)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        
        if desc1_orb is not None and desc2_orb is not None:
            orb_matches = bf.match(desc1_orb, desc2_orb)
            orb_matches = sorted(orb_matches, key=lambda x: x.distance)
            
            # En iyi N eşleşmeyi al
            good_orb_matches = orb_matches[:len(good_matches)]
            
            img_orb_matches = cv2.drawMatches(img1, kp1_orb, img2, kp2_orb, good_orb_matches, None,
                                             flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            
            plt.subplot(3, 3, 4)
            plt.imshow(cv2.cvtColor(img_orb_matches, cv2.COLOR_BGR2RGB))
            plt.title(f'ORB Matches ({len(good_orb_matches)} eşleşme)')
            plt.axis('off')
            
            print(f"ORB eşleşme sayısı: {len(orb_matches)}")
        
        # Homography hesaplama (SIFT ile)
        if len(good_matches) >= 4:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            
            # RANSAC ile homography hesapla
            homography, mask = cv2.findHomography(src_pts, dst_pts, 
                                                 cv2.RANSAC, 5.0)
            
            if homography is not None:
                # Görüntü 1'in köşelerini görüntü 2'ye project et
                h1, w1 = gray1.shape
                corners1 = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2)
                corners2 = cv2.perspectiveTransform(corners1, homography)
                
                # Project edilen köşeleri çiz
                img2_with_projection = img2.copy()
                cv2.polylines(img2_with_projection, [np.int32(corners2)], True, (0, 255, 0), 3)
                
                plt.subplot(3, 3, 5)
                plt.imshow(cv2.cvtColor(img2_with_projection, cv2.COLOR_BGR2RGB))
                plt.title('Homography Projection')
                plt.axis('off')
                
                # Inlier/outlier analizi
                inliers = np.sum(mask)
                outliers = len(good_matches) - inliers
                
                plt.subplot(3, 3, 6)
                labels = ['Inliers', 'Outliers']
                sizes = [inliers, outliers]
                colors = ['lightgreen', 'lightcoral']
                
                plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%')
                plt.title(f'RANSAC Analizi\\n(Total: {len(good_matches)})')
                
                print(f"Homography bulundu")
                print(f"Inliers: {inliers}, Outliers: {outliers}")
                print(f"Inlier ratio: {inliers/len(good_matches):.2f}")
    
    # Eşleşme kalitesi analizi
    plt.subplot(3, 3, 7)
    
    if good_matches:
        distances = [m.distance for m in good_matches]
        
        plt.hist(distances, bins=20, alpha=0.7, color='blue')
        plt.xlabel('Match Distance')
        plt.ylabel('Frequency')
        plt.title('SIFT Match Distance Distribution')
        plt.axvline(np.mean(distances), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(distances):.2f}')
        plt.legend()
    
    # Keypoint yoğunluğu karşılaştırma
    plt.subplot(3, 3, 8)
    
    # Görüntü alanlarına göre normalize et
    area1 = gray1.shape[0] * gray1.shape[1]
    area2 = gray2.shape[0] * gray2.shape[1]
    
    density1_sift = len(kp1) / area1 * 10000  # per 10k pixels
    density2_sift = len(kp2) / area2 * 10000
    
    density1_orb = len(kp1_orb) / area1 * 10000
    density2_orb = len(kp2_orb) / area2 * 10000
    
    algorithms = ['SIFT\\nImg1', 'SIFT\\nImg2', 'ORB\\nImg1', 'ORB\\nImg2']
    densities = [density1_sift, density2_sift, density1_orb, density2_orb]
    colors = ['red', 'darkred', 'blue', 'darkblue']
    
    bars = plt.bar(algorithms, densities, color=colors, alpha=0.7)
    plt.title('Keypoint Density\\n(per 10k pixels)')
    plt.ylabel('Density')
    
    for bar, density in zip(bars, densities):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{density:.1f}', ha='center', va='bottom')
    
    # Özet istatistikler
    plt.subplot(3, 3, 9)
    
    stats_text = [
        "Feature Matching Özeti:",
        "",
        f"SIFT Keypoints:",
        f"  Img1: {len(kp1)} adet",
        f"  Img2: {len(kp2)} adet",
        f"  Matches: {len(good_matches)} iyi",
        "",
        f"ORB Keypoints:",
        f"  Img1: {len(kp1_orb)} adet", 
        f"  Img2: {len(kp2_orb)} adet",
    ]
    
    if 'orb_matches' in locals():
        stats_text.append(f"  Matches: {len(good_orb_matches)} iyi")
    
    if 'homography' in locals() and homography is not None:
        stats_text.extend([
            "",
            "Homography:",
            f"  Inlier ratio: {inliers/len(good_matches):.2f}",
            f"  Güvenilirlik: {'Yüksek' if inliers/len(good_matches) > 0.5 else 'Düşük'}"
        ])
    
    plt.text(0.05, 0.95, '\\n'.join(stats_text), fontsize=8,
            verticalalignment='top', fontfamily='monospace')
    plt.title('Matching İstatistikleri')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def advanced_feature_matching():
    """Gelişmiş feature matching teknikleri"""
    print("\n--- Gelişmiş Feature Matching ---")
    
    # Döndürülmüş ve ölçeklendirilmiş test görüntüleri
    base_img = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.rectangle(base_img, (50, 50), (150, 100), (255, 255, 255), -1)
    cv2.circle(base_img, (100, 150), 30, (255, 255, 255), -1)
    cv2.line(base_img, (20, 20), (180, 40), (255, 255, 255), 3)
    
    # Transformasyonlar uygula
    center = (100, 100)
    
    # Rotation
    rotation_matrix = cv2.getRotationMatrix2D(center, 30, 1.0)
    img_rotated = cv2.warpAffine(base_img, rotation_matrix, (200, 200))
    
    # Scale + Rotation
    scale_rotation_matrix = cv2.getRotationMatrix2D(center, 45, 1.3)
    img_scaled = cv2.warpAffine(base_img, scale_rotation_matrix, (250, 250))
    
    # Perspective transform
    pts1 = np.float32([[0, 0], [200, 0], [200, 200], [0, 200]])
    pts2 = np.float32([[10, 20], [190, 15], [180, 180], [20, 190]])
    perspective_matrix = cv2.getPerspectiveTransform(pts1, pts2)
    img_perspective = cv2.warpPerspective(base_img, perspective_matrix, (200, 200))
    
    # Test görüntüleri
    test_images = [
        (base_img, 'Original'),
        (img_rotated, 'Rotated 30°'),
        (img_scaled, 'Scaled + Rotated 45°'),
        (img_perspective, 'Perspective Transform')
    ]
    
    plt.figure(figsize=(16, 12))
    
    # Test görüntülerini göster
    for i, (img, title) in enumerate(test_images):
        plt.subplot(3, 4, i + 1)
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title(title)
        plt.axis('off')
    
    # SIFT ile eşleştirme robustluğu testi
    sift = cv2.SIFT_create()
    orb = cv2.ORB_create()
    
    base_gray = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY)
    base_kp_sift, base_desc_sift = sift.detectAndCompute(base_gray, None)
    base_kp_orb, base_desc_orb = orb.detectAndCompute(base_gray, None)
    
    # BF Matcher for SIFT
    bf_sift = cv2.BFMatcher()
    # BF Matcher for ORB
    bf_orb = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    
    match_results = []
    
    for i, (test_img, transform_name) in enumerate(test_images[1:], 1):  # Original hariç
        test_gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
        
        # SIFT eşleştirme
        test_kp_sift, test_desc_sift = sift.detectAndCompute(test_gray, None)
        
        if base_desc_sift is not None and test_desc_sift is not None:
            sift_matches = bf_sift.knnMatch(base_desc_sift, test_desc_sift, k=2)
            
            # Ratio test
            good_sift = []
            for match in sift_matches:
                if len(match) == 2:
                    m, n = match
                    if m.distance < 0.7 * n.distance:
                        good_sift.append(m)
        else:
            good_sift = []
        
        # ORB eşleştirme
        test_kp_orb, test_desc_orb = orb.detectAndCompute(test_gray, None)
        
        if base_desc_orb is not None and test_desc_orb is not None:
            orb_matches = bf_orb.match(base_desc_orb, test_desc_orb)
            good_orb = sorted(orb_matches, key=lambda x: x.distance)[:len(good_sift)]
        else:
            good_orb = []
        
        match_results.append({
            'transform': transform_name,
            'sift_matches': len(good_sift),
            'orb_matches': len(good_orb),
            'sift_kp': len(test_kp_sift) if test_kp_sift else 0,
            'orb_kp': len(test_kp_orb) if test_kp_orb else 0
        })
        
        # Eşleştirme görselleştirme (SIFT)
        if good_sift:
            img_matches = cv2.drawMatches(base_img, base_kp_sift, test_img, test_kp_sift,
                                         good_sift[:20], None, 
                                         flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            
            plt.subplot(3, 4, i + 4)
            plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
            plt.title(f'SIFT Matches: {len(good_sift)}')
            plt.axis('off')
        
        print(f"{transform_name}:")
        print(f"  SIFT: {len(test_kp_sift) if test_kp_sift else 0} kp, {len(good_sift)} matches")
        print(f"  ORB:  {len(test_kp_orb) if test_kp_orb else 0} kp, {len(good_orb)} matches")
    
    # Robustluk karşılaştırması
    plt.subplot(3, 4, 8)
    
    transforms = [result['transform'] for result in match_results]
    sift_matches = [result['sift_matches'] for result in match_results]
    orb_matches = [result['orb_matches'] for result in match_results]
    
    x = np.arange(len(transforms))
    width = 0.35
    
    bars1 = plt.bar(x - width/2, sift_matches, width, label='SIFT', color='red', alpha=0.7)
    bars2 = plt.bar(x + width/2, orb_matches, width, label='ORB', color='blue', alpha=0.7)
    
    plt.xlabel('Transform Type')
    plt.ylabel('Match Count')
    plt.title('Transform Robustness')
    plt.xticks(x, [t.split()[0] for t in transforms], rotation=45)
    plt.legend()
    
    # Bar değerlerini göster
    for bar, value in zip(bars1, sift_matches):
        if value > 0:
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    str(value), ha='center', va='bottom', fontsize=8)
    
    for bar, value in zip(bars2, orb_matches):
        if value > 0:
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    str(value), ha='center', va='bottom', fontsize=8)
    
    # Keypoint stabilite analizi
    plt.subplot(3, 4, 9)
    
    base_sift_count = len(base_kp_sift) if base_kp_sift else 0
    base_orb_count = len(base_kp_orb) if base_kp_orb else 0
    
    sift_stability = [(result['sift_kp'] / base_sift_count if base_sift_count > 0 else 0) 
                     for result in match_results]
    orb_stability = [(result['orb_kp'] / base_orb_count if base_orb_count > 0 else 0) 
                    for result in match_results]
    
    plt.plot(transforms, sift_stability, 'ro-', label='SIFT', linewidth=2)
    plt.plot(transforms, orb_stability, 'bo-', label='ORB', linewidth=2)
    plt.xlabel('Transform')
    plt.ylabel('Keypoint Ratio (vs Original)')
    plt.title('Keypoint Stability')
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Özet analiz
    plt.subplot(3, 4, 10)
    
    analysis_text = [
        "Transform Robustness Analizi:",
        "",
        f"Base image:",
        f"  SIFT: {base_sift_count} keypoints",
        f"  ORB: {base_orb_count} keypoints",
        "",
        "En iyi performans:",
    ]
    
    # En iyi performansları bul
    best_sift_transform = max(match_results, key=lambda x: x['sift_matches'])['transform']
    best_orb_transform = max(match_results, key=lambda x: x['orb_matches'])['transform']
    
    analysis_text.extend([
        f"  SIFT: {best_sift_transform}",
        f"  ORB: {best_orb_transform}",
        "",
        "Genel değerlendirme:",
        f"  SIFT daha robust",
        f"  ORB daha hızlı",
        f"  Rotation: İkisi de iyi",
        f"  Scale: SIFT üstün",
        f"  Perspective: SIFT üstün"
    ])
    
    plt.text(0.05, 0.95, '\\n'.join(analysis_text), fontsize=8,
            verticalalignment='top')
    plt.title('Robustluk Analizi')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """Ana fonksiyon"""
    print("=== OpenCV Feature Matching ===\n")
    
    # SIFT feature detection
    img, sift_kp, sift_desc = sift_feature_detection()
    
    # ORB feature detection  
    orb_kp, orb_desc = orb_feature_detection(img)
    
    # Feature matching
    feature_matching()
    
    # Advanced techniques
    advanced_feature_matching()
    
    print("\n=== Feature Matching Tamamlandı ===")

if __name__ == "__main__":
    main()