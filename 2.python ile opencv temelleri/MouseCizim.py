"""
Mouse Çizim - OpenCV ile Mouse Etkileşimi
Bu dosya mouse olaylarını kullanarak çizim yapma örneklerini gösterir
"""

import cv2
import numpy as np

# Global değişkenler
drawing = False
mode = True  # True ise dikdörtgen, False ise daire
ix, iy = -1, -1
current_tool = 'rectangle'
current_color = (255, 0, 0)  # Mavi
thickness = 2

def mouse_cizim_temel():
    """Temel mouse çizim örneği"""
    print("=== Temel Mouse Çizim ===")
    
    img = np.zeros((512, 512, 3), np.uint8)
    
    def mouse_callback(event, x, y, flags, param):
        global ix, iy, drawing
        
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            ix, iy = x, y
        
        elif event == cv2.EVENT_MOUSEMOVE:
            if drawing:
                cv2.rectangle(img, (ix, iy), (x, y), (0, 255, 0), -1)
        
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            cv2.rectangle(img, (ix, iy), (x, y), (0, 255, 0), -1)
    
    cv2.namedWindow('Temel Mouse Çizim')
    cv2.setMouseCallback('Temel Mouse Çizim', mouse_callback)
    
    print("Sol mouse tuşu ile çizim yapabilirsiniz.")
    print("Çıkmak için 'q' tuşuna basın.")
    
    while True:
        cv2.imshow('Temel Mouse Çizim', img)
        if cv2.waitKey(20) & 0xFF == ord('q'):
            break
    
    cv2.destroyAllWindows()

def gelismis_mouse_cizim():
    """Gelişmiş mouse çizim - farklı şekiller"""
    print("\\n=== Gelişmiş Mouse Çizim ===")
    
    img = np.zeros((600, 800, 3), np.uint8)
    
    def mouse_callback_advanced(event, x, y, flags, param):
        global ix, iy, drawing, current_tool, current_color, thickness
        
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            ix, iy = x, y
            
            if current_tool == 'brush':
                cv2.circle(img, (x, y), thickness, current_color, -1)
        
        elif event == cv2.EVENT_MOUSEMOVE:
            if drawing:
                if current_tool == 'brush':
                    cv2.circle(img, (x, y), thickness, current_color, -1)
                elif current_tool == 'line':
                    # Geçiçi çizgi göster
                    img_temp = img.copy()
                    cv2.line(img_temp, (ix, iy), (x, y), current_color, thickness)
                    cv2.imshow('Gelişmiş Mouse Çizim', img_temp)
        
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            
            if current_tool == 'rectangle':
                cv2.rectangle(img, (ix, iy), (x, y), current_color, thickness)
            elif current_tool == 'rectangle_filled':
                cv2.rectangle(img, (ix, iy), (x, y), current_color, -1)
            elif current_tool == 'circle':
                radius = int(np.sqrt((x - ix)**2 + (y - iy)**2))
                cv2.circle(img, (ix, iy), radius, current_color, thickness)
            elif current_tool == 'circle_filled':
                radius = int(np.sqrt((x - ix)**2 + (y - iy)**2))
                cv2.circle(img, (ix, iy), radius, current_color, -1)
            elif current_tool == 'line':
                cv2.line(img, (ix, iy), (x, y), current_color, thickness)
    
    cv2.namedWindow('Gelişmiş Mouse Çizim')
    cv2.setMouseCallback('Gelişmiş Mouse Çizim', mouse_callback_advanced)
    
    print("Kontroller:")
    print("'r' - Dikdörtgen (boş)")
    print("'R' - Dikdörtgen (dolu)")
    print("'c' - Daire (boş)")
    print("'C' - Daire (dolu)")
    print("'l' - Çizgi")
    print("'b' - Fırça")
    print("'1-9' - Kalınlık ayarı")
    print("'q' - Temizle")
    print("'w' - Beyaz renk")
    print("'g' - Yeşil renk")
    print("'v' - Kırmızı renk")
    print("'m' - Mavi renk")
    print("'ESC' - Çıkış")
    
    while True:
        cv2.imshow('Gelişmiş Mouse Çizim', img)
        key = cv2.waitKey(1) & 0xFF
        
        if key == 27:  # ESC
            break
        elif key == ord('r'):
            current_tool = 'rectangle'
            print("Dikdörtgen modu (boş)")
        elif key == ord('R'):
            current_tool = 'rectangle_filled'
            print("Dikdörtgen modu (dolu)")
        elif key == ord('c'):
            current_tool = 'circle'
            print("Daire modu (boş)")
        elif key == ord('C'):
            current_tool = 'circle_filled'
            print("Daire modu (dolu)")
        elif key == ord('l'):
            current_tool = 'line'
            print("Çizgi modu")
        elif key == ord('b'):
            current_tool = 'brush'
            print("Fırça modu")
        elif key == ord('q'):
            img[:] = 0
            print("Temizlendi")
        elif key == ord('w'):
            current_color = (255, 255, 255)
            print("Beyaz renk")
        elif key == ord('g'):
            current_color = (0, 255, 0)
            print("Yeşil renk")
        elif key == ord('v'):
            current_color = (0, 0, 255)
            print("Kırmızı renk")
        elif key == ord('m'):
            current_color = (255, 0, 0)
            print("Mavi renk")
        elif key >= ord('1') and key <= ord('9'):
            thickness = key - ord('0')
            print(f"Kalınlık: {thickness}")
    
    cv2.destroyAllWindows()

def serbest_cizim():
    """Serbest el çizimi"""
    print("\\n=== Serbest El Çizimi ===")
    
    img = np.zeros((500, 700, 3), np.uint8)
    
    def mouse_callback_free(event, x, y, flags, param):
        global ix, iy, drawing, current_color, thickness
        
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            ix, iy = x, y
        
        elif event == cv2.EVENT_MOUSEMOVE:
            if drawing:
                cv2.line(img, (ix, iy), (x, y), current_color, thickness)
                ix, iy = x, y
        
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
    
    cv2.namedWindow('Serbest El Çizimi')
    cv2.setMouseCallback('Serbest El Çizimi', mouse_callback_free)
    
    print("Sol mouse tuşu ile serbest çizim yapabilirsiniz.")
    print("Renk değiştirmek için: r(kırmızı), g(yeşil), b(mavi), w(beyaz)")
    print("Kalınlık için: 1-9 tuşları")
    print("Temizlemek için: c")
    print("Çıkmak için: ESC")
    
    while True:
        cv2.imshow('Serbest El Çizimi', img)
        key = cv2.waitKey(1) & 0xFF
        
        if key == 27:  # ESC
            break
        elif key == ord('r'):
            current_color = (0, 0, 255)
        elif key == ord('g'):
            current_color = (0, 255, 0)
        elif key == ord('b'):
            current_color = (255, 0, 0)
        elif key == ord('w'):
            current_color = (255, 255, 255)
        elif key == ord('c'):
            img[:] = 0
        elif key >= ord('1') and key <= ord('9'):
            thickness = key - ord('0')
    
    cv2.destroyAllWindows()

def cift_mouse_tusu():
    """Çift mouse tuşu kullanımı"""
    print("\\n=== Çift Mouse Tuşu Kullanımı ===")
    
    img = np.zeros((500, 500, 3), np.uint8)
    
    def mouse_callback_dual(event, x, y, flags, param):
        global ix, iy, drawing
        
        if event == cv2.EVENT_LBUTTONDOWN:
            # Sol tuş - Mavi daire çiz
            cv2.circle(img, (x, y), 20, (255, 0, 0), -1)
        
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Sağ tuş - Kırmızı kare çiz
            cv2.rectangle(img, (x-15, y-15), (x+15, y+15), (0, 0, 255), -1)
        
        elif event == cv2.EVENT_MBUTTONDOWN:
            # Orta tuş - Yeşil üçgen çiz
            pts = np.array([[x, y-20], [x-20, y+20], [x+20, y+20]], np.int32)
            cv2.fillPoly(img, [pts], (0, 255, 0))
        
        elif event == cv2.EVENT_MOUSEWHEEL:
            # Mouse tekerleği - Renkli çizgi
            if flags > 0:  # Yukarı
                cv2.line(img, (x, 0), (x, 500), (255, 255, 0), 2)
            else:  # Aşağı
                cv2.line(img, (0, y), (500, y), (0, 255, 255), 2)
    
    cv2.namedWindow('Çift Mouse Tuşu')
    cv2.setMouseCallback('Çift Mouse Tuşu', mouse_callback_dual)
    
    print("Sol tuş: Mavi daire")
    print("Sağ tuş: Kırmızı kare")
    print("Orta tuş: Yeşil üçgen")
    print("Mouse tekerleği: Sarı/Cyan çizgiler")
    print("Temizlemek için: 'c'")
    print("Çıkmak için: 'q'")
    
    while True:
        cv2.imshow('Çift Mouse Tuşu', img)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('c'):
            img[:] = 0
    
    cv2.destroyAllWindows()

def mouse_koordinat_takibi():
    """Mouse koordinat takibi"""
    print("\\n=== Mouse Koordinat Takibi ===")
    
    img = np.zeros((500, 500, 3), np.uint8)
    
    def mouse_callback_track(event, x, y, flags, param):
        # Görüntüyü temizle
        img[:] = 0
        
        # Mouse pozisyonunu göster
        cv2.circle(img, (x, y), 5, (255, 255, 255), -1)
        
        # Koordinatları yazdir
        cv2.putText(img, f'X: {x}, Y: {y}', (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Crosshair çiz
        cv2.line(img, (x, 0), (x, 500), (100, 100, 100), 1)
        cv2.line(img, (0, y), (500, y), (100, 100, 100), 1)
        
        # Mouse tuşu durumlarını kontrol et
        if event == cv2.EVENT_LBUTTONDOWN:
            cv2.putText(img, 'Sol Tus Basildi', (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        elif event == cv2.EVENT_RBUTTONDOWN:
            cv2.putText(img, 'Sag Tus Basildi', (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        elif event == cv2.EVENT_MOUSEMOVE:
            cv2.putText(img, 'Mouse Hareket Ediyor', (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Flags kontrol et
        if flags & cv2.EVENT_FLAG_LBUTTON:
            cv2.putText(img, 'Sol Tus Basili', (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if flags & cv2.EVENT_FLAG_RBUTTON:
            cv2.putText(img, 'Sag Tus Basili', (10, 150), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if flags & cv2.EVENT_FLAG_CTRLKEY:
            cv2.putText(img, 'Ctrl Basili', (10, 190), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        if flags & cv2.EVENT_FLAG_SHIFTKEY:
            cv2.putText(img, 'Shift Basili', (10, 230), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
    
    cv2.namedWindow('Mouse Koordinat Takibi')
    cv2.setMouseCallback('Mouse Koordinat Takibi', mouse_callback_track)
    
    print("Mouse'u hareket ettirin ve tuşlara basın.")
    print("Ctrl ve Shift tuşlarını da deneyin.")
    print("Çıkmak için 'q' tuşuna basın.")
    
    while True:
        cv2.imshow('Mouse Koordinat Takibi', img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cv2.destroyAllWindows()

def pattern_cizimi():
    """Mouse ile desen çizimi"""
    print("\\n=== Mouse ile Desen Çizimi ===")
    
    img = np.zeros((600, 600, 3), np.uint8)
    points = []
    
    def mouse_callback_pattern(event, x, y, flags, param):
        global points
        
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            
            # Son eklenen noktayı vurgula
            cv2.circle(img, (x, y), 5, (255, 255, 255), -1)
            
            # Eğer 2'den fazla nokta varsa çokgen çiz
            if len(points) > 2:
                pts = np.array(points, np.int32)
                cv2.polylines(img, [pts], False, (0, 255, 255), 2)
                cv2.fillPoly(img, [pts], (50, 50, 150))
            
            # Nokta numarasını yaz
            cv2.putText(img, str(len(points)), (x+10, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Sağ tık - Son noktayı sil
            if points:
                points.pop()
                # Görüntüyü yeniden çiz
                img[:] = 0
                for i, point in enumerate(points):
                    cv2.circle(img, point, 5, (255, 255, 255), -1)
                    cv2.putText(img, str(i+1), (point[0]+10, point[1]-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                if len(points) > 2:
                    pts = np.array(points, np.int32)
                    cv2.polylines(img, [pts], False, (0, 255, 255), 2)
                    cv2.fillPoly(img, [pts], (50, 50, 150))
    
    cv2.namedWindow('Mouse ile Desen Çizimi')
    cv2.setMouseCallback('Mouse ile Desen Çizimi', mouse_callback_pattern)
    
    print("Sol tık: Nokta ekle")
    print("Sağ tık: Son noktayı sil")
    print("'c': Temizle")
    print("'s': Kaydet")
    print("'q': Çıkış")
    
    while True:
        cv2.imshow('Mouse ile Desen Çizimi', img)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('c'):
            img[:] = 0
            points = []
            print("Temizlendi")
        elif key == ord('s'):
            cv2.imwrite('mouse_pattern.png', img)
            print("Desen kaydedildi: mouse_pattern.png")
    
    cv2.destroyAllWindows()

def interaktif_boyama():
    """İnteraktif boyama uygulaması"""
    print("\\n=== İnteraktif Boyama ===")
    
    # Şablon oluştur
    img = np.ones((500, 500, 3), np.uint8) * 255
    
    # Basit şekiller çiz (boyama için)
    cv2.circle(img, (150, 150), 50, (0, 0, 0), 3)
    cv2.rectangle(img, (250, 100), (350, 200), (0, 0, 0), 3)
    cv2.ellipse(img, (300, 300), (60, 40), 0, 0, 360, (0, 0, 0), 3)
    
    # Boyama için renk paleti
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), 
              (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 165, 0)]
    
    # Renk paletini çiz
    for i, color in enumerate(colors):
        cv2.rectangle(img, (10 + i*30, 10), (35 + i*30, 35), color, -1)
        cv2.rectangle(img, (10 + i*30, 10), (35 + i*30, 35), (0, 0, 0), 2)
    
    selected_color = colors[0]
    
    def mouse_callback_paint(event, x, y, flags, param):
        nonlocal selected_color
        
        if event == cv2.EVENT_LBUTTONDOWN:
            # Renk seçimi kontrol et
            if 10 <= y <= 35:
                for i, color in enumerate(colors):
                    if 10 + i*30 <= x <= 35 + i*30:
                        selected_color = color
                        print(f"Seçilen renk: {color}")
                        return
            
            # Boyama yap
            cv2.circle(img, (x, y), 8, selected_color, -1)
        
        elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
            if y > 40:  # Palet alanının dışında
                cv2.circle(img, (x, y), 8, selected_color, -1)
    
    cv2.namedWindow('İnteraktif Boyama')
    cv2.setMouseCallback('İnteraktif Boyama', mouse_callback_paint)
    
    print("Üstteki renk paletinden renk seçin.")
    print("Sol mouse tuşu ile boyama yapın.")
    print("'r': Sıfırla")
    print("'s': Kaydet")
    print("'q': Çıkış")
    
    while True:
        cv2.imshow('İnteraktif Boyama', img)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('r'):
            # Şablonu yeniden oluştur
            img[:] = 255
            cv2.circle(img, (150, 150), 50, (0, 0, 0), 3)
            cv2.rectangle(img, (250, 100), (350, 200), (0, 0, 0), 3)
            cv2.ellipse(img, (300, 300), (60, 40), 0, 0, 360, (0, 0, 0), 3)
            for i, color in enumerate(colors):
                cv2.rectangle(img, (10 + i*30, 10), (35 + i*30, 35), color, -1)
                cv2.rectangle(img, (10 + i*30, 10), (35 + i*30, 35), (0, 0, 0), 2)
            print("Sıfırlandı")
        elif key == ord('s'):
            cv2.imwrite('boyama_eseri.png', img)
            print("Boyama eseri kaydedildi: boyama_eseri.png")
    
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("OpenCV Mouse Etkileşimi Rehberi")
    print("=" * 50)
    
    # Kullanıcıya seçim yap
    print("\\nHangi örneği çalıştırmak istiyorsunuz?")
    print("1. Temel mouse çizim")
    print("2. Gelişmiş mouse çizim (farklı şekiller)")
    print("3. Serbest el çizimi")
    print("4. Çift mouse tuşu kullanımı")
    print("5. Mouse koordinat takibi")
    print("6. Mouse ile desen çizimi")
    print("7. İnteraktif boyama")
    print("8. Tümünü sırayla çalıştır")
    
    secim = input("\\nSeçiminiz (1-8): ")
    
    if secim == "1":
        mouse_cizim_temel()
    elif secim == "2":
        gelismis_mouse_cizim()
    elif secim == "3":
        serbest_cizim()
    elif secim == "4":
        cift_mouse_tusu()
    elif secim == "5":
        mouse_koordinat_takibi()
    elif secim == "6":
        pattern_cizimi()
    elif secim == "7":
        interaktif_boyama()
    elif secim == "8":
        mouse_cizim_temel()
        gelismis_mouse_cizim()
        serbest_cizim()
        cift_mouse_tusu()
        mouse_koordinat_takibi()
        pattern_cizimi()
        interaktif_boyama()
    else:
        print("Geçersiz seçim! Temel örnek çalıştırılıyor...")
        mouse_cizim_temel()
    
    print("\\nMouse etkileşimi rehberi tamamlandı!")
    print("Bu örnekler interaktif OpenCV uygulamaları geliştirmenin temelini oluşturur.")
