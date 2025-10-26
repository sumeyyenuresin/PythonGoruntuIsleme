import cv2

cap = cv2.VideoCapture(0)

drawing = False # Fare basılı mı?
ix, iy = -1, -1 # Başlangıç x, y koordinatları
fx, fy = -1, -1 # Bitiş x, y koordinatları

def dikdörtgen_çiz(event, x, y, flags, param):
    global ix, iy, drawing, fx, fy

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        fx, fy = x, y # Basıldığı anda başlangıç ve bitiş aynı
    
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing == True:
            fx, fy = x, y # Sürüklerken anlık bitiş noktasını güncelle
            
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        fx, fy = x, y # Bırakıldığı anda son bitiş noktasını kaydet

cv2.namedWindow(winname='frame')
# Fare olayı işleyicisini ata
cv2.setMouseCallback('frame', dikdörtgen_çiz)


while True:
    ret,frame = cap.read()
    
    if ret is False:
        break

    if drawing or (ix != -1 and fy != -1 and ix != fx and iy != fy):
        cv2.rectangle(frame, (ix, iy), (fx, fy), (0, 255, 0), 2)
    
    cv2.imshow('frame',frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()