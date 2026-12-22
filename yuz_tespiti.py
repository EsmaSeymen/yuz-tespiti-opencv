"""OpenCV Haar Cascade ile yüz ve göz tespiti."""
import cv2
from skimage import data

# 1) Örnek görüntüyü yükle (NASA astronot fotoğrafı, kamu malı)
img = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
cv2.imwrite("girdi.jpg", img)

# 2) Önceden eğitilmiş Haar Cascade sınıflandırıcılarını yükle
yuz_model = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
goz_model = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# 3) Gri tonlamaya çevir ve yüzleri bul
gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
yuzler = yuz_model.detectMultiScale(gri, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
print("Tespit edilen yüz sayısı:", len(yuzler))

# 4) Her yüzü kutu içine al, yüzün içinde gözleri ara
for i, (x, y, w, h) in enumerate(yuzler, 1):
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.putText(img, f"Yuz {i}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    print(f"Yüz {i}: x={x}, y={y}, genişlik={w}, yükseklik={h}")
    gozler = goz_model.detectMultiScale(gri[y:y + h, x:x + w], 1.1, 10)
    for (gx, gy, gw, gh) in gozler:
        cv2.rectangle(img, (x + gx, y + gy), (x + gx + gw, y + gy + gh), (255, 0, 0), 2)
    print(f"  Göz sayısı: {len(gozler)}")

# 5) Sonucu kaydet
cv2.imwrite("cikti.jpg", img)
print("Sonuç görüntüsü kaydedildi: cikti.jpg")
