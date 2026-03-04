import cv2
import numpy as np
import matplotlib.pyplot as plt
import time

# 1. LOAD DUA GAMBAR
img_miring = cv2.imread("Miring.png") 
img_lurus  = cv2.imread("Lurus.jpeg")  

if img_miring is None or img_lurus is None:
    print("Error: Pastikan file 'miring.jpg' dan 'lurus.jpg' tersedia!")
    exit()

h_ref, w_ref = img_lurus.shape[:2]

titik_klik = []
def get_coordinates(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(titik_klik) < 4:
        titik_klik.append([x, y])
        cv2.circle(img_miring, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("Klik 4 Sudut (Miring)", img_miring)

print("Klik 4 sudut pada gambar MIRING...")
cv2.imshow("Klik 4 Sudut (Miring)", img_miring)
cv2.setMouseCallback("Klik 4 Sudut (Miring)", get_coordinates)
cv2.waitKey(0)
cv2.destroyAllWindows()

if len(titik_klik) != 4:
    print("Error: Harus klik 4 titik!")
    exit()

# 2. TENTUKAN TARGET KOORDINAT 
src_pts = np.float32(titik_klik)
dst_pts = np.float32([
    [0, 0],              
    [w_ref, 0],         
    [w_ref, h_ref],    
    [0, h_ref]           
])

# 3. TRANSFORMASI PERSPEKTIF
M_persp = cv2.getPerspectiveTransform(src_pts, dst_pts)
hasil_lurus = cv2.warpPerspective(img_miring, M_persp, (w_ref, h_ref))

# 4. EVALUASI (Bandingkan Hasil vs Foto Lurus Asli)
gray_hasil = cv2.cvtColor(hasil_lurus, cv2.COLOR_BGR2GRAY)
gray_ref   = cv2.cvtColor(img_lurus, cv2.COLOR_BGR2GRAY)
mse = np.mean((gray_ref - gray_hasil) ** 2)
psnr = 10 * np.log10(255**2 / mse) if mse > 0 else 100

# VISUALISASI
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(cv2.cvtColor(img_miring, cv2.COLOR_BGR2RGB)); axes[0].set_title("Input (Miring)")
axes[1].imshow(cv2.cvtColor(hasil_lurus, cv2.COLOR_BGR2RGB)); axes[1].set_title("Hasil Transformasi")
axes[2].imshow(cv2.cvtColor(img_lurus, cv2.COLOR_BGR2RGB)); axes[2].set_title("Referensi Asli (Lurus)")
plt.show()

print(f"MSE: {mse:.2f}")
print(f"PSNR: {psnr:.2f} dB")
print("(Catatan: Nilai MSE mungkin tinggi karena pergeseran posisi kamera antar dua foto)")