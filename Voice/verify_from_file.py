from utils import extract_embedding, compare_embeddings
from pathlib import Path
import numpy as np

file_kiem_tra = "/home/pi/Long/Image/PI4-main/Data_Voice/test/31_EN_Christopher._test.wav"
vector_kiem_tra = extract_embedding(file_kiem_tra)

thu_muc_embeddings = Path("/home/pi/Long/Image/PI4-main/Data_Voice/embeddings")
nguoi_phu_hop_nhat = None
khoang_cach_tot_nhat = float("inf")
nguong = 0.2  

for tep in thu_muc_embeddings.glob("*.npy"):
    ten_nguoi_dung = tep.stem
    vector_nguoi_dung = np.load(tep)
    khoang_cach = compare_embeddings(vector_kiem_tra, vector_nguoi_dung)

    print(f"So voi {ten_nguoi_dung}: khoang cach = {round(khoang_cach, 4)}")

    if khoang_cach < khoang_cach_tot_nhat:
        khoang_cach_tot_nhat = khoang_cach
        nguoi_phu_hop_nhat = ten_nguoi_dung

if khoang_cach_tot_nhat < nguong:
    print(f"Giong khop voi nguoi dung: {nguoi_phu_hop_nhat} (khoang cach = {round(khoang_cach_tot_nhat, 4)})")
else:
    print("Khong tim thay nguoi dung khop.")

