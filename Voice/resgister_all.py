from utils import extract_embedding
from pathlib import Path
import numpy as np

thu_muc_nguon = Path("/home/pi/Long/Image/PI4-main/Data_Voice//train")
thu_muc_dich = Path("/home/pi/Long/Image/PI4-main/Data_Voice//embeddings")
thu_muc_dich.mkdir(exist_ok=True)
so_luong = 0

for thu_muc_con in thu_muc_nguon.rglob("*"):
    if thu_muc_con.is_file() and thu_muc_con.suffix == ".wav":
        duong_dan_wav = thu_muc_con
        ten_nguoi_dung = duong_dan_wav.stem.lower() 
        print(f"Dang dang ky: {ten_nguoi_dung} tu file: {duong_dan_wav}")

        vector = extract_embedding(str(duong_dan_wav))
        np.save(thu_muc_dich / f"{ten_nguoi_dung}.npy", vector)
        so_luong += 1

print(f"Da dang ky xong {so_luong} nguoi dung.")

