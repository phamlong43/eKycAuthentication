import os
import time
import numpy as np
import sounddevice as sd
import keyboard
import scipy.io.wavfile as wavfile
from resemblyzer import VoiceEncoder, preprocess_wav
from scipy.spatial.distance import cosine

SAMPLE_RATE = 16000
DATA_DIR = "voice_data"
os.makedirs(DATA_DIR, exist_ok=True)

encoder = VoiceEncoder()

# --- GHI AM ---
def ghi_am_toi_khi_s(output_path):
    print("[~] Dang ghi am... Nhan 'Enter' de dung va luu.")
    duration = 1000  # ms moi lan doc du lieu
    audio_data = []

    def record():
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='int16') as stream:
            while True:
                audio_chunk = stream.read(int(SAMPLE_RATE * duration / 1000))[0]
                audio_data.append(audio_chunk)
                if stop_flag[0]:
                    break

    stop_flag = [False]
    import threading
    t = threading.Thread(target=record)
    t.start()

    input(">> Nhan Enter de dung ghi am.\n")
    stop_flag[0] = True
    t.join()

    if audio_data:
        audio = np.concatenate(audio_data, axis=0)
        wavfile.write(output_path, SAMPLE_RATE, audio)
        print(f"[+] Da luu tai: {output_path}")
    else:
        print("[-] Khong co am thanh duoc ghi.")


# --- LAY EMBEDDING ---
def lay_embedding(wav_path: str) -> np.ndarray:
    wav = preprocess_wav(wav_path)
    return encoder.embed_utterance(wav)

# --- DANG KY ---
def dang_ky_nguoi_dung():
    name = input("Nhap ten nguoi dung de dang ky: ").strip()
    if not name:
        print("[-] Ten khong hop le.")
        return
    user_path = os.path.join(DATA_DIR, f"{name}.wav")
    if os.path.exists(user_path):
        print("[!] Nguoi dung da ton tai.")
        return

    ghi_am_toi_khi_s(user_path)
    print("[+] Dang ky hoan tat.")

# --- XAC THUC ---
def xac_thuc():
    print("[*] Ghi am de xac thuc...")
    test_path = os.path.join(DATA_DIR, f"temp_{int(time.time())}.wav")
    ghi_am_toi_khi_s(test_path)

    print("[~] Dang so sanh voi tat ca nguoi dung...")
    test_emb = lay_embedding(test_path)

    best_match = None
    best_distance = float("inf")

    for filename in os.listdir(DATA_DIR):
        if not filename.endswith(".wav") or filename.startswith("temp_"):
            continue
        user_path = os.path.join(DATA_DIR, filename)
        user_name = os.path.splitext(filename)[0]

        user_emb = lay_embedding(user_path)
        dist = cosine(test_emb, user_emb)

        print(f"-> {user_name}: Cosine = {dist:.4f}")
        if dist < best_distance:
            best_distance = dist
            best_match = user_name

    NGUONG = 0.6
    if best_distance < NGUONG:
        print(f"[?] Xac thuc thanh cong: {best_match} (Cosine = {best_distance:.4f})")
    else:
        print(f"[?] Khong khop voi nguoi dung nao. (Cosine = {best_distance:.4f})")

    os.remove(test_path)

# --- MENU CHINH ---
def main():
    while True:
        print("\n=== HE THONG XAC THUC GIONG NOI ===")
        print("1. Dang ky nguoi dung moi")
        print("2. Xac thuc (so voi tat ca)")
        print("0. Thoat")
        chon = input("Chon: ").strip()

        if chon == "1":
            dang_ky_nguoi_dung()
        elif chon == "2":
            xac_thuc()
        elif chon == "0":
            break
        else:
            print("[-] Lua chon khong hop le.")

if __name__ == "__main__":
    main()
