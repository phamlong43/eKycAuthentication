import os
import torch
import torchaudio
import yaml
import keyboard
import sounddevice as sd
import soundfile as sf
from model import RawNet
import numpy as np


# ==== Cau hinh ====
MODEL_CFG = "model_config_RawNet2.yaml"
MODEL_PTH = "rawnet2_patience_7.pth"
LABELS = ["Bonafide", "Spoof"]
THRESHOLD = 0.9
TARGET_SR = 16000
MAX_LEN = 64600
WAV_OUTPUT = "ghi_am.wav"

# ==== Tai mo hinh ====
with open(MODEL_CFG, "r") as f:
    config = yaml.safe_load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RawNet(config["model"], device).to(device)
model.load_state_dict(torch.load(MODEL_PTH, map_location=device))
model.eval()

# ==== Tien xu ly am thanh ====
def xu_ly_am_thanh(file_path, target_sr=TARGET_SR, max_len=MAX_LEN):
    audio, sr = torchaudio.load(file_path)
    if sr != target_sr:
        audio = torchaudio.functional.resample(audio, sr, target_sr)
    audio = audio.mean(dim=0)
    audio = audio / torch.max(torch.abs(audio))
    if audio.shape[0] < max_len:
        audio = torch.nn.functional.pad(audio, (0, max_len - audio.shape[0]))
    else:
        audio = audio[:max_len]
    return audio.unsqueeze(0)

# ==== Du doan ====
def du_doan(file_path):
    audio = xu_ly_am_thanh(file_path).to(device)
    with torch.no_grad():
        output = model(audio)
        prob = torch.softmax(output, dim=1)[0]
        label_id = torch.argmax(prob).item()
        confidence = prob[label_id].item()
        return LABELS[label_id], confidence

# ==== Ghi am ====
def ghi_am(output_file, samplerate=TARGET_SR, channels=1):
    print(">>> Nhan Enter de bat dau ghi am.")
    input()
    print(">>> Dang ghi am... Nhan Enter lan nua de dung.")
    ghi_lai = []

    def callback(indata, frames, time, status):
        ghi_lai.append(indata.copy())

    stream = sd.InputStream(samplerate=samplerate, channels=channels, callback=callback)
    with stream:
        input()  # Dung khi nguoi dung nhan Enter

    du_lieu = np.concatenate(ghi_lai, axis=0)
    sf.write(output_file, du_lieu, samplerate)
    print(">>> Da luu vao:", output_file)


# ==== Main ====
if __name__ == "__main__":
    ghi_am(WAV_OUTPUT)
    label, conf = du_doan(WAV_OUTPUT)
    print(f"\n>>> Ket qua: {label} ({conf * 100:.2f}%)")
