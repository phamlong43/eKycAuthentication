import os
import torch
import torchaudio
import yaml
from model import RawNet  
import argparse

# ==== Tham s? ====
MODEL_CFG = "model_config_RawNet2.yaml"
MODEL_PTH = "rawnet2_patience_7.pth"
TARGET_SR = 16000
MAX_LEN = 64600
LABELS = ["Bonafide", "Spoof"]
THRESHOLD = 0.9  

# ==== Load model ====
with open(MODEL_CFG, "r") as f:
    config = yaml.safe_load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RawNet(config["model"], device).to(device)
model.load_state_dict(torch.load(MODEL_PTH, map_location=device))
model.eval()

# ==== Ti?n x? l? ====
def preprocess_audio(file_path, target_sr=TARGET_SR, max_len=MAX_LEN):
    audio, sr = torchaudio.load(file_path)
    if sr != target_sr:
        audio = torchaudio.functional.resample(audio, sr, target_sr)
    audio = audio.mean(dim=0)  # mono
    audio = audio / torch.max(torch.abs(audio))  # chu?n h
    if audio.shape[0] < max_len:
        audio = torch.nn.functional.pad(audio, (0, max_len - audio.shape[0]))
    else:
        audio = audio[:max_len]
    return audio.unsqueeze(0)

# ==== D?  ====
def predict(file_path):
    audio = preprocess_audio(file_path).to(device)
    with torch.no_grad():
        output = model(audio)
        prob = torch.softmax(output, dim=1)[0]
        label_id = torch.argmax(prob).item()
        confidence = prob[label_id].item()
        return LABELS[label_id], confidence

def predict_folder(folder_path):
    results = []
    print(f"\n>>> Dang du doan tat ca file trong: {folder_path}\n")
    for file_name in sorted(os.listdir(folder_path)):
        if file_name.lower().endswith(".wav"):
            file_path = os.path.join(folder_path, file_name)
            try:
                label, conf = predict(file_path)
                results.append((file_name, label, conf))
                print(f"{file_name:40} --> {label:9} ({conf*100:.2f}%)")
            except Exception as e:
                print(f"Loi du doan {file_name}: {e}")
    return results

# ==== Main ====
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Du doan toan bo thu muc audio voi RawNet2")
    parser.add_argument("--folder", type=str, required=True, help="Duong dan thu muc chua file .wav")
    args = parser.parse_args()
    predict_folder(args.folder)
