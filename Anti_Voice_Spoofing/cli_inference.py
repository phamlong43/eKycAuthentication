import torch
import torchaudio
import yaml
from model import RawNet

with open("model_config_RawNet2.yaml", "r") as f:
    config = yaml.safe_load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = RawNet(config['model'], device).to(device)
model.load_state_dict(torch.load("rawnet2_patience_7.pth", map_location=device))
model.eval()

def preprocess(file_path):
    waveform, sr = torchaudio.load(file_path)

    if sr != 16000:
        waveform = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)(waveform)

    waveform = waveform[:, :64600]
    if waveform.shape[1] < 64600:
        waveform = torch.nn.functional.pad(waveform, (0, 64600 - waveform.shape[1]))

    waveform = (waveform - waveform.mean()) / waveform.std()
    return waveform[0]  

def predict(filepath):
    x = preprocess(filepath)
    x = x.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(x, is_test=True)

    prob_real = output[0][1].item()
    percent = prob_real * 100

    if prob_real > 0.7:
        print(f"Giong that ({percent:.2f}%)")
        return "That", percent
    else:
        print(f"Gia mao ({percent:.2f}%)")
        return "Gia mao", percent

if __name__ == "__main__":
    file = "test_audio.wav"
    ket_qua, do_tin_cay = predict(file)
    print(f"Ket luan: {ket_qua} ({do_tin_cay:.2f}%)")
