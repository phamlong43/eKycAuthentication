from resemblyzer import VoiceEncoder, preprocess_wav
import numpy as np
from scipy.spatial.distance import cosine
from pathlib import Path

encoder = VoiceEncoder()

def extract_embedding(wav_path: str) -> np.ndarray:
    wav = preprocess_wav(wav_path)
    return encoder.embed_utterance(wav)

def compare_embeddings(embedding1, embedding2) -> float:
    return cosine(embedding1, embedding2)
