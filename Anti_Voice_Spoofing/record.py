
import pyaudio
import wave

def record_wav(output_path="input.wav", duration=4, sr=16000):
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = sr
    CHUNK = 1024

    audio = pyaudio.PyAudio()
    print(f"[~] Dang ghi am trong {duration} giay...")

    stream = audio.open(format=FORMAT, channels=CHANNELS, rate=RATE,
                        input=True, frames_per_buffer=CHUNK)

    frames = []
    for _ in range(0, int(RATE / CHUNK * duration)):
        frames.append(stream.read(CHUNK))

    stream.stop_stream()
    stream.close()
    audio.terminate()

    with wave.open(output_path, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(audio.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(b''.join(frames))

    print(f"[?] File da luu: {output_path}")
