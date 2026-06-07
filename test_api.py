import base64
import requests
import numpy as np
import librosa
import soundfile as sf
import io

def create_dummy_audio():
    """Creates a short sine wave audio as a dummy human-like sample for testing."""
    sr = 22050
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration))
    # Mix some frequencies to make it less like a pure tone
    audio = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 880 * t)
    
    buffer = io.BytesIO()
    sf.write(buffer, audio, sr, format='WAV')
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

def test_health():
    response = requests.get("http://127.0.0.1:8000/")
    print("Health Check:", response.json())

def test_detection():
    audio_b64 = create_dummy_audio()
    payload = {
        "audio_base64": audio_b64,
        "language": "English"
    }
    response = requests.post("http://127.0.0.1:8000/detect", json=payload)
    print("Detection Result:", response.json())

if __name__ == "__main__":
    test_health()
    test_detection()
