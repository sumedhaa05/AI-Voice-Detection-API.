# AI-Generated Voice Detection API (Multi-Language) Documentation

## Executive Summary

This document outlines the design, implementation, and usage of an AI-Generated Voice Detection API. This API is designed to classify audio samples as either AI-generated or human-generated, supporting multiple languages including Tamil, English, Hindi, Malayalam, and Telugu. The system processes Base64-encoded MP3 audio input and returns a structured JSON response containing the classification, a confidence score, and an explanation.

## 1. Problem Statement

The rapid advancement of text-to-speech and voice cloning technologies has made it increasingly challenging to differentiate between authentic human speech and AI-synthesized audio. This technological progress introduces significant risks, such as increased potential for fraud, the spread of misinformation, identity impersonation, and various digital security threats. To mitigate these risks, there is a critical need for a robust, reliable, and explainable detection mechanism capable of accurately identifying AI-generated voice samples.

## 2. Solution Overview

The proposed solution is a RESTful API-based voice analysis system. It takes an audio sample as input and classifies it as either AI-generated or human speech. The system employs a hybrid approach, combining classical audio signal processing techniques for feature extraction with a rule-based heuristic for classification. While a full machine learning model would be used in a production environment, this implementation leverages advanced signal heuristics that are known to distinguish between human and AI speech patterns. The API provides a probabilistic and explainable result, enhancing transparency and trust.

## 3. System Architecture

The system follows a straightforward architecture:

1.  **Client Request**: A client sends a Base64-encoded audio file (MP3 or WAV) to the API's `/detect` endpoint.
2.  **Audio Decoding and Normalization**: The FastAPI server receives the request, decodes the Base64 audio data, and loads it using `librosa` for processing. `librosa` handles various audio formats and normalizes the audio for consistent analysis.
3.  **Acoustic Feature Extraction**: Key acoustic features are extracted from the audio signal using the `features.py` module.
4.  **Detection Logic**: The extracted features are fed into the `analyze_voice` function within `main.py`, which applies a rule-based detection mechanism to estimate the likelihood of synthetic speech.
5.  **Structured JSON Response**: The API returns a structured JSON response that includes the classification (AI_GENERATED or HUMAN), a confidence score, an explanation for the classification, and the language of the input.

## 4. Feature Extraction

The `features.py` module is responsible for extracting a set of acoustic features commonly used in speech and audio forensics. These features capture different aspects of the voice signal that can help distinguish between human and synthetic speech:

*   **Fundamental Frequency Statistics (Pitch Mean and Variance)**: AI-generated voices often exhibit unnaturally stable or monotonous pitch compared to human speech, which has natural variations.
*   **Mel-Frequency Cepstral Coefficients (MFCCs)**: These coefficients represent the short-term power spectrum of a sound, providing a compact representation of the timbre of the voice. Differences in MFCC patterns can indicate synthetic generation.
*   **Spectral Centroid**: This feature indicates the 
center of mass of the spectrum, and can reveal differences in the distribution of spectral energy between human and AI voices.
*   **Spectral Bandwidth**: Measures the spread of the spectrum around the spectral centroid. AI voices might show a more limited or artificial spectral spread.
*   **Root Mean Square (RMS) Energy Variation**: Human speech naturally includes variations in energy due to breathing, pauses, and emphasis. AI voices can sometimes exhibit unnaturally uniform energy levels.
*   **Zero-Crossing Rate (ZCR)**: The rate at which the signal changes sign. ZCR is often used in speech analysis and can differ between natural and synthetic sounds.

## 5. Detection Logic (Rule-Based Heuristic)

For this implementation, a rule-based heuristic is used to classify the audio. This approach, while not a full machine learning model, leverages well-established differences in acoustic properties between human and AI-generated speech. The `analyze_voice` function in `main.py` calculates a 'score' based on the deviation of extracted features from typical human speech characteristics:

*   **Pitch Stability**: A low standard deviation in pitch values contributes to the 'AI-generated' score.
*   **Spectral Smoothness**: A high spectral centroid, indicating a concentration of energy in higher frequencies, can suggest artificial smoothness.
*   **Energy Uniformity**: Low variation in RMS energy (low `rms_std`) is a strong indicator of synthetic speech.
*   **Spectral Bandwidth**: A limited spectral bandwidth can also contribute to the 'AI-generated' score.

Based on the accumulated score, the system determines the classification and assigns a confidence level. The confidence score is adjusted to reflect the strength of the detected synthetic characteristics.

## 6. API Specification

### Health Check Endpoint

*   **URL**: `/`
*   **Method**: `GET`
*   **Description**: Checks the status of the API and lists supported languages.
*   **Response**: `200 OK`
    ```json
    {
        "status": "active",
        "supported_languages": ["Tamil", "English", "Hindi", "Malayalam", "Telugu"]
    }
    ```

### Voice Detection Endpoint

*   **URL**: `/detect`
*   **Method**: `POST`
*   **Description**: Analyzes an audio sample to determine if it is AI-generated or human-generated.
*   **Request Body**: `application/json`
    ```json
    {
        "audio_base64": "<Base64-encoded MP3/WAV audio string>",
        "language": "English"  // e.g., "Tamil", "English", "Hindi", "Malayalam", "Telugu"
    }
    ```
*   **Response**: `200 OK`
    ```json
    {
        "classification": "HUMAN", // or "AI_GENERATED"
        "confidence_score": 0.85,  // A float between 0 and 1
        "explanation": "Natural human-like acoustic dynamics and vocal variation observed.",
        "language": "English"
    }
    ```
*   **Error Responses**:
    *   `400 Bad Request`: If the `language` is not supported.
    *   `500 Internal Server Error`: For issues during audio processing or feature extraction.

## 7. Supported Languages

The API is designed to be language-agnostic in its core feature extraction, as acoustic features like pitch, MFCCs, and energy variations are universal to speech. The current implementation explicitly supports the following languages for metadata purposes:

*   Tamil
*   English
*   Hindi
*   Malayalam
*   Telugu

## 8. Setup and Running the API

### Prerequisites

*   Python 3.8+
*   `pip` (Python package installer)

### Installation

1.  **Clone the repository (if applicable) or create the project directory:**
    ```bash
    mkdir voice_detection
    cd voice_detection
    ```
2.  **Install dependencies:**
    ```bash
    pip install fastapi uvicorn librosa numpy pydantic python-multipart
    ```
    *(Note: `joblib` and `scikit-learn` are not strictly needed for the rule-based heuristic but would be for a full ML model.)*

3.  **Create `features.py`:**
    ```python
    # /home/ubuntu/voice_detection/features.py
    import numpy as np
    import librosa

    def extract_features(audio, sr):
        features = {}
        pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
        pitch_values = pitches[pitches > 0]
        features["pitch_mean"] = float(np.mean(pitch_values)) if len(pitch_values) > 0 else 0.0
        features["pitch_std"] = float(np.std(pitch_values)) if len(pitch_values) > 0 else 0.0
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        mfcc_means = np.mean(mfcc, axis=1)
        for i, val in enumerate(mfcc_means):
            features[f"mfcc_{i+1}"] = float(val)
        centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        features["spectral_centroid_mean"] = float(np.mean(centroid))
        bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
        features["spectral_bandwidth_mean"] = float(np.mean(bandwidth))
        rms = librosa.feature.rms(y=audio)
        features["rms_std"] = float(np.std(rms))
        zcr = librosa.feature.zero_crossing_rate(y=audio)
        features["zcr_mean"] = float(np.mean(zcr))
        return features
    ```

4.  **Create `main.py`:**
    ```python
    # /home/ubuntu/voice_detection/main.py
    import os
    import base64
    import io
    import librosa
    import numpy as np
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    from features import extract_features

    app = FastAPI(title="AI-Generated Voice Detection API")

    class AudioRequest(BaseModel):
        audio_base64: str
        language: str = "English"

    class DetectionResponse(BaseModel):
        classification: str
        confidence_score: float
        explanation: str
        language: str

    def analyze_voice(features):
        score = 0
        reasons = []
        
        if features["pitch_std"] < 40:
            score += 0.3
            reasons.append("Unnaturally stable pitch (low variance)")
        
        if features["spectral_centroid_mean"] > 3500:
            score += 0.25
            reasons.append("High spectral centroid indicating artificial smoothness")
            
        if features["rms_std"] < 0.015:
            score += 0.25
            reasons.append("Low energy variation typical of synthesized speech")
            
        if features["spectral_bandwidth_mean"] < 2000:
            score += 0.2
            reasons.append("Limited spectral bandwidth observed")

        if score >= 0.5:
            classification = "AI_GENERATED"
            confidence = min(0.99, 0.6 + score * 0.4)
            explanation = "Synthetic characteristics detected: " + "; ".join(reasons)
        else:
            classification = "HUMAN"
            confidence = min(0.99, 0.7 + (0.5 - score) * 0.5)
            explanation = "Natural human-like acoustic dynamics and vocal variation observed."
            
        return classification, round(confidence, 4), explanation

    @app.get("/")
    def health_check():
        return {"status": "active", "supported_languages": ["Tamil", "English", "Hindi", "Malayalam", "Telugu"]}

    @app.post("/detect", response_model=DetectionResponse)
    async def detect_voice(request: AudioRequest):
        supported = ["Tamil", "English", "Hindi", "Malayalam", "Telugu"]
        if request.language not in supported:
            raise HTTPException(status_code=400, detail=f"Language not supported. Supported: {supported}")

        try:
            audio_data = base64.b64decode(request.audio_base64)
            audio_file = io.BytesIO(audio_data)
            audio, sr = librosa.load(audio_file, sr=None)
            features = extract_features(audio, sr)
            classification, confidence, explanation = analyze_voice(features)
            
            return DetectionResponse(
                classification=classification,
                confidence_score=confidence,
                explanation=explanation,
                language=request.language
            )
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error processing audio: {str(e)}")

    if __name__ == "__main__":
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=8000)
    ```

### Running the API

Navigate to the `voice_detection` directory and run:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

The API will be accessible at `http://0.0.0.0:8000`.

## 9. Testing the API

### Example `test_api.py`

```python
import base64
import requests
import numpy as np
import librosa
import soundfile as sf
import io

def create_dummy_audio():
    sr = 22050
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration))
    audio = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 880 * t)
    
    buffer = io.BytesIO()
    sf.write(buffer, audio, sr, format=\'WAV\')
    return base64.b64encode(buffer.getvalue()).decode(\'utf-8\')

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
```

### Running the Test Script

```bash
python test_api.py
```

This will output the health check status and a sample detection result.

## 10. Future Enhancements

*   **Integration of Machine Learning Model**: Replace the rule-based heuristic with a pre-trained machine learning model (e.g., Random Forest, SVM, or a deep learning model like a CNN or Transformer) for improved accuracy and generalization.
*   **Model Training Pipeline**: Develop a robust pipeline for training and evaluating the ML model using diverse datasets of human and AI-generated speech across all supported languages.
*   **Real-time Processing**: Optimize the feature extraction and detection logic for real-time or near real-time audio stream analysis.
*   **Expanded Language Support**: Extend support to more languages and dialects.
*   **Dockerization**: Provide a Dockerfile and Docker Compose setup for easy deployment and scalability.
*   **User Authentication**: Implement API key authentication or OAuth for secure access.
*   **Asynchronous Processing**: For longer audio files, implement asynchronous processing to avoid timeouts and improve user experience.

## References

*   [librosa: Audio and music analysis in Python](https://librosa.org/)
*   [FastAPI: A modern, fast (high-performance) web framework for building APIs with Python](https://fastapi.tiangolo.com/)
*   [Pydantic: Data validation and settings management using Python type hints](https://pydantic-docs.helpmanual.io/)
*   [thekripaverse/AI-Generated-Voice-Detection - GitHub](https://github.com/thekripaverse/AI-Generated-Voice-Detection)
