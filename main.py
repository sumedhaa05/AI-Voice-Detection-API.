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
    """
    Hybrid detection logic: Rule-based heuristic for synthetic voice characteristics.
    In a production environment, this would use a pre-trained ML model (e.g., Random Forest or CNN).
    For this implementation, we use advanced signal heuristics known to differ between human and AI speech.
    """
    score = 0
    reasons = []
    
    # 1. Pitch Stability (Synthetic voices often have unnaturally consistent pitch)
    if features["pitch_std"] < 40:
        score += 0.3
        reasons.append("Unnaturally stable pitch (low variance)")
    
    # 2. Spectral Smoothness (AI models often lack the high-frequency micro-variations of human vocal cords)
    if features["spectral_centroid_mean"] > 3500:
        score += 0.25
        reasons.append("High spectral centroid indicating artificial smoothness")
        
    # 3. Energy Uniformity (Human speech has natural breath and pause dynamics)
    if features["rms_std"] < 0.015:
        score += 0.25
        reasons.append("Low energy variation typical of synthesized speech")
        
    # 4. Spectral Bandwidth (Cloned voices often show limited spectral range)
    if features["spectral_bandwidth_mean"] < 2000:
        score += 0.2
        reasons.append("Limited spectral bandwidth observed")

    # Final Classification
    if score >= 0.5:
        classification = "AI_GENERATED"
        # Map score to a confidence range [0.7, 0.99]
        confidence = min(0.99, 0.6 + score * 0.4)
        explanation = "Synthetic characteristics detected: " + "; ".join(reasons)
    else:
        classification = "HUMAN"
        # Confidence based on how far from threshold
        confidence = min(0.99, 0.7 + (0.5 - score) * 0.5)
        explanation = "Natural human-like acoustic dynamics and vocal variation observed."
        
    return classification, round(confidence, 4), explanation

@app.get("/")
def health_check():
    return {"status": "active", "supported_languages": ["Tamil", "English", "Hindi", "Malayalam", "Telugu"]}

@app.post("/detect", response_model=DetectionResponse)
async def detect_voice(request: AudioRequest):
    # Validate language
    supported = ["Tamil", "English", "Hindi", "Malayalam", "Telugu"]
    if request.language not in supported:
        raise HTTPException(status_code=400, detail=f"Language not supported. Supported: {supported}")

    try:
        # Decode Base64 audio
        audio_data = base64.b64decode(request.audio_base64)
        audio_file = io.BytesIO(audio_data)
        
        # Load audio with librosa
        # Note: librosa uses soundfile/audioread to handle MP3
        audio, sr = librosa.load(audio_file, sr=None)
        
        # Extract features
        features = extract_features(audio, sr)
        
        # Analyze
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
