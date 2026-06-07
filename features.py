import numpy as np
import librosa

def extract_features(audio, sr):
    """
    Extracts acoustic features from an audio signal.
    """
    features = {}
    
    # Pitch features using PiPTrack
    pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
    pitch_values = pitches[pitches > 0]
    features["pitch_mean"] = float(np.mean(pitch_values)) if len(pitch_values) > 0 else 0.0
    features["pitch_std"] = float(np.std(pitch_values)) if len(pitch_values) > 0 else 0.0
    
    # MFCCs (Mel-Frequency Cepstral Coefficients)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    mfcc_means = np.mean(mfcc, axis=1)
    for i, val in enumerate(mfcc_means):
        features[f"mfcc_{i+1}"] = float(val)
        
    # Spectral centroid
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
    features["spectral_centroid_mean"] = float(np.mean(centroid))
    
    # Spectral bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
    features["spectral_bandwidth_mean"] = float(np.mean(bandwidth))
    
    # RMS Energy variation
    rms = librosa.feature.rms(y=audio)
    features["rms_std"] = float(np.std(rms))
    
    # Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(y=audio)
    features["zcr_mean"] = float(np.mean(zcr))
    
    return features
