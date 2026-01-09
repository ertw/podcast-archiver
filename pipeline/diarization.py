# pipeline/diarization.py
"""
Speaker diarization using PyAnnote.
Identifies speaker turns and extracts voice embeddings for speaker matching.
"""
import gc
from pathlib import Path

import torch
import numpy as np
from pyannote.audio import Pipeline, Model, Inference
from pyannote.core import Segment

from config import get_config
from pipeline.exceptions import DiarizationError
from pipeline.models import DiarizationResult, SpeakerTurn, SpeakerEmbedding

# PyTorch 2.6 compatibility patch is applied in pipeline/_torch_compat.py


# Module-level model cache
_pipeline_cache: dict[str, object] = {}
_embedding_cache: dict[str, object] = {}


def _get_device() -> str:
    """Determine the best available compute device."""
    config = get_config()
    preferred = config.device
    
    if preferred == "mps" and torch.backends.mps.is_available():
        return "mps"
    elif preferred == "cuda" and torch.cuda.is_available():
        return "cuda"
    else:
        return "cpu"


def _check_hf_token() -> str:
    """
    Get and validate HuggingFace token.
    
    Raises:
        DiarizationError: If token is not set.
    """
    config = get_config()
    token = config.hf_token
    
    if not token:
        raise DiarizationError(
            "HuggingFace token required for PyAnnote models. "
            "Set the HF_TOKEN environment variable.",
            has_hf_token=False,
            model_name=config.diarization_model
        )
    
    return token


def load_diarization_pipeline(device: str | None = None) -> Pipeline:
    """
    Load PyAnnote speaker diarization pipeline.
    
    Args:
        device: Compute device. Defaults to auto-detection.
        
    Returns:
        Loaded PyAnnote Pipeline.
        
    Raises:
        DiarizationError: If loading fails.
    """
    config = get_config()
    device = device or _get_device()
    hf_token = _check_hf_token()
    
    cache_key = f"diarize_{device}"
    
    if cache_key in _pipeline_cache:
        return _pipeline_cache[cache_key]
    
    try:
        pipeline = Pipeline.from_pretrained(
            config.diarization_model,
            use_auth_token=hf_token,
        )
        
        # Move to device
        if device == "cuda":
            pipeline = pipeline.to(torch.device("cuda"))
        elif device == "mps":
            # PyAnnote has limited MPS support, may need CPU fallback
            try:
                pipeline = pipeline.to(torch.device("mps"))
            except Exception:
                # Fallback to CPU if MPS fails
                pass
        
        _pipeline_cache[cache_key] = pipeline
        return pipeline
        
    except Exception as e:
        raise DiarizationError(
            f"Failed to load diarization pipeline: {e}",
            has_hf_token=bool(hf_token),
            model_name=config.diarization_model
        )


def load_embedding_model(device: str | None = None) -> Inference:
    """
    Load PyAnnote speaker embedding model.
    
    Args:
        device: Compute device.
        
    Returns:
        PyAnnote Inference wrapper for embeddings.
        
    Raises:
        DiarizationError: If loading fails.
    """
    config = get_config()
    device = device or _get_device()
    hf_token = _check_hf_token()
    
    cache_key = f"embed_{device}"
    
    if cache_key in _embedding_cache:
        return _embedding_cache[cache_key]
    
    try:
        model = Model.from_pretrained(
            config.embedding_model,
            use_auth_token=hf_token,
        )
        
        # Create inference wrapper
        # Use CPU for MPS since embedding model may not support it
        inference_device = device if device == "cuda" else "cpu"
        inference = Inference(model, device=torch.device(inference_device))
        
        _embedding_cache[cache_key] = inference
        return inference
        
    except Exception as e:
        raise DiarizationError(
            f"Failed to load embedding model: {e}",
            has_hf_token=bool(hf_token),
            model_name=config.embedding_model
        )


def extract_speaker_embedding(
    wav_path: Path,
    start: float,
    end: float,
    inference: Inference | None = None,
) -> list[float]:
    """
    Extract voice embedding for a time segment.
    
    Args:
        wav_path: Path to audio file.
        start: Start time in seconds.
        end: End time in seconds.
        inference: Pre-loaded embedding inference (optional).
        
    Returns:
        512-dimensional embedding vector (averaged across frames).
    """
    if inference is None:
        inference = load_embedding_model()
    
    # Create segment
    segment = Segment(start, end)
    
    # Extract embedding - returns SlidingWindowFeature
    embedding = inference.crop(str(wav_path), segment)
    
    # Get the raw data from SlidingWindowFeature
    # Shape is (num_frames, 512) where num_frames depends on segment duration
    if hasattr(embedding, 'data'):
        data = embedding.data
    elif isinstance(embedding, np.ndarray):
        data = embedding
    elif isinstance(embedding, torch.Tensor):
        data = embedding.cpu().numpy()
    else:
        data = np.array(embedding)
    
    # Ensure 2D shape (num_frames, embedding_dim)
    if data.ndim == 1:
        # Single frame - already 512-dim
        return data.tolist()
    
    # Average across frames to get single representative embedding
    averaged = np.mean(data, axis=0)
    
    return averaged.flatten().tolist()


def diarize(
    wav_path: Path,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    device: str | None = None,
) -> DiarizationResult:
    """
    Perform speaker diarization on audio file.
    
    Identifies speaker turns and extracts voice embeddings for each speaker.
    
    Args:
        wav_path: Path to 16kHz mono WAV file.
        min_speakers: Minimum expected number of speakers (optional).
        max_speakers: Maximum expected number of speakers (optional).
        device: Compute device.
        
    Returns:
        DiarizationResult with speaker turns and embeddings.
        
    Raises:
        DiarizationError: If diarization fails.
        FileNotFoundError: If audio file doesn't exist.
    """
    wav_path = Path(wav_path)
    
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")
    
    device = device or _get_device()
    
    # Load pipeline
    pipeline = load_diarization_pipeline(device=device)
    
    try:
        # Run diarization
        diarization_params = {}
        if min_speakers is not None:
            diarization_params["min_speakers"] = min_speakers
        if max_speakers is not None:
            diarization_params["max_speakers"] = max_speakers
        
        diarization = pipeline(str(wav_path), **diarization_params)
        
        # Extract speaker turns
        turns: list[SpeakerTurn] = []
        speaker_segments: dict[str, list[tuple[float, float]]] = {}
        
        for turn, _, speaker_label in diarization.itertracks(yield_label=True):
            turns.append(SpeakerTurn(
                speaker_label=speaker_label,
                start=turn.start,
                end=turn.end,
            ))
            
            # Collect segments for each speaker (for embedding extraction)
            if speaker_label not in speaker_segments:
                speaker_segments[speaker_label] = []
            speaker_segments[speaker_label].append((turn.start, turn.end))
        
        # Sort turns by start time
        turns.sort(key=lambda t: t.start)
        
        # Extract embeddings for each speaker
        embeddings: dict[str, SpeakerEmbedding] = {}
        embedding_model = load_embedding_model(device=device)
        
        for speaker_label, segments in speaker_segments.items():
            # Use the longest segment for embedding (most representative)
            longest_segment = max(segments, key=lambda s: s[1] - s[0])
            start, end = longest_segment
            
            # Ensure segment is at least 0.5 seconds for reliable embedding
            duration = end - start
            if duration < 0.5:
                # Try to combine segments if single segment is too short
                total_duration = sum(s[1] - s[0] for s in segments)
                if total_duration < 0.5:
                    # Skip this speaker - not enough audio
                    continue
                # Use the longest available
            
            try:
                embedding_vector = extract_speaker_embedding(
                    wav_path,
                    start,
                    end,
                    inference=embedding_model,
                )
                
                embeddings[speaker_label] = SpeakerEmbedding(
                    speaker_label=speaker_label,
                    embedding=embedding_vector,
                )
            except Exception as e:
                # Log but continue - some speakers may fail
                print(f"Warning: Could not extract embedding for {speaker_label}: {e}")
                continue
        
        # Clean up memory
        gc.collect()
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return DiarizationResult(
            turns=turns,
            embeddings=embeddings,
        )
        
    except Exception as e:
        if isinstance(e, DiarizationError):
            raise
        raise DiarizationError(
            f"Diarization failed: {e}",
            has_hf_token=bool(get_config().hf_token),
            model_name=get_config().diarization_model
        )


def clear_model_cache() -> None:
    """Clear cached models to free memory."""
    global _pipeline_cache, _embedding_cache
    _pipeline_cache.clear()
    _embedding_cache.clear()
    gc.collect()
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
