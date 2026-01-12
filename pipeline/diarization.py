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

# macOS-only: Always use Metal Performance Shaders (MPS) for GPU acceleration
DEVICE = "mps"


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


def load_diarization_pipeline() -> Pipeline:
    """
    Load PyAnnote speaker diarization pipeline.
    
    Uses Metal Performance Shaders (MPS) for GPU acceleration on Apple Silicon.
    
    Returns:
        Loaded PyAnnote Pipeline on MPS device.
        
    Raises:
        DiarizationError: If loading fails.
    """
    config = get_config()
    hf_token = _check_hf_token()
    
    cache_key = "diarize_mps"
    
    if cache_key in _pipeline_cache:
        return _pipeline_cache[cache_key]
    
    try:
        pipeline = Pipeline.from_pretrained(
            config.diarization_model,
            use_auth_token=hf_token,
        )
        
        # Move to MPS device (Metal GPU acceleration)
        pipeline = pipeline.to(torch.device(DEVICE))
        
        _pipeline_cache[cache_key] = pipeline
        return pipeline
        
    except Exception as e:
        raise DiarizationError(
            f"Failed to load diarization pipeline: {e}",
            has_hf_token=bool(hf_token),
            model_name=config.diarization_model
        )


def load_embedding_model() -> Inference:
    """
    Load PyAnnote speaker embedding model.
    
    Uses Metal Performance Shaders (MPS) for GPU acceleration on Apple Silicon.
    
    Returns:
        PyAnnote Inference wrapper for embeddings on MPS device.
        
    Raises:
        DiarizationError: If loading fails.
    """
    config = get_config()
    hf_token = _check_hf_token()
    
    cache_key = "embed_mps"
    
    if cache_key in _embedding_cache:
        return _embedding_cache[cache_key]
    
    try:
        model = Model.from_pretrained(
            config.embedding_model,
            use_auth_token=hf_token,
        )
        
        # Create inference wrapper with MPS device (Metal GPU acceleration)
        inference = Inference(model, device=torch.device(DEVICE))
        
        _embedding_cache[cache_key] = inference
        return inference
        
    except Exception as e:
        raise DiarizationError(
            f"Failed to load embedding model: {e}",
            has_hf_token=bool(hf_token),
            model_name=config.embedding_model
        )


def _find_non_overlapping_segments(
    speaker_label: str,
    all_turns: list[SpeakerTurn],
    speaker_segments: list[tuple[float, float]],
    min_gap: float = 0.3,
) -> list[tuple[float, float]]:
    """
    Filter out segments that overlap with other speakers.
    
    Args:
        speaker_label: The speaker to find clean segments for.
        all_turns: All speaker turns from diarization.
        speaker_segments: This speaker's segments.
        min_gap: Buffer in seconds to consider as overlap zone.
        
    Returns:
        List of segments with no overlap, or all segments if none are clean.
    """
    # Get all segments from OTHER speakers
    other_segments = [
        (t.start, t.end) for t in all_turns 
        if t.speaker_label != speaker_label
    ]
    
    if not other_segments:
        # No other speakers - all segments are clean
        return speaker_segments
    
    clean_segments = []
    for start, end in speaker_segments:
        is_clean = True
        for other_start, other_end in other_segments:
            # Check if there's overlap (with buffer)
            # Overlap occurs if segments are not completely separated
            if not (end + min_gap <= other_start or start - min_gap >= other_end):
                is_clean = False
                break
        if is_clean:
            clean_segments.append((start, end))
    
    # Fallback to all segments if none are clean (better than nothing)
    return clean_segments if clean_segments else speaker_segments


def _extract_averaged_embedding(
    wav_path: Path,
    segments: list[tuple[float, float]],
    inference: Inference,
    max_segments: int = 3,
    min_duration: float = 0.5,
) -> list[float] | None:
    """
    Extract embeddings from multiple segments and average them.
    
    Args:
        wav_path: Path to audio file.
        segments: List of (start, end) tuples, sorted by duration descending.
        inference: Pre-loaded embedding model.
        max_segments: Maximum number of segments to use.
        min_duration: Minimum segment duration in seconds.
        
    Returns:
        Averaged 512-dim embedding, or None if extraction fails.
    """
    embeddings_to_average = []
    
    # Process segments in order (should already be sorted by duration descending)
    for start, end in segments[:max_segments]:
        duration = end - start
        if duration < min_duration:
            continue
        
        try:
            embedding_vector = extract_speaker_embedding(
                wav_path,
                start,
                end,
                inference=inference,
            )
            embeddings_to_average.append(embedding_vector)
        except Exception as e:
            # Log but continue - try other segments
            print(f"Warning: Could not extract embedding from segment [{start:.2f}-{end:.2f}]: {e}")
            continue
    
    if not embeddings_to_average:
        return None
    
    # Average the embeddings element-wise
    if len(embeddings_to_average) == 1:
        return embeddings_to_average[0]
    
    # Average across all extracted embeddings
    averaged = [
        sum(e[i] for e in embeddings_to_average) / len(embeddings_to_average)
        for i in range(len(embeddings_to_average[0]))
    ]
    
    return averaged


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
        # Handle MPS tensors - move to CPU for numpy conversion
        if embedding.device.type == "mps":
            data = embedding.cpu().numpy()
        else:
            data = embedding.numpy()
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
) -> DiarizationResult:
    """
    Perform speaker diarization on audio file.
    
    Identifies speaker turns and extracts voice embeddings for each speaker.
    Uses Metal Performance Shaders (MPS) for GPU acceleration on Apple Silicon.
    
    Args:
        wav_path: Path to 16kHz mono WAV file.
        min_speakers: Minimum expected number of speakers (optional).
        max_speakers: Maximum expected number of speakers (optional).
        
    Returns:
        DiarizationResult with speaker turns and embeddings.
        
    Raises:
        DiarizationError: If diarization fails.
        FileNotFoundError: If audio file doesn't exist.
    """
    wav_path = Path(wav_path)
    
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")
    
    # Load pipeline (always uses MPS)
    pipeline = load_diarization_pipeline()
    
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
        embedding_model = load_embedding_model()
        
        for speaker_label, segments in speaker_segments.items():
            # Find non-overlapping segments (clean segments without crosstalk)
            clean_segments = _find_non_overlapping_segments(
                speaker_label,
                turns,
                segments,
                min_gap=0.3,
            )
            
            # Sort segments by duration (descending) for best quality
            clean_segments.sort(key=lambda s: s[1] - s[0], reverse=True)
            
            # Check if we have enough total audio
            total_duration = sum(s[1] - s[0] for s in clean_segments)
            if total_duration < 0.5:
                # Not enough audio - skip this speaker
                print(f"Warning: Skipping {speaker_label} - insufficient audio ({total_duration:.2f}s)")
                continue
            
            # Extract averaged embedding from multiple clean segments
            embedding_vector = _extract_averaged_embedding(
                wav_path,
                clean_segments,
                embedding_model,
                max_segments=3,
                min_duration=0.5,
            )
            
            if embedding_vector is None:
                # Fallback: try original approach with longest segment
                print(f"Warning: Averaged embedding failed for {speaker_label}, falling back to longest segment")
                longest_segment = max(segments, key=lambda s: s[1] - s[0])
                start, end = longest_segment
                
                try:
                    embedding_vector = extract_speaker_embedding(
                        wav_path,
                        start,
                        end,
                        inference=embedding_model,
                    )
                except Exception as e:
                    print(f"Warning: Could not extract embedding for {speaker_label}: {e}")
                    continue
            
            embeddings[speaker_label] = SpeakerEmbedding(
                speaker_label=speaker_label,
                embedding=embedding_vector,
            )
        
        # Clean up memory
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        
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
    
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
