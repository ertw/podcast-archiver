# pipeline/transcription.py
"""
Audio transcription using WhisperX.
Provides word-level timestamps with alignment.
"""
import gc
from pathlib import Path

import torch
import whisperx

from config import get_config, PipelineConfig
from pipeline.exceptions import TranscriptionError
from pipeline.models import TranscriptResult, TranscriptSegment, Word

# PyTorch 2.6 compatibility patch is applied in pipeline/_torch_compat.py


# Module-level model cache to avoid reloading
_model_cache: dict[str, object] = {}


def _get_device() -> str:
    """
    Determine the best available compute device for WhisperX.
    
    Note: WhisperX uses faster-whisper/CTranslate2 which does NOT support MPS.
    Only CPU and CUDA are available for transcription.
    
    Returns:
        Device string: 'cuda' for NVIDIA, 'cpu' otherwise.
    """
    config = get_config()
    preferred = config.device
    
    if preferred == "cuda" and torch.cuda.is_available():
        return "cuda"
    else:
        # MPS not supported by CTranslate2/faster-whisper, fall back to CPU
        return "cpu"


def _get_compute_type(device: str) -> str:
    """
    Get the appropriate compute type for the device.
    
    MPS doesn't support float16 for all operations, so we use float32.
    CUDA can use float16 for speed.
    """
    config = get_config()
    
    if device == "mps":
        # MPS has limited float16 support, use float32 for stability
        return "float32"
    elif device == "cuda":
        return config.whisper_compute_type
    else:
        return "float32"


def load_whisper_model(
    model_name: str | None = None,
    device: str | None = None,
) -> object:
    """
    Load WhisperX model with caching.
    
    Args:
        model_name: Whisper model size. Defaults to config.whisper_model.
        device: Compute device. Defaults to auto-detection.
        
    Returns:
        Loaded WhisperX model.
        
    Raises:
        TranscriptionError: If model loading fails.
    """
    config = get_config()
    model_name = model_name or config.whisper_model
    device = device or _get_device()
    compute_type = _get_compute_type(device)
    
    cache_key = f"{model_name}_{device}_{compute_type}"
    
    if cache_key in _model_cache:
        return _model_cache[cache_key]
    
    try:
        model = whisperx.load_model(
            model_name,
            device=device,
            compute_type=compute_type,
            language="en",  # Can be made configurable
        )
        _model_cache[cache_key] = model
        return model
    except Exception as e:
        raise TranscriptionError(
            f"Failed to load Whisper model: {e}",
            model_name=model_name,
            device=device
        )


def load_alignment_model(
    language: str = "en",
    device: str | None = None,
) -> tuple[object, object]:
    """
    Load WhisperX alignment model.
    
    Args:
        language: Language code for alignment model.
        device: Compute device.
        
    Returns:
        Tuple of (alignment_model, metadata).
    """
    device = device or _get_device()
    cache_key = f"align_{language}_{device}"
    
    if cache_key in _model_cache:
        return _model_cache[cache_key]
    
    try:
        model, metadata = whisperx.load_align_model(
            language_code=language,
            device=device
        )
        _model_cache[cache_key] = (model, metadata)
        return model, metadata
    except Exception as e:
        raise TranscriptionError(
            f"Failed to load alignment model: {e}",
            device=device
        )


def transcribe(
    wav_path: Path,
    model: object | None = None,
    device: str | None = None,
    batch_size: int | None = None,
) -> TranscriptResult:
    """
    Transcribe audio file using WhisperX with word-level alignment.
    
    Args:
        wav_path: Path to 16kHz mono WAV file.
        model: Pre-loaded WhisperX model (optional).
        device: Compute device. Defaults to auto-detection.
        batch_size: Batch size for transcription. Defaults to config.
        
    Returns:
        TranscriptResult with word-level timestamps.
        
    Raises:
        TranscriptionError: If transcription fails.
        FileNotFoundError: If audio file doesn't exist.
    """
    wav_path = Path(wav_path)
    
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")
    
    config = get_config()
    device = device or _get_device()
    batch_size = batch_size or config.whisper_batch_size
    
    # Load or use provided model
    if model is None:
        model = load_whisper_model(device=device)
    
    try:
        # Load audio
        audio = whisperx.load_audio(str(wav_path))
        
        # Transcribe
        result = model.transcribe(
            audio,
            batch_size=batch_size,
        )
        
        # Get detected language
        language = result.get("language", "en")
        
        # Load alignment model for detected language
        try:
            align_model, align_metadata = load_alignment_model(
                language=language,
                device=device
            )
            
            # Align for word-level timestamps
            result = whisperx.align(
                result["segments"],
                align_model,
                align_metadata,
                audio,
                device=device,
                return_char_alignments=False,
            )
        except Exception as align_error:
            # Alignment failed - continue without word-level timestamps
            # This can happen for unsupported languages
            pass
        
        # Convert to our data structures
        segments = []
        for seg in result.get("segments", []):
            words = []
            for word_data in seg.get("words", []):
                # Handle missing timestamps gracefully
                if "start" not in word_data or "end" not in word_data:
                    continue
                    
                words.append(Word(
                    text=word_data.get("word", ""),
                    start=float(word_data["start"]),
                    end=float(word_data["end"]),
                    score=float(word_data.get("score", 1.0)),
                ))
            
            # Create segment
            seg_start = float(seg.get("start", 0))
            seg_end = float(seg.get("end", 0))
            
            # If we have words, use their boundaries for more accuracy
            if words:
                seg_start = words[0].start
                seg_end = words[-1].end
            
            segments.append(TranscriptSegment(
                text=seg.get("text", "").strip(),
                start=seg_start,
                end=seg_end,
                words=words,
            ))
        
        # Clean up CUDA/MPS memory if not caching models
        if device in ("cuda", "mps"):
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        
        return TranscriptResult(
            segments=segments,
            language=language,
        )
        
    except Exception as e:
        if isinstance(e, TranscriptionError):
            raise
        raise TranscriptionError(
            f"Transcription failed: {e}",
            model_name=config.whisper_model,
            device=device
        )


def clear_model_cache() -> None:
    """
    Clear cached models to free memory.
    
    Call this between processing large batches if memory is constrained.
    """
    global _model_cache
    _model_cache.clear()
    gc.collect()
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
