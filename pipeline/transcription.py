# pipeline/transcription.py
"""
Audio transcription using MLX-Whisper.
Provides word-level timestamps with Metal GPU acceleration on Apple Silicon.
"""
import gc
from pathlib import Path

import mlx_whisper

from config import get_config
from pipeline.exceptions import TranscriptionError
from pipeline.models import TranscriptResult, TranscriptSegment, Word


def transcribe(wav_path: Path) -> TranscriptResult:
    """
    Transcribe audio file using MLX-Whisper with word-level timestamps.
    
    MLX-Whisper uses Apple's MLX framework for native Metal GPU acceleration,
    providing significantly faster transcription on Apple Silicon compared to CPU.
    
    Args:
        wav_path: Path to 16kHz mono WAV file.
        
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
    
    try:
        # MLX-Whisper handles model loading and caching internally
        # Models are automatically downloaded from HuggingFace if not cached
        result = mlx_whisper.transcribe(
            str(wav_path),
            path_or_hf_repo=config.whisper_model_repo,
            word_timestamps=True,
        )
        
        # Get detected language
        language = result.get("language", "en")
        
        # Convert to our data structures
        segments = []
        for seg in result.get("segments", []):
            words = []
            for word_data in seg.get("words", []):
                # Handle missing timestamps gracefully
                if "start" not in word_data or "end" not in word_data:
                    continue
                
                # MLX-Whisper word format: {"word": str, "start": float, "end": float, "probability": float}
                words.append(Word(
                    text=word_data.get("word", ""),
                    start=float(word_data["start"]),
                    end=float(word_data["end"]),
                    score=float(word_data.get("probability", 1.0)),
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
        
        # MLX handles its own memory management, but we can still trigger GC
        gc.collect()
        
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
            device="mps"  # MLX always uses Metal on macOS
        )


def clear_model_cache() -> None:
    """
    Clear cached models to free memory.
    
    Note: MLX-Whisper handles its own model caching internally.
    This function triggers garbage collection but MLX's cache
    is managed by the mlx_whisper library itself.
    
    Call this between processing large batches if memory is constrained.
    """
    gc.collect()
