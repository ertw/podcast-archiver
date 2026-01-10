# pipeline/__init__.py
"""
Podcast Processing Pipeline

A modular pipeline for transcribing, diarizing, and indexing podcast audio.
Optimized for Apple Silicon with Metal GPU acceleration.

Usage:
    from pipeline import process_episode
    from sqlalchemy.orm import Session
    from database import engine
    
    with Session(engine) as session:
        episode = process_episode(
            audio_path="./episode.mp3",
            session=session
        )

Components:
    - audio: FFmpeg normalization and metadata extraction
    - transcription: MLX-Whisper transcription with word-level timestamps (Metal GPU)
    - diarization: PyAnnote speaker diarization and embedding extraction (MPS GPU)
    - merge: Align transcript words with speaker turns
    - speaker: Match voice embeddings to known speakers via pgvector
    - processor: Main orchestrator
"""

# IMPORTANT: Apply PyTorch 2.6 compatibility patch FIRST, before any other imports
# that might trigger torch.load (pyannote, whisperx, etc.)
from pipeline import _torch_compat  # noqa: F401

# Main entry points
from pipeline.processor import (
    process_episode,
    process_batch,
    import_directory,
    is_already_processed,
    clear_all_caches,
)

# Data models for intermediate results
from pipeline.models import (
    AudioMetadata,
    Word,
    TranscriptSegment,
    TranscriptResult,
    SpeakerTurn,
    SpeakerEmbedding,
    DiarizationResult,
    MergedSegment,
    ProcessingResult,
)

# Exceptions
from pipeline.exceptions import (
    PipelineError,
    AudioProcessingError,
    MetadataExtractionError,
    TranscriptionError,
    DiarizationError,
    SpeakerMatchingError,
    MergeError,
)

# Lower-level functions for custom pipelines
from pipeline.audio import (
    normalize_audio,
    extract_metadata,
    validate_audio_file,
    get_file_hash,
)

from pipeline.transcription import (
    transcribe,
    clear_model_cache as clear_whisper_cache,
)

from pipeline.diarization import (
    diarize,
    load_diarization_pipeline,
    load_embedding_model,
    extract_speaker_embedding,
    clear_model_cache as clear_diarization_cache,
)

from pipeline.merge import (
    merge_transcript_with_speakers,
    merge_consecutive_same_speaker,
)

from pipeline.speaker import (
    find_similar_speaker,
    match_or_create_speaker,
    get_speaker_mapping,
    get_or_create_unknown_speaker,
    rename_speaker,
    update_speaker_embedding,
)


__all__ = [
    # Main entry points
    "process_episode",
    "process_batch",
    "import_directory",
    "is_already_processed",
    "clear_all_caches",
    
    # Data models
    "AudioMetadata",
    "Word",
    "TranscriptSegment",
    "TranscriptResult",
    "SpeakerTurn",
    "SpeakerEmbedding",
    "DiarizationResult",
    "MergedSegment",
    "ProcessingResult",
    
    # Exceptions
    "PipelineError",
    "AudioProcessingError",
    "MetadataExtractionError",
    "TranscriptionError",
    "DiarizationError",
    "SpeakerMatchingError",
    "MergeError",
    
    # Audio functions
    "normalize_audio",
    "extract_metadata",
    "validate_audio_file",
    "get_file_hash",
    
    # Transcription functions
    "transcribe",
    "clear_whisper_cache",
    
    # Diarization functions
    "diarize",
    "load_diarization_pipeline",
    "load_embedding_model",
    "extract_speaker_embedding",
    "clear_diarization_cache",
    
    # Merge functions
    "merge_transcript_with_speakers",
    "merge_consecutive_same_speaker",
    
    # Speaker functions
    "find_similar_speaker",
    "match_or_create_speaker",
    "get_speaker_mapping",
    "get_or_create_unknown_speaker",
    "rename_speaker",
    "update_speaker_embedding",
]
