# pipeline/exceptions.py
"""
Custom exceptions for the podcast processing pipeline.
These provide actionable error messages for different failure scenarios.
"""
from pathlib import Path


class PipelineError(Exception):
    """Base exception for all pipeline errors."""
    
    def __init__(self, message: str, details: str | None = None):
        self.message = message
        self.details = details
        super().__init__(self.message)
    
    def __str__(self) -> str:
        if self.details:
            return f"{self.message}\nDetails: {self.details}"
        return self.message


class AudioProcessingError(PipelineError):
    """
    Raised when audio normalization fails.
    
    Common causes:
    - Corrupt audio file
    - Unsupported codec
    - FFmpeg not installed or misconfigured
    - Insufficient disk space
    """
    
    def __init__(
        self, 
        message: str, 
        file_path: Path | None = None,
        ffmpeg_stderr: str | None = None
    ):
        self.file_path = file_path
        self.ffmpeg_stderr = ffmpeg_stderr
        details = None
        if file_path:
            details = f"File: {file_path}"
        if ffmpeg_stderr:
            details = f"{details}\nFFmpeg output: {ffmpeg_stderr}" if details else f"FFmpeg output: {ffmpeg_stderr}"
        super().__init__(message, details)


class MetadataExtractionError(PipelineError):
    """
    Raised when ID3/metadata extraction fails.
    
    This is non-fatal - the pipeline can continue with default metadata.
    """
    
    def __init__(self, message: str, file_path: Path | None = None):
        self.file_path = file_path
        details = f"File: {file_path}" if file_path else None
        super().__init__(message, details)


class TranscriptionError(PipelineError):
    """
    Raised when WhisperX transcription fails.
    
    Common causes:
    - Model loading failure (out of memory)
    - Audio too short or silent
    - Device incompatibility (MPS/CUDA issues)
    """
    
    def __init__(
        self, 
        message: str, 
        model_name: str | None = None,
        device: str | None = None
    ):
        self.model_name = model_name
        self.device = device
        details_parts = []
        if model_name:
            details_parts.append(f"Model: {model_name}")
        if device:
            details_parts.append(f"Device: {device}")
        details = ", ".join(details_parts) if details_parts else None
        super().__init__(message, details)


class DiarizationError(PipelineError):
    """
    Raised when PyAnnote diarization fails.
    
    Common causes:
    - Missing or invalid HuggingFace token
    - Model not accepted (need to accept terms on HF Hub)
    - Audio too short for speaker detection
    - Out of memory
    """
    
    def __init__(
        self, 
        message: str, 
        has_hf_token: bool = True,
        model_name: str | None = None
    ):
        self.has_hf_token = has_hf_token
        self.model_name = model_name
        details_parts = []
        if not has_hf_token:
            details_parts.append("HF_TOKEN environment variable not set")
        if model_name:
            details_parts.append(f"Model: {model_name}")
        details = ", ".join(details_parts) if details_parts else None
        super().__init__(message, details)


class SpeakerMatchingError(PipelineError):
    """
    Raised when speaker embedding matching fails.
    
    Common causes:
    - Database connection issues
    - Invalid embedding dimensions
    - pgvector extension not enabled
    """
    
    def __init__(
        self, 
        message: str, 
        embedding_dim: int | None = None
    ):
        self.embedding_dim = embedding_dim
        details = f"Embedding dimension: {embedding_dim}" if embedding_dim else None
        super().__init__(message, details)


class MergeError(PipelineError):
    """
    Raised when merging transcript with speaker labels fails.
    
    Common causes:
    - Misaligned timestamps
    - Empty transcript or diarization result
    """
    pass
