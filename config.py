# config.py
"""
Central configuration for the podcast processing pipeline.
Settings are loaded from environment variables with sensible defaults.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PipelineConfig:
    """Configuration for the podcast processing pipeline."""
    
    # Whisper model size: tiny, base, small, medium, large-v2, large-v3
    whisper_model: str = "medium"
    
    # Compute device: "mps" for Apple Silicon, "cuda" for NVIDIA, "cpu" for fallback
    device: str = "mps"
    
    # HuggingFace token for PyAnnote model access
    hf_token: str = field(default_factory=lambda: os.getenv("HF_TOKEN", ""))
    
    # Similarity threshold for speaker matching (0.0 - 1.0)
    # Values >= this threshold are considered a match
    speaker_similarity_threshold: float = 0.85
    
    # Directory for storing processed WAV files
    output_wav_dir: Path = field(default_factory=lambda: Path("./processed_audio"))
    
    # PyAnnote model identifiers
    diarization_model: str = "pyannote/speaker-diarization-3.1"
    embedding_model: str = "pyannote/embedding"
    
    # Batch size for WhisperX (adjust based on VRAM)
    whisper_batch_size: int = 16
    
    # Compute type for WhisperX: float16, float32, int8
    whisper_compute_type: str = "float16"
    
    def __post_init__(self):
        """Ensure output directory exists."""
        self.output_wav_dir = Path(self.output_wav_dir)
        self.output_wav_dir.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """
        Create configuration from environment variables.
        
        Environment variables:
            WHISPER_MODEL: Whisper model size
            COMPUTE_DEVICE: mps, cuda, or cpu
            HF_TOKEN: HuggingFace API token
            SPEAKER_THRESHOLD: Similarity threshold for speaker matching
            OUTPUT_WAV_DIR: Directory for processed audio files
        """
        return cls(
            whisper_model=os.getenv("WHISPER_MODEL", "medium"),
            device=os.getenv("COMPUTE_DEVICE", "mps"),
            hf_token=os.getenv("HF_TOKEN", ""),
            speaker_similarity_threshold=float(os.getenv("SPEAKER_THRESHOLD", "0.85")),
            output_wav_dir=Path(os.getenv("OUTPUT_WAV_DIR", "./processed_audio")),
        )


# Global config instance - can be overridden for testing
_config: PipelineConfig | None = None


def get_config() -> PipelineConfig:
    """Get the global pipeline configuration."""
    global _config
    if _config is None:
        _config = PipelineConfig.from_env()
    return _config


def set_config(config: PipelineConfig) -> None:
    """Override the global pipeline configuration."""
    global _config
    _config = config
