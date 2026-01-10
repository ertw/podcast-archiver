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
    # MLX handles large models efficiently on Apple Silicon
    whisper_model: str = "large-v3"
    
    # MLX-Whisper model repository (HuggingFace format)
    # Automatically constructed from whisper_model if not set
    whisper_model_repo: str | None = None
    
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
    
    def __post_init__(self):
        """Ensure output directory exists and set default model repo."""
        self.output_wav_dir = Path(self.output_wav_dir)
        self.output_wav_dir.mkdir(parents=True, exist_ok=True)
        
        # Auto-construct model repo if not set
        if self.whisper_model_repo is None:
            self.whisper_model_repo = f"mlx-community/whisper-{self.whisper_model}-mlx"
    
    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """
        Create configuration from environment variables.
        
        Environment variables:
            WHISPER_MODEL: Whisper model size (tiny, base, small, medium, large-v3)
            HF_TOKEN: HuggingFace API token
            SPEAKER_THRESHOLD: Similarity threshold for speaker matching
            OUTPUT_WAV_DIR: Directory for processed audio files
        """
        return cls(
            whisper_model=os.getenv("WHISPER_MODEL", "large-v3"),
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
