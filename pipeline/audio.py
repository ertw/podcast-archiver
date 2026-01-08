# pipeline/audio.py
"""
Audio normalization and metadata extraction.
Converts input audio files to 16kHz mono WAV using FFmpeg.
"""
import hashlib
import subprocess
import json
from datetime import datetime
from pathlib import Path

import ffmpeg

from config import get_config
from pipeline.exceptions import AudioProcessingError, MetadataExtractionError
from pipeline.models import AudioMetadata


def get_file_hash(file_path: Path, chunk_size: int = 65536) -> str:
    """
    Generate a SHA-256 hash of file contents.
    
    Used for:
    - Deterministic WAV file naming
    - Deduplication (detecting already-processed files)
    
    Args:
        file_path: Path to the file to hash.
        chunk_size: Bytes to read at a time (default 64KB).
        
    Returns:
        First 16 characters of the hex-encoded SHA-256 hash.
        This provides sufficient uniqueness for deduplication.
    """
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            sha256.update(chunk)
    return sha256.hexdigest()[:16]


def get_audio_duration(file_path: Path) -> float | None:
    """
    Get audio duration in seconds using ffprobe.
    
    Args:
        file_path: Path to the audio file.
        
    Returns:
        Duration in seconds, or None if unable to determine.
    """
    try:
        probe = ffmpeg.probe(str(file_path))
        duration = float(probe["format"].get("duration", 0))
        return duration if duration > 0 else None
    except (ffmpeg.Error, KeyError, ValueError):
        return None


def extract_metadata(file_path: Path) -> AudioMetadata:
    """
    Extract metadata from an audio file using ffprobe.
    
    Attempts to read ID3 tags (MP3) or iTunes metadata (M4A).
    Falls back gracefully if metadata is not available.
    
    Args:
        file_path: Path to the audio file.
        
    Returns:
        AudioMetadata with available information.
        
    Raises:
        MetadataExtractionError: If ffprobe fails completely.
    """
    try:
        probe = ffmpeg.probe(str(file_path))
    except ffmpeg.Error as e:
        raise MetadataExtractionError(
            f"Failed to probe audio file: {e.stderr.decode() if e.stderr else str(e)}",
            file_path=file_path
        )
    
    # Extract format info
    format_info = probe.get("format", {})
    tags = format_info.get("tags", {})
    
    # Try common tag names (case-insensitive matching)
    def get_tag(*names: str) -> str | None:
        for name in names:
            # Try exact match first
            if name in tags:
                return tags[name]
            # Try case-insensitive
            for key, value in tags.items():
                if key.lower() == name.lower():
                    return value
        return None
    
    # Parse date if available
    date_str = get_tag("date", "TDRC", "TYER", "year")
    publish_date = None
    if date_str:
        try:
            # Try various date formats
            for fmt in ["%Y-%m-%d", "%Y-%m", "%Y", "%Y%m%d"]:
                try:
                    publish_date = datetime.strptime(date_str[:len(fmt.replace("%", ""))], fmt)
                    break
                except ValueError:
                    continue
        except (ValueError, TypeError):
            pass
    
    # Get duration
    duration = None
    if "duration" in format_info:
        try:
            duration = float(format_info["duration"])
        except (ValueError, TypeError):
            pass
    
    # Determine original format from extension
    original_format = file_path.suffix.lower().lstrip(".")
    
    return AudioMetadata(
        title=get_tag("title", "TIT2"),
        artist=get_tag("artist", "TPE1", "album_artist", "TPE2"),
        album=get_tag("album", "TALB", "show", "podcast"),
        date=publish_date,
        duration_seconds=duration,
        original_path=file_path,
        original_format=original_format,
    )


def normalize_audio(
    input_path: Path,
    output_dir: Path | None = None,
) -> tuple[Path, AudioMetadata, str]:
    """
    Convert audio file to 16kHz mono WAV format.
    
    This is the standard format required by WhisperX and PyAnnote.
    Also extracts metadata from the original file before conversion.
    
    Uses content-based hashing for deterministic filenames:
    - Same input file always produces same output filename
    - If WAV already exists, skips conversion (idempotent)
    
    Args:
        input_path: Path to the input audio file (MP3, M4A, etc.)
        output_dir: Directory for output WAV. Defaults to config.output_wav_dir.
        
    Returns:
        Tuple of (wav_path, metadata, source_hash).
        
    Raises:
        AudioProcessingError: If FFmpeg conversion fails.
        FileNotFoundError: If input file doesn't exist.
    """
    input_path = Path(input_path)
    
    # Validate input exists
    if not input_path.exists():
        raise FileNotFoundError(f"Audio file not found: {input_path}")
    
    if not input_path.is_file():
        raise AudioProcessingError(
            "Path is not a file",
            file_path=input_path
        )
    
    # Generate content hash for deterministic naming and deduplication
    source_hash = get_file_hash(input_path)
    
    # Extract metadata from original file (before conversion)
    try:
        metadata = extract_metadata(input_path)
    except MetadataExtractionError:
        # Non-fatal - continue with empty metadata
        metadata = AudioMetadata(
            original_path=input_path,
            original_format=input_path.suffix.lower().lstrip(".")
        )
    
    # Determine output path using hash-based naming
    if output_dir is None:
        output_dir = get_config().output_wav_dir
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Deterministic filename based on content hash
    output_path = output_dir / f"{source_hash}.wav"
    
    # If WAV already exists with this hash, skip conversion (idempotent)
    if output_path.exists():
        # Still update duration from existing file
        converted_duration = get_audio_duration(output_path)
        if converted_duration:
            metadata.duration_seconds = converted_duration
        return output_path, metadata, source_hash
    
    try:
        # FFmpeg conversion: 16kHz, mono, 16-bit PCM WAV
        (
            ffmpeg
            .input(str(input_path))
            .output(
                str(output_path),
                acodec="pcm_s16le",  # 16-bit PCM
                ac=1,                 # Mono
                ar=16000,             # 16kHz sample rate
            )
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as e:
        stderr = e.stderr.decode() if e.stderr else "Unknown error"
        raise AudioProcessingError(
            f"FFmpeg conversion failed",
            file_path=input_path,
            ffmpeg_stderr=stderr
        )
    
    # Update metadata with duration from converted file (more accurate)
    converted_duration = get_audio_duration(output_path)
    if converted_duration:
        metadata.duration_seconds = converted_duration
    
    return output_path, metadata, source_hash


def validate_audio_file(file_path: Path) -> bool:
    """
    Check if a file is a valid audio file that can be processed.
    
    Args:
        file_path: Path to check.
        
    Returns:
        True if file appears to be valid audio, False otherwise.
    """
    if not file_path.exists() or not file_path.is_file():
        return False
    
    # Check extension
    valid_extensions = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".aac", ".wma"}
    if file_path.suffix.lower() not in valid_extensions:
        return False
    
    # Try to probe the file
    try:
        probe = ffmpeg.probe(str(file_path))
        # Check if there's at least one audio stream
        audio_streams = [
            s for s in probe.get("streams", [])
            if s.get("codec_type") == "audio"
        ]
        return len(audio_streams) > 0
    except ffmpeg.Error:
        return False
