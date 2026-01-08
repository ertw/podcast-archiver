# pipeline/processor.py
"""
Main pipeline orchestrator.
Coordinates all processing stages from raw audio to database persistence.
"""
import time
from pathlib import Path
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from config import get_config
from database import Episode, Series, Segment, Speaker, engine
from pipeline.audio import normalize_audio, validate_audio_file
from pipeline.transcription import transcribe, clear_model_cache as clear_whisper_cache
from pipeline.diarization import diarize, clear_model_cache as clear_diarize_cache
from pipeline.merge import merge_transcript_with_speakers, merge_consecutive_same_speaker
from pipeline.speaker import get_speaker_mapping, get_or_create_unknown_speaker
from pipeline.models import ProcessingResult, AudioMetadata
from pipeline.exceptions import (
    PipelineError,
    AudioProcessingError,
    TranscriptionError,
    DiarizationError,
    MergeError,
)


def get_or_create_series(
    session: Session,
    metadata: AudioMetadata,
    series_id: UUID | None = None,
) -> Series:
    """
    Get existing series or create new one from metadata.
    
    Args:
        session: SQLAlchemy session.
        metadata: Audio file metadata.
        series_id: Optional explicit series ID to use.
        
    Returns:
        Series object.
    """
    if series_id is not None:
        series = session.get(Series, series_id)
        if series is not None:
            return series
    
    # Try to find by album/show name from metadata
    series_title = metadata.get_series_title()
    
    stmt = select(Series).where(Series.title == series_title)
    existing = session.execute(stmt).scalars().first()
    
    if existing is not None:
        return existing
    
    # Create new series
    new_series = Series(
        title=series_title,
        author=metadata.artist,
    )
    session.add(new_series)
    session.flush()
    
    print(f"Created new series: {series_title}")
    return new_series


def process_episode(
    audio_path: Path | str,
    series_id: UUID | None = None,
    session: Session | None = None,
    skip_diarization: bool = False,
    consolidate_segments: bool = True,
) -> Episode:
    """
    Process a podcast episode through the full pipeline.
    
    Stages:
    1. Audio normalization (convert to 16kHz mono WAV)
    2. Metadata extraction (ID3 tags → Series association)
    3. Transcription (WhisperX → word-level timestamps)
    4. Diarization (PyAnnote → speaker turns + embeddings)
    5. Merge (align words with speakers)
    6. Speaker matching (cosine similarity against known speakers)
    7. Persistence (save Episode + Segments)
    
    Args:
        audio_path: Path to input audio file (MP3, M4A, etc.)
        series_id: Optional explicit series to assign. Auto-detected if None.
        session: SQLAlchemy session. Creates one if None.
        skip_diarization: If True, skip speaker diarization (single speaker mode).
        consolidate_segments: If True, merge consecutive same-speaker segments.
        
    Returns:
        Persisted Episode object with segments.
        
    Raises:
        PipelineError: If any processing stage fails.
        FileNotFoundError: If audio file doesn't exist.
    """
    audio_path = Path(audio_path)
    start_time = time.time()
    
    # Validate input
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    if not validate_audio_file(audio_path):
        raise AudioProcessingError(
            f"Invalid or unsupported audio file",
            file_path=audio_path
        )
    
    # Create session if not provided
    own_session = session is None
    if own_session:
        session = Session(engine)
    
    try:
        # Stage 1: Audio Normalization
        print(f"[1/6] Normalizing audio: {audio_path.name}")
        wav_path, metadata = normalize_audio(audio_path)
        print(f"      → Converted to WAV: {wav_path}")
        
        # Stage 2: Get or create Series
        print(f"[2/6] Resolving series from metadata")
        series = get_or_create_series(session, metadata, series_id)
        print(f"      → Series: {series.title}")
        
        # Stage 3: Transcription
        print(f"[3/6] Transcribing with WhisperX...")
        transcript = transcribe(wav_path)
        print(f"      → {len(transcript.segments)} segments, {len(transcript.all_words)} words")
        
        # Stage 4: Diarization (optional)
        if skip_diarization:
            print(f"[4/6] Skipping diarization (single speaker mode)")
            diarization_result = None
        else:
            print(f"[4/6] Diarizing with PyAnnote...")
            try:
                diarization_result = diarize(wav_path)
                print(f"      → {diarization_result.num_speakers} speakers detected")
            except DiarizationError as e:
                print(f"      → Diarization failed: {e}")
                print(f"      → Continuing without speaker separation")
                diarization_result = None
        
        # Stage 5: Merge transcript with speakers
        print(f"[5/6] Merging transcript with speaker labels...")
        
        if diarization_result and diarization_result.turns:
            merged_segments = merge_transcript_with_speakers(
                transcript,
                diarization_result,
            )
            
            if consolidate_segments:
                merged_segments = merge_consecutive_same_speaker(merged_segments)
            
            print(f"      → {len(merged_segments)} merged segments")
            
            # Get speaker mapping
            speaker_mapping = get_speaker_mapping(
                session,
                diarization_result.embeddings,
            )
        else:
            # No diarization - treat as single speaker
            unknown_speaker = get_or_create_unknown_speaker(session)
            
            # Create segments from transcript
            merged_segments = []
            for seg in transcript.segments:
                from pipeline.models import MergedSegment
                merged_segments.append(MergedSegment(
                    text=seg.text,
                    start=seg.start,
                    end=seg.end,
                    speaker_label="UNKNOWN",
                    words=seg.words,
                ))
            
            speaker_mapping = {"UNKNOWN": unknown_speaker}
            print(f"      → {len(merged_segments)} segments (single speaker mode)")
        
        # Stage 6: Persist to database
        print(f"[6/6] Saving to database...")
        
        # Create Episode
        episode = Episode(
            series_id=series.id,
            title=metadata.get_episode_title(),
            publish_date=metadata.date,
            file_path=str(wav_path),
            duration_seconds=metadata.duration_seconds,
            is_processed=True,
        )
        session.add(episode)
        session.flush()  # Get episode ID
        
        # Create Segments
        for seg in merged_segments:
            speaker = speaker_mapping.get(seg.speaker_label)
            
            segment = Segment(
                episode_id=episode.id,
                speaker_id=speaker.id if speaker else None,
                start_time=seg.start,
                end_time=seg.end,
                text=seg.text,
            )
            session.add(segment)
        
        session.flush()
        
        # Commit if we own the session
        if own_session:
            session.commit()
        
        processing_time = time.time() - start_time
        print(f"✅ Completed in {processing_time:.1f}s")
        print(f"   Episode: {episode.title}")
        print(f"   Segments: {len(merged_segments)}")
        
        return episode
        
    except Exception as e:
        if own_session:
            session.rollback()
        raise
    finally:
        if own_session:
            session.close()


def process_batch(
    audio_paths: list[Path | str],
    series_id: UUID | None = None,
    stop_on_error: bool = False,
) -> dict[str, Episode | Exception]:
    """
    Process multiple audio files.
    
    Args:
        audio_paths: List of audio file paths.
        series_id: Optional series for all episodes.
        stop_on_error: If True, stop on first error. If False, continue.
        
    Returns:
        Dict mapping file paths to Episode objects or Exceptions.
    """
    results: dict[str, Episode | Exception] = {}
    
    for i, path in enumerate(audio_paths, 1):
        path = Path(path)
        print(f"\n{'='*60}")
        print(f"Processing [{i}/{len(audio_paths)}]: {path.name}")
        print(f"{'='*60}\n")
        
        try:
            episode = process_episode(path, series_id=series_id)
            results[str(path)] = episode
        except Exception as e:
            print(f"❌ Failed: {e}")
            results[str(path)] = e
            
            if stop_on_error:
                break
    
    # Summary
    successful = sum(1 for r in results.values() if isinstance(r, Episode))
    failed = len(results) - successful
    
    print(f"\n{'='*60}")
    print(f"Batch complete: {successful} succeeded, {failed} failed")
    print(f"{'='*60}")
    
    return results


def clear_all_caches() -> None:
    """
    Clear all model caches to free memory.
    
    Call this after processing a batch or when switching configurations.
    """
    clear_whisper_cache()
    clear_diarize_cache()
    print("Cleared all model caches")
