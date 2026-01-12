"""
Main pipeline orchestrator.
Coordinates all processing stages from raw audio to database persistence.
"""
import time
from datetime import datetime
from pathlib import Path
from uuid import UUID

import psycopg

from config import get_config
from database import pool
from pipeline.definitions import get_default_pipeline
from pipeline.audio import normalize_audio, validate_audio_file, get_file_hash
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


def is_already_processed(conn: psycopg.Connection, file_path: Path) -> dict | None:
    """
    Check if a file has already been processed by looking up its content hash.
    
    Args:
        conn: Database connection.
        file_path: Path to the audio file to check.
        
    Returns:
        Existing episode dict if already processed, None otherwise.
    """
    source_hash = get_file_hash(file_path)
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM episodes WHERE source_hash = %s", [source_hash])
        row = cur.fetchone()
        if row is None:
            return None
        return {
            "id": row[0],
            "series_id": row[1],
            "title": row[2],
            "publish_date": row[3],
            "file_path": row[4],
            "duration_seconds": row[5],
            "source_hash": row[6],
        }


def get_or_create_series(
    conn: psycopg.Connection,
    metadata: AudioMetadata,
    series_id: UUID | None = None,
) -> dict:
    """
    Get existing series or create new one from metadata.
    
    Args:
        conn: Database connection.
        metadata: Audio file metadata.
        series_id: Optional explicit series ID to use.
        
    Returns:
        Series dict.
    """
    with conn.cursor() as cur:
        if series_id is not None:
            cur.execute("SELECT * FROM series WHERE id = %s", [series_id])
            row = cur.fetchone()
            if row is not None:
                return {
                    "id": row[0],
                    "title": row[1],
                    "author": row[2],
                    "rss_url": row[3],
                    "image_url": row[4],
                    "image_cached_path": row[5],
                    "last_fetched": row[6],
                }
        
        # Try to find by album/show name from metadata
        series_title = metadata.get_series_title()
        
        cur.execute("SELECT * FROM series WHERE title = %s LIMIT 1", [series_title])
        row = cur.fetchone()
        
        if row is not None:
            return {
                "id": row[0],
                "title": row[1],
                "author": row[2],
                "rss_url": row[3],
                "image_url": row[4],
                "image_cached_path": row[5],
                "last_fetched": row[6],
            }
        
        # Create new series
        cur.execute("""
            INSERT INTO series (title, author)
            VALUES (%s, %s)
            RETURNING *
        """, [series_title, metadata.artist])
        
        row = cur.fetchone()
        print(f"Created new series: {series_title}")
        return {
            "id": row[0],
            "title": row[1],
            "author": row[2],
            "rss_url": row[3],
            "image_url": row[4],
            "image_cached_path": row[5],
            "last_fetched": row[6],
        }


def get_or_create_episode(
    conn: psycopg.Connection,
    feed_episode: dict | None,
    wav_path: Path,
    metadata: AudioMetadata,
    source_hash: str,
    series_id: UUID,
) -> dict:
    """
    Get existing episode or create new one from feed episode and audio.
    
    Args:
        conn: Database connection.
        feed_episode: FeedEpisode dict that triggered this processing (or None).
        wav_path: Path to normalized WAV file.
        metadata: Audio metadata.
        source_hash: Content hash of source audio file.
        series_id: Series ID to assign.
        
    Returns:
        Episode dict (existing or newly created).
    """
    with conn.cursor() as cur:
        # Check if episode already exists for this feed_episode
        if feed_episode and feed_episode.get("episode_id"):
            cur.execute("SELECT * FROM episodes WHERE id = %s", [feed_episode["episode_id"]])
            row = cur.fetchone()
            if row:
                return {
                    "id": row[0],
                    "series_id": row[1],
                    "title": row[2],
                    "publish_date": row[3],
                    "file_path": row[4],
                    "duration_seconds": row[5],
                    "source_hash": row[6],
                }
        
        # Check by source hash
        if source_hash:
            cur.execute("SELECT * FROM episodes WHERE source_hash = %s", [source_hash])
            row = cur.fetchone()
            if row:
                episode_dict = {
                    "id": row[0],
                    "series_id": row[1],
                    "title": row[2],
                    "publish_date": row[3],
                    "file_path": row[4],
                    "duration_seconds": row[5],
                    "source_hash": row[6],
                }
                # Link feed_episode to existing episode
                if feed_episode:
                    cur.execute("UPDATE feed_episodes SET episode_id = %s WHERE id = %s", 
                              [episode_dict["id"], feed_episode["id"]])
                return episode_dict
        
        # Create new episode
        title = metadata.get_episode_title() or (feed_episode["title"] if feed_episode else "Untitled")
        publish_date = metadata.date or (feed_episode["pub_date"] if feed_episode else None)
        duration = metadata.duration_seconds or (feed_episode["duration_seconds"] if feed_episode else None)
        
        cur.execute("""
            INSERT INTO episodes (series_id, title, publish_date, file_path, duration_seconds, source_hash)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING *
        """, [series_id, title, publish_date, str(wav_path), duration, source_hash])
        
        row = cur.fetchone()
        return {
            "id": row[0],
            "series_id": row[1],
            "title": row[2],
            "publish_date": row[3],
            "file_path": row[4],
            "duration_seconds": row[5],
            "source_hash": row[6],
        }


def run_pipeline(
    audio_path: Path | str,
    pipeline: dict,
    episode: dict,
    conn: psycopg.Connection,
) -> dict:
    """
    Execute a pipeline on an episode.
    
    Creates a PipelineRun record and produces Segments attached to that run.
    Uses configuration from the pipeline dict for model selection and parameters.
    
    Args:
        audio_path: Path to input audio file (MP3, M4A, etc.)
        pipeline: Pipeline configuration dict to use.
        episode: Episode dict to process (must already exist in database).
        conn: Database connection.
        
    Returns:
        PipelineRun dict with status, metrics, and attached segments.
        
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
    
    # Create run record
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO pipeline_runs (episode_id, pipeline_id, status, started_at)
            VALUES (%s, %s, %s, %s)
            RETURNING *
        """, [episode["id"], pipeline["id"], "running", datetime.utcnow()])
        
        run_row = cur.fetchone()
        run = {
            "id": run_row[0],
            "episode_id": run_row[1],
            "pipeline_id": run_row[2],
            "status": run_row[3],
            "error_message": run_row[4],
            "started_at": run_row[5],
            "completed_at": run_row[6],
            "processing_time_seconds": run_row[7],
            "num_segments": run_row[8],
            "num_speakers": run_row[9],
        }
    
    try:
        # Stage 1: Audio Normalization
        print(f"[1/6] Normalizing audio: {audio_path.name}")
        wav_path, metadata, source_hash = normalize_audio(audio_path)
        print(f"      → Converted to WAV: {wav_path}")
        
        # Stage 2: Transcription
        print(f"[2/6] Transcribing with {pipeline['whisper_model']}...")
        transcript = transcribe(wav_path)
        print(f"      → {len(transcript.segments)} segments, {len(transcript.all_words)} words")
        
        # Stage 3: Diarization
        print(f"[3/6] Diarizing with {pipeline['diarization_model']}...")
        try:
            diarization_result = diarize(wav_path)
            print(f"      → {diarization_result.num_speakers} speakers detected")
        except DiarizationError as e:
            print(f"      → Diarization failed: {e}")
            print(f"      → Continuing without speaker separation")
            diarization_result = None
        
        # Stage 4: Merge transcript with speakers
        print(f"[4/6] Merging transcript with speaker labels...")
        
        if diarization_result and diarization_result.turns:
            merged_segments = merge_transcript_with_speakers(
                transcript,
                diarization_result,
            )
            
            if pipeline["consolidate_segments"]:
                merged_segments = merge_consecutive_same_speaker(merged_segments)
            
            print(f"      → {len(merged_segments)} merged segments")
            
            # Get speaker mapping using pipeline's embedding model
            speaker_mapping = get_speaker_mapping(
                conn,
                diarization_result.embeddings,
                embedding_model=pipeline["embedding_model"],
                threshold=pipeline["speaker_similarity_threshold"],
            )
        else:
            # No diarization - treat as single speaker
            unknown_speaker = get_or_create_unknown_speaker(conn, pipeline["embedding_model"])
            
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
        
        # Stage 5: Persist segments to database
        print(f"[5/6] Saving segments to database...")
        
        # Get unique speakers for metrics (use IDs since dicts are unhashable)
        unique_speakers = set(speaker["id"] for speaker in speaker_mapping.values())
        
        # Create segments attached to run
        with conn.cursor() as cur:
            for seg in merged_segments:
                speaker = speaker_mapping.get(seg.speaker_label)
                speaker_id = speaker["id"] if speaker else None
                
                cur.execute("""
                    INSERT INTO segments (pipeline_run_id, episode_id, speaker_id, start_time, end_time, text, text_embedding_v1536)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                """, [run["id"], episode["id"], speaker_id, seg.start, seg.end, seg.text, None])
        
        # Update run status and metrics
        processing_time = time.time() - start_time
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE pipeline_runs 
                SET status = %s, completed_at = %s, processing_time_seconds = %s,
                    num_segments = %s, num_speakers = %s
                WHERE id = %s
            """, ["completed", datetime.utcnow(), processing_time, len(merged_segments), len(unique_speakers), run["id"]])
        
        run["status"] = "completed"
        run["completed_at"] = datetime.utcnow()
        run["processing_time_seconds"] = processing_time
        run["num_segments"] = len(merged_segments)
        run["num_speakers"] = len(unique_speakers)
        
        print(f"[6/6] Pipeline run completed")
        print(f"✅ Completed in {run['processing_time_seconds']:.1f}s")
        print(f"   Episode: {episode['title']}")
        print(f"   Segments: {run['num_segments']}")
        print(f"   Speakers: {run['num_speakers']}")
        
        return run
        
    except Exception as e:
        # Update run status to failed
        processing_time = time.time() - start_time
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE pipeline_runs 
                SET status = %s, error_message = %s, completed_at = %s, processing_time_seconds = %s
                WHERE id = %s
            """, ["failed", str(e), datetime.utcnow(), processing_time, run["id"]])
        raise


def process_episode(
    audio_path: Path | str,
    series_id: UUID | None = None,
    conn: psycopg.Connection | None = None,
    skip_diarization: bool = False,
    consolidate_segments: bool = True,
    force_reprocess: bool = False,
) -> dict:
    """
    Process a podcast episode through the full pipeline.
    
    Stages:
    0. Deduplication check (skip if already processed)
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
        conn: Database connection. Creates one if None.
        skip_diarization: If True, skip speaker diarization (single speaker mode).
        consolidate_segments: If True, merge consecutive same-speaker segments.
        force_reprocess: If True, reprocess even if already in database.
        
    Returns:
        Episode dict with segments (or existing Episode if skipped).
        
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
    
    # Create connection if not provided
    own_conn = conn is None
    if own_conn:
        conn = pool.getconn()
    
    try:
        # Stage 0: Check if already processed (deduplication)
        if not force_reprocess:
            existing = is_already_processed(conn, audio_path)
            if existing:
                print(f"⏭️  Skipping (already processed): {audio_path.name}")
                print(f"   Episode: {existing['title']}")
                # Count segments
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) FROM segments WHERE episode_id = %s", [existing["id"]])
                    segment_count = cur.fetchone()[0] or 0
                print(f"   Segments: {segment_count}")
                return existing
        
        # Stage 1: Audio Normalization
        print(f"[1/6] Normalizing audio: {audio_path.name}")
        wav_path, metadata, source_hash = normalize_audio(audio_path)
        print(f"      → Converted to WAV: {wav_path}")
        
        # Stage 2: Get or create Series
        print(f"[2/6] Resolving series from metadata")
        series = get_or_create_series(conn, metadata, series_id)
        print(f"      → Series: {series['title']}")
        
        # Stage 3: Transcription
        print(f"[3/6] Transcribing with MLX-Whisper (Metal GPU)...")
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
            config = get_config()
            speaker_mapping = get_speaker_mapping(
                conn,
                diarization_result.embeddings,
                embedding_model=config.embedding_model,
            )
        else:
            # No diarization - treat as single speaker
            config = get_config()
            unknown_speaker = get_or_create_unknown_speaker(conn, embedding_model=config.embedding_model)
            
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
        episode = get_or_create_episode(conn, None, wav_path, metadata, source_hash, series["id"])
        
        # Get default pipeline for legacy process_episode()
        default_pipeline = get_default_pipeline(conn)
        
        # Create PipelineRun
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO pipeline_runs (
                    episode_id, pipeline_id, status, started_at, completed_at,
                    processing_time_seconds, num_segments, num_speakers
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING *
            """, [
                episode["id"],
                default_pipeline["id"],
                "completed",
                datetime.fromtimestamp(start_time),
                datetime.utcnow(),
                time.time() - start_time,
                len(merged_segments),
                len(set(speaker["id"] for speaker in speaker_mapping.values())),
            ])
            
            run_row = cur.fetchone()
            run = {
                "id": run_row[0],
                "episode_id": run_row[1],
                "pipeline_id": run_row[2],
                "status": run_row[3],
                "error_message": run_row[4],
                "started_at": run_row[5],
                "completed_at": run_row[6],
                "processing_time_seconds": run_row[7],
                "num_segments": run_row[8],
                "num_speakers": run_row[9],
            }
        
        # Create Segments attached to run
        with conn.cursor() as cur:
            for seg in merged_segments:
                speaker = speaker_mapping.get(seg.speaker_label)
                speaker_id = speaker["id"] if speaker else None
                
                cur.execute("""
                    INSERT INTO segments (pipeline_run_id, episode_id, speaker_id, start_time, end_time, text, text_embedding_v1536)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                """, [run["id"], episode["id"], speaker_id, seg.start, seg.end, seg.text, None])
        
        # Commit if we own the connection
        if own_conn:
            conn.commit()
        
        processing_time = time.time() - start_time
        print(f"✅ Completed in {processing_time:.1f}s")
        print(f"   Episode: {episode['title']}")
        print(f"   Segments: {len(merged_segments)}")
        
        return episode
        
    except Exception as e:
        if own_conn:
            conn.rollback()
        raise
    finally:
        if own_conn:
            pool.putconn(conn)


def process_batch(
    audio_paths: list[Path | str],
    series_id: UUID | None = None,
    stop_on_error: bool = False,
) -> dict[str, dict | Exception]:
    """
    Process multiple audio files.
    
    Args:
        audio_paths: List of audio file paths.
        series_id: Optional series for all episodes.
        stop_on_error: If True, stop on first error. If False, continue.
        
    Returns:
        Dict mapping file paths to episode dicts or Exceptions.
    """
    results: dict[str, dict | Exception] = {}
    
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
    successful = sum(1 for r in results.values() if isinstance(r, dict))
    failed = len(results) - successful
    
    print(f"\n{'='*60}")
    print(f"Batch complete: {successful} succeeded, {failed} failed")
    print(f"{'='*60}")
    
    return results


def import_directory(
    directory: Path | str,
    conn: psycopg.Connection | None = None,
    extensions: set[str] | None = None,
    series_id: UUID | None = None,
    skip_diarization: bool = False,
) -> dict[str, str]:
    """
    Import all audio files from a directory, skipping already-processed files.
    
    This is the recommended entry point for batch importing podcasts.
    Files are deduplicated by content hash.
    
    Args:
        directory: Path to directory containing audio files.
        conn: Database connection. Creates one if None.
        extensions: Set of file extensions to process. Defaults to {".mp3", ".m4a"}.
        series_id: Optional series ID to assign to all episodes.
        skip_diarization: If True, skip speaker diarization.
        
    Returns:
        Dict mapping file paths to status strings:
        - "processed": Successfully processed
        - "skipped": Already in database
        - "error: <message>": Processing failed
    """
    directory = Path(directory)
    
    if not directory.is_dir():
        raise ValueError(f"Not a directory: {directory}")
    
    if extensions is None:
        extensions = {".mp3", ".m4a", ".wav", ".flac", ".ogg"}
    
    # Normalize extensions to lowercase with leading dot
    extensions = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions}
    
    # Find all audio files
    audio_files = [
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in extensions
    ]
    
    if not audio_files:
        print(f"No audio files found in {directory}")
        return {}
    
    print(f"Found {len(audio_files)} audio files in {directory}")
    
    # Create connection if not provided
    own_conn = conn is None
    if own_conn:
        conn = pool.getconn()
    
    results: dict[str, str] = {}
    processed_count = 0
    skipped_count = 0
    error_count = 0
    
    try:
        for i, file_path in enumerate(sorted(audio_files), 1):
            print(f"\n{'='*60}")
            print(f"[{i}/{len(audio_files)}] {file_path.name}")
            print(f"{'='*60}")
            
            try:
                # Check if already processed first (quick check)
                existing = is_already_processed(conn, file_path)
                if existing:
                    print(f"⏭️  Skipping (already processed): {file_path.name}")
                    results[str(file_path)] = "skipped"
                    skipped_count += 1
                    continue
                
                # Process the file
                episode = process_episode(
                    file_path,
                    series_id=series_id,
                    conn=conn,
                    skip_diarization=skip_diarization,
                    force_reprocess=False,
                )
                results[str(file_path)] = "processed"
                processed_count += 1
                
            except Exception as e:
                print(f"❌ Error: {e}")
                results[str(file_path)] = f"error: {e}"
                error_count += 1
        
        # Commit all changes if we own the connection
        if own_conn:
            conn.commit()
            print("\n✅ All changes committed to database")
        
    except Exception as e:
        if own_conn:
            conn.rollback()
        raise
    finally:
        if own_conn:
            pool.putconn(conn)
    
    # Summary
    print(f"\n{'='*60}")
    print(f"Import complete:")
    print(f"  ✅ Processed: {processed_count}")
    print(f"  ⏭️  Skipped:   {skipped_count}")
    print(f"  ❌ Errors:    {error_count}")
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
