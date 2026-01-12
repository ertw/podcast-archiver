"""
Worker function for processing transcription jobs from the queue.
"""
import tempfile
from datetime import datetime
from pathlib import Path
from uuid import UUID

import httpx
import psycopg

from database import pool
from pipeline.processor import run_pipeline, get_or_create_episode, normalize_audio, get_or_create_series
from pipeline.exceptions import PipelineError
from pipeline.audio import get_file_hash


class WorkerError(PipelineError):
    """Raised when worker processing fails."""
    pass


def process_next_job(conn: psycopg.Connection) -> dict | None:
    """
    Process the next pending job in the queue.
    
    Called manually via POST /queue/process. Does NOT poll automatically.
    
    Args:
        conn: Database connection.
        
    Returns:
        The processed job dict, or None if queue is empty.
        
    Raises:
        WorkerError: If processing fails.
    """
    with conn.cursor() as cur:
        # Check if any job is already in progress
        cur.execute("SELECT id FROM transcription_jobs WHERE status = 'in_progress' LIMIT 1")
        in_progress = cur.fetchone()
        
        if in_progress:
            raise WorkerError("A transcription job is already in progress", details=str(in_progress[0]))
        
        # Get next pending job ordered by priority, then created_at
        # Use FOR UPDATE SKIP LOCKED to prevent race conditions
        cur.execute("""
            SELECT * FROM transcription_jobs 
            WHERE status = 'pending'
            ORDER BY priority ASC, created_at ASC
            LIMIT 1
            FOR UPDATE SKIP LOCKED
        """)
        
        job_row = cur.fetchone()
        
        if job_row is None:
            return None
        
        job = {
            "id": job_row[0],
            "feed_episode_id": job_row[1],
            "pipeline_id": job_row[2],
            "status": job_row[3],
            "priority": job_row[4],
            "error_message": job_row[5],
            "created_at": job_row[6],
            "started_at": job_row[7],
            "completed_at": job_row[8],
        }
        
        # Load the feed episode
        cur.execute("SELECT * FROM feed_episodes WHERE id = %s", [job["feed_episode_id"]])
        feed_row = cur.fetchone()
        
        if feed_row is None:
            cur.execute("""
                UPDATE transcription_jobs 
                SET status = 'failed', error_message = %s, completed_at = %s
                WHERE id = %s
            """, [f"FeedEpisode {job['feed_episode_id']} not found", datetime.utcnow(), job["id"]])
            conn.commit()
            return job
        
        feed_episode = {
            "id": feed_row[0],
            "series_id": feed_row[1],
            "guid": feed_row[2],
            "title": feed_row[3],
            "description": feed_row[4],
            "audio_url": feed_row[5],
            "image_url": feed_row[6],
            "image_cached_path": feed_row[7],
            "duration_seconds": feed_row[8],
            "pub_date": feed_row[9],
            "episode_id": feed_row[10],
        }
        
        # Update job status to in_progress
        cur.execute("""
            UPDATE transcription_jobs 
            SET status = 'in_progress', started_at = %s
            WHERE id = %s
        """, [datetime.utcnow(), job["id"]])
        conn.commit()
    
    temp_file = None
    
    try:
        # Download audio file to temp directory
        print(f"Downloading audio from {feed_episode['audio_url']}...")
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            temp_file = Path(tmp.name)
            
            with httpx.Client(timeout=300.0) as client:  # 5 minute timeout for large files
                response = client.get(feed_episode["audio_url"], follow_redirects=True)
                response.raise_for_status()
                temp_file.write_bytes(response.content)
        
        print(f"Downloaded {temp_file.stat().st_size / 1024 / 1024:.1f} MB")
        
        # Load pipeline from job
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM pipelines WHERE id = %s", [job["pipeline_id"]])
            pipeline_row = cur.fetchone()
            
            if pipeline_row is None:
                raise WorkerError(f"Pipeline {job['pipeline_id']} not found", details=str(job["id"]))
            
            pipeline = {
                "id": pipeline_row[0],
                "name": pipeline_row[1],
                "description": pipeline_row[2],
                "whisper_model": pipeline_row[3],
                "diarization_model": pipeline_row[4],
                "embedding_model": pipeline_row[5],
                "speaker_similarity_threshold": pipeline_row[6],
                "consolidate_segments": pipeline_row[7],
                "config_hash": pipeline_row[8],
                "created_at": pipeline_row[9],
                "is_active": pipeline_row[10],
            }
        
        # Normalize audio and get metadata
        from pipeline.models import AudioMetadata
        wav_path, metadata, source_hash = normalize_audio(temp_file)
        
        # Get or create series
        series = get_or_create_series(conn, metadata, feed_episode["series_id"])
        
        # Get or create episode
        episode = get_or_create_episode(
            conn,
            feed_episode,
            wav_path,
            metadata,
            source_hash,
            series["id"],
        )
        
        # Execute pipeline
        run = run_pipeline(
            audio_path=temp_file,
            pipeline=pipeline,
            episode=episode,
            conn=conn,
        )
        
        # Link the feed episode to the processed episode
        with conn.cursor() as cur:
            cur.execute("UPDATE feed_episodes SET episode_id = %s WHERE id = %s", 
                       [episode["id"], feed_episode["id"]])
        
        # Update job status to completed
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE transcription_jobs 
                SET status = 'completed', completed_at = %s
                WHERE id = %s
            """, [datetime.utcnow(), job["id"]])
        conn.commit()
        
        print(f"✅ Job {job['id']} completed successfully")
        return job
        
    except Exception as e:
        # Rollback the failed transaction before updating job status
        conn.rollback()
        
        # Update job status to failed
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE transcription_jobs 
                SET status = 'failed', error_message = %s, completed_at = %s
                WHERE id = %s
            """, [str(e), datetime.utcnow(), job["id"]])
        conn.commit()
        
        error_msg = f"Job {job['id']} failed: {e}"
        print(f"❌ {error_msg}")
        raise WorkerError(error_msg, details=str(job["id"])) from e
        
    finally:
        # Clean up temp file
        if temp_file and temp_file.exists():
            try:
                temp_file.unlink()
                print(f"Cleaned up temp file: {temp_file}")
            except Exception as e:
                print(f"Warning: Failed to delete temp file {temp_file}: {e}")
