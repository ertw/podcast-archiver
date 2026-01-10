# pipeline/worker.py
"""
Worker function for processing transcription jobs from the queue.
"""
import tempfile
from datetime import datetime
from pathlib import Path
from uuid import UUID

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from database import TranscriptionJob, FeedEpisode, Episode
from pipeline.processor import process_episode
from pipeline.exceptions import PipelineError


class WorkerError(PipelineError):
    """Raised when worker processing fails."""
    pass


def process_next_job(session: Session) -> TranscriptionJob | None:
    """
    Process the next pending job in the queue.
    
    Called manually via POST /queue/process. Does NOT poll automatically.
    
    Args:
        session: SQLAlchemy session.
        
    Returns:
        The processed job, or None if queue is empty.
        
    Raises:
        WorkerError: If processing fails.
    """
    # Check if any job is already in progress
    in_progress = session.scalar(
        select(TranscriptionJob)
        .where(TranscriptionJob.status == "in_progress")
        .limit(1)
    )
    
    if in_progress:
        raise WorkerError("A transcription job is already in progress", details=str(in_progress.id))
    
    # Get next pending job ordered by priority, then created_at
    stmt = (
        select(TranscriptionJob)
        .where(TranscriptionJob.status == "pending")
        .order_by(TranscriptionJob.priority, TranscriptionJob.created_at)
        .limit(1)
        .with_for_update(skip_locked=True)  # Prevent race conditions
    )
    
    job = session.execute(stmt).scalar_one_or_none()
    
    if job is None:
        return None
    
    # Load the feed episode
    feed_episode = session.get(FeedEpisode, job.feed_episode_id)
    if feed_episode is None:
        job.status = "failed"
        job.error_message = f"FeedEpisode {job.feed_episode_id} not found"
        job.completed_at = datetime.utcnow()
        session.commit()
        return job
    
    # Update job status to in_progress
    job.status = "in_progress"
    job.started_at = datetime.utcnow()
    session.commit()
    
    temp_file = None
    
    try:
        # Download audio file to temp directory
        print(f"Downloading audio from {feed_episode.audio_url}...")
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            temp_file = Path(tmp.name)
            
            with httpx.Client(timeout=300.0) as client:  # 5 minute timeout for large files
                response = client.get(feed_episode.audio_url, follow_redirects=True)
                response.raise_for_status()
                temp_file.write_bytes(response.content)
        
        print(f"Downloaded {temp_file.stat().st_size / 1024 / 1024:.1f} MB")
        
        # Process the episode
        # Use the series_id from feed_episode to ensure correct series association
        episode = process_episode(
            audio_path=temp_file,
            series_id=feed_episode.series_id,
            session=session,
            skip_diarization=False,
            consolidate_segments=True,
            force_reprocess=False,
        )
        
        # Link the feed episode to the processed episode
        feed_episode.episode_id = episode.id
        session.flush()
        
        # Update job status to completed
        job.status = "completed"
        job.completed_at = datetime.utcnow()
        session.commit()
        
        print(f"✅ Job {job.id} completed successfully")
        return job
        
    except Exception as e:
        # Update job status to failed
        job.status = "failed"
        job.error_message = str(e)
        job.completed_at = datetime.utcnow()
        session.commit()
        
        error_msg = f"Job {job.id} failed: {e}"
        print(f"❌ {error_msg}")
        raise WorkerError(error_msg, details=str(job.id)) from e
        
    finally:
        # Clean up temp file
        if temp_file and temp_file.exists():
            try:
                temp_file.unlink()
                print(f"Cleaned up temp file: {temp_file}")
            except Exception as e:
                print(f"Warning: Failed to delete temp file {temp_file}: {e}")
