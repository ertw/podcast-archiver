# web/app.py
"""
FastAPI web application for reviewing and naming speakers.
"""
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, Request, Form, Depends, HTTPException
from typing import Optional
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.templating import Jinja2Templates
from starlette.middleware.base import BaseHTTPMiddleware
from sqlalchemy import select, func
from sqlalchemy.orm import Session, selectinload

from config import get_config
from database import engine, Speaker, Segment, Episode, Series, FeedEpisode, TranscriptionJob, Pipeline, PipelineRun
from pipeline.speaker import rename_speaker
from pipeline.rss import fetch_feed, RSSFetchError
from pipeline.media import cache_podcast_image, cache_episode_image, get_cached_image_path, MediaDownloadError
from pipeline.worker import process_next_job, WorkerError
from pipeline.definitions import get_default_pipeline, list_active_pipelines, create_or_get_pipeline
from pipeline.api import get_episode_runs, is_episode_processed, get_latest_run
from datetime import datetime, timezone
import time


def _log(msg: str) -> None:
    """Print debug message with timestamp."""
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[WEB {timestamp}] {msg}")

# Initialize FastAPI app
app = FastAPI(title="Podcast Archiver - Speaker Review")

# Setup templates
templates = Jinja2Templates(directory="web/templates")

# Add custom Jinja2 filter for extracting filename from path
def basename_filter(path: str) -> str:
    """Extract filename from a path string."""
    return Path(path).name

templates.env.filters["basename"] = basename_filter

# Add current time to template context
class CurrentTimeMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request.state.now = datetime.now(timezone.utc)
        response = await call_next(request)
        return response

app.add_middleware(CurrentTimeMiddleware)

# Mount static files
app.mount("/static", StaticFiles(directory="web/static"), name="static")

# Mount audio files
config = get_config()
audio_dir = config.output_wav_dir.resolve()
app.mount("/audio", StaticFiles(directory=str(audio_dir)), name="audio")

# Mount media files (cached images)
media_dir = Path("./media")
media_dir.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=str(media_dir)), name="media")


def get_db():
    """
    Database session dependency.
    
    Yields:
        SQLAlchemy session.
    """
    with Session(engine) as session:
        yield session


@app.get("/", response_class=RedirectResponse)
def root():
    """
    Redirect root to speakers list.
    
    Returns:
        Redirect to /speakers.
    """
    return RedirectResponse(url="/speakers")


@app.get("/speakers", response_class=HTMLResponse)
def list_speakers(request: Request, db: Session = Depends(get_db)):
    """
    List all speakers, unverified first.
    
    Args:
        request: FastAPI request object.
        db: Database session.
        
    Returns:
        HTML template with speakers list.
    """
    # Query speakers with segment counts
    stmt = (
        select(
            Speaker,
            func.count(Segment.id).label("segment_count")
        )
        .outerjoin(Segment, Speaker.id == Segment.speaker_id)
        .group_by(Speaker.id)
        .order_by(Speaker.is_verified, Speaker.name)
    )
    
    results = db.execute(stmt).all()
    
    speakers = []
    for speaker, segment_count in results:
        speakers.append({
            "speaker": speaker,
            "segment_count": segment_count or 0,
        })
    
    return templates.TemplateResponse(
        "speakers.html",
        {
            "request": request,
            "speakers": speakers,
        }
    )


@app.get("/speakers/{speaker_id}", response_class=HTMLResponse)
def speaker_detail(request: Request, speaker_id: str, db: Session = Depends(get_db)):
    """
    Show speaker detail page with audio samples.
    
    Args:
        request: FastAPI request object.
        speaker_id: Speaker UUID string.
        db: Database session.
        
    Returns:
        HTML template with speaker details and segments.
        
    Raises:
        HTTPException: If speaker not found.
    """
    try:
        speaker_uuid = UUID(speaker_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid speaker ID format")
    
    speaker = db.get(Speaker, speaker_uuid)
    if speaker is None:
        raise HTTPException(status_code=404, detail="Speaker not found")
    
    # Get sample segments for this speaker (limit to 10 for review)
    stmt = (
        select(Segment)
        .join(Episode, Segment.episode_id == Episode.id)
        .where(Segment.speaker_id == speaker_uuid)
        .order_by(Segment.start_time)
        .limit(10)
    )
    
    segments = db.execute(stmt).scalars().all()
    
    # Get segment count
    segment_count = db.scalar(
        select(func.count(Segment.id))
        .where(Segment.speaker_id == speaker_uuid)
    ) or 0
    
    return templates.TemplateResponse(
        "speaker_detail.html",
        {
            "request": request,
            "speaker": speaker,
            "segments": segments,
            "segment_count": segment_count,
        }
    )


@app.post("/speakers/{speaker_id}/rename", response_class=HTMLResponse)
def rename_speaker_endpoint(
    speaker_id: str,
    name: str = Form(...),
    db: Session = Depends(get_db),
):
    """
    Rename a speaker (htmx partial response).
    
    Args:
        speaker_id: Speaker UUID string.
        name: New speaker name.
        db: Database session.
        
    Returns:
        HTML fragment with updated speaker name.
        
    Raises:
        HTTPException: If speaker not found or rename fails.
    """
    try:
        speaker_uuid = UUID(speaker_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid speaker ID format")
    
    if not name.strip():
        raise HTTPException(status_code=400, detail="Name cannot be empty")
    
    try:
        speaker = rename_speaker(db, speaker_uuid, name.strip(), verify=True)
        db.commit()
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    
    # Return HTML fragment for htmx to swap in
    verified_class = "verified" if speaker.is_verified else ""
    return HTMLResponse(
        f'<span id="speaker-name" class="speaker-name {verified_class}">{speaker.name}</span>'
    )


# ============================================================================
# RSS Feed Routes
# ============================================================================

@app.get("/feeds", response_class=HTMLResponse)
def list_feeds(request: Request, db: Session = Depends(get_db)):
    """
    List all RSS feeds with cover images.
    
    Args:
        request: FastAPI request object.
        db: Database session.
        
    Returns:
        HTML template with feeds list.
    """
    feeds = db.execute(select(Series).where(Series.rss_url.isnot(None))).scalars().all()
    
    return templates.TemplateResponse(
        "feeds.html",
        {
            "request": request,
            "feeds": feeds,
        }
    )


@app.post("/feeds", response_class=RedirectResponse)
def add_feed(rss_url: str = Form(...), db: Session = Depends(get_db)):
    """
    Add a new RSS feed and fetch episodes.
    
    Args:
        rss_url: URL of the RSS feed.
        db: Database session.
        
    Returns:
        Redirect to feed detail page.
        
    Raises:
        HTTPException: If RSS fetch fails or feed already exists.
    """
    total_start = time.time()
    _log(f"=== Adding new RSS feed: {rss_url} ===")
    
    # Check if feed already exists
    _log("Checking for existing feed...")
    existing = db.scalar(select(Series).where(Series.rss_url == rss_url))
    if existing:
        _log(f"Feed already exists: {existing.title}")
        raise HTTPException(status_code=400, detail=f"Feed already exists: {existing.title}")
    
    try:
        # Fetch and parse RSS feed
        _log("Fetching RSS feed...")
        fetch_start = time.time()
        feed_info, all_episodes = fetch_feed(rss_url)
        _log(f"RSS fetch complete in {time.time() - fetch_start:.2f}s - Found {len(all_episodes)} episodes")
        
        # TODO: Remove this limit after testing
        MAX_EPISODES = 5
        episodes = all_episodes[:MAX_EPISODES]
        _log(f"⚠️  DEBUG MODE: Limiting to first {MAX_EPISODES} episodes (out of {len(all_episodes)})")
        
        # Create or get series
        _log(f"Creating series: {feed_info.title}")
        series = Series(
            title=feed_info.title,
            author=feed_info.author,
            rss_url=rss_url,
            image_url=feed_info.image_url,
            last_fetched=datetime.utcnow(),
        )
        db.add(series)
        db.flush()
        _log(f"Series created with ID: {series.id}")
        
        # Cache podcast image if available
        if feed_info.image_url:
            try:
                _log(f"Caching podcast cover image...")
                img_start = time.time()
                cached_path = cache_podcast_image(str(series.id), feed_info.image_url)
                series.image_cached_path = cached_path
                _log(f"Podcast image cached in {time.time() - img_start:.2f}s")
            except MediaDownloadError as e:
                _log(f"WARNING: Failed to cache podcast image: {e}")
        
        # Create feed episodes
        _log(f"Processing {len(episodes)} episodes...")
        episodes_created = 0
        images_cached = 0
        images_failed = 0
        
        for idx, ep_info in enumerate(episodes, 1):
            if idx % 10 == 0 or idx == 1:
                _log(f"  Processing episode {idx}/{len(episodes)}: {ep_info.title[:50]}...")
            
            # Check if episode already exists by GUID
            existing_ep = db.scalar(
                select(FeedEpisode).where(
                    FeedEpisode.series_id == series.id,
                    FeedEpisode.guid == ep_info.guid
                )
            )
            
            if existing_ep:
                continue  # Skip duplicates
            
            feed_episode = FeedEpisode(
                series_id=series.id,
                guid=ep_info.guid,
                title=ep_info.title,
                description=ep_info.description,
                audio_url=ep_info.audio_url,
                image_url=ep_info.image_url,
                duration_seconds=ep_info.duration_seconds,
                pub_date=ep_info.pub_date,
            )
            db.add(feed_episode)
            episodes_created += 1
            
            # Cache episode image if available
            if ep_info.image_url:
                try:
                    cached_path = cache_episode_image(str(series.id), str(feed_episode.id), ep_info.image_url)
                    feed_episode.image_cached_path = cached_path
                    images_cached += 1
                except MediaDownloadError as e:
                    images_failed += 1
                    if images_failed <= 3:
                        _log(f"  WARNING: Failed to cache episode image: {e}")
                    elif images_failed == 4:
                        _log(f"  WARNING: Suppressing further image cache errors...")
        
        _log(f"Episodes processing complete: {episodes_created} created, {images_cached} images cached, {images_failed} failed")
        
        _log("Committing to database...")
        commit_start = time.time()
        db.commit()
        _log(f"Database commit complete in {time.time() - commit_start:.2f}s")
        
        total_elapsed = time.time() - total_start
        _log(f"=== Feed added successfully in {total_elapsed:.2f}s ===")
        
        return RedirectResponse(url=f"/feeds/{series.id}", status_code=303)
        
    except RSSFetchError as e:
        _log(f"ERROR: RSS fetch failed: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/feeds/{feed_id}", response_class=HTMLResponse)
def feed_detail(request: Request, feed_id: str, page: int = 1, db: Session = Depends(get_db)):
    """
    Show feed detail with paginated episodes.
    
    Args:
        request: FastAPI request object.
        feed_id: Series UUID string.
        page: Page number (1-indexed).
        db: Database session.
        
    Returns:
        HTML template with feed details and episodes.
        
    Raises:
        HTTPException: If feed not found.
    """
    try:
        feed_uuid = UUID(feed_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid feed ID format")
    
    feed = db.get(Series, feed_uuid)
    if feed is None or feed.rss_url is None:
        raise HTTPException(status_code=404, detail="Feed not found")
    
    # Paginate episodes (20 per page)
    per_page = 20
    offset = (page - 1) * per_page
    
    stmt = (
        select(FeedEpisode)
        .where(FeedEpisode.series_id == feed_uuid)
        .options(selectinload(FeedEpisode.transcription_jobs))
        .order_by(FeedEpisode.pub_date.desc().nulls_last(), FeedEpisode.id.desc())
        .offset(offset)
        .limit(per_page)
    )
    
    episodes = db.execute(stmt).scalars().all()
    
    # Get total count for pagination
    total_count = db.scalar(
        select(func.count(FeedEpisode.id))
        .where(FeedEpisode.series_id == feed_uuid)
    ) or 0
    
    total_pages = (total_count + per_page - 1) // per_page
    
    # Get active pipelines for dropdown
    pipelines = list_active_pipelines(db)
    
    return templates.TemplateResponse(
        "feed_detail.html",
        {
            "request": request,
            "feed": feed,
            "episodes": episodes,
            "page": page,
            "total_pages": total_pages,
            "total_count": total_count,
            "pipelines": pipelines,
        }
    )


@app.post("/feeds/{feed_id}/delete", response_class=RedirectResponse)
def delete_feed(feed_id: str, db: Session = Depends(get_db)):
    """
    Delete a feed and all its episodes.
    
    Args:
        feed_id: Series UUID string.
        db: Database session.
        
    Returns:
        Redirect to feeds list.
        
    Raises:
        HTTPException: If feed not found.
    """
    try:
        feed_uuid = UUID(feed_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid feed ID format")
    
    feed = db.get(Series, feed_uuid)
    if feed is None:
        raise HTTPException(status_code=404, detail="Feed not found")
    
    db.delete(feed)
    db.commit()
    
    return RedirectResponse(url="/feeds", status_code=303)


@app.post("/feeds/{feed_id}/refresh", response_class=RedirectResponse)
def refresh_feed(feed_id: str, db: Session = Depends(get_db)):
    """
    Re-fetch RSS feed and discover new episodes.
    
    Args:
        feed_id: Series UUID string.
        db: Database session.
        
    Returns:
        Redirect to feed detail page.
        
    Raises:
        HTTPException: If feed not found or refresh fails.
    """
    try:
        feed_uuid = UUID(feed_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid feed ID format")
    
    feed = db.get(Series, feed_uuid)
    if feed is None or feed.rss_url is None:
        raise HTTPException(status_code=404, detail="Feed not found")
    
    try:
        # Fetch and parse RSS feed
        feed_info, episodes = fetch_feed(feed.rss_url)
        
        # Update feed metadata
        feed.title = feed_info.title
        feed.author = feed_info.author
        feed.image_url = feed_info.image_url
        feed.last_fetched = datetime.utcnow()
        
        # Update cached image if URL changed
        if feed_info.image_url and feed_info.image_url != feed.image_url:
            try:
                cached_path = cache_podcast_image(str(feed.id), feed_info.image_url)
                feed.image_cached_path = cached_path
            except MediaDownloadError as e:
                print(f"Warning: Failed to cache podcast image: {e}")
        
        # Get existing GUIDs to avoid duplicates
        existing_guids_result = db.execute(
            select(FeedEpisode.guid)
            .where(FeedEpisode.series_id == feed_uuid)
        ).scalars().all()
        existing_guids = set(existing_guids_result)
        
        # Add new episodes
        new_count = 0
        for ep_info in episodes:
            if ep_info.guid in existing_guids:
                continue
            
            feed_episode = FeedEpisode(
                series_id=feed.id,
                guid=ep_info.guid,
                title=ep_info.title,
                description=ep_info.description,
                audio_url=ep_info.audio_url,
                image_url=ep_info.image_url,
                duration_seconds=ep_info.duration_seconds,
                pub_date=ep_info.pub_date,
            )
            db.add(feed_episode)
            new_count += 1
            
            # Cache episode image if available
            if ep_info.image_url:
                try:
                    cached_path = cache_episode_image(str(feed.id), str(feed_episode.id), ep_info.image_url)
                    feed_episode.image_cached_path = cached_path
                except MediaDownloadError as e:
                    print(f"Warning: Failed to cache episode image: {e}")
        
        db.commit()
        
        return RedirectResponse(url=f"/feeds/{feed.id}", status_code=303)
        
    except RSSFetchError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/feeds/{feed_id}/episodes", response_class=HTMLResponse)
def feed_episodes_partial(request: Request, feed_id: str, page: int = 1, db: Session = Depends(get_db)):
    """
    HTMX partial for paginated episode list.
    
    Args:
        request: FastAPI request object.
        feed_id: Series UUID string.
        page: Page number (1-indexed).
        db: Database session.
        
    Returns:
        HTML fragment with episode rows.
    """
    try:
        feed_uuid = UUID(feed_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid feed ID format")
    
    per_page = 20
    offset = (page - 1) * per_page
    
    stmt = (
        select(FeedEpisode)
        .where(FeedEpisode.series_id == feed_uuid)
        .options(selectinload(FeedEpisode.transcription_jobs))
        .order_by(FeedEpisode.pub_date.desc().nulls_last(), FeedEpisode.id.desc())
        .offset(offset)
        .limit(per_page)
    )
    
    episodes = db.execute(stmt).scalars().all()
    
    # Get active pipelines for dropdown
    pipelines = list_active_pipelines(db)
    
    return templates.TemplateResponse(
        "episode_row.html",
        {
            "request": request,
            "episodes": episodes,
            "pipelines": pipelines,
        }
    )


# ============================================================================
# Episode Routes
# ============================================================================

@app.post("/episodes/{episode_id}/transcribe", response_class=RedirectResponse)
def queue_episode_transcription(
    episode_id: str,
    pipeline_id: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    """
    Queue an episode for transcription.
    
    Args:
        episode_id: FeedEpisode UUID string.
        pipeline_id: Optional Pipeline UUID string. Defaults to "Default" pipeline.
        db: Database session.
        
    Returns:
        Redirect to feed detail page.
        
    Raises:
        HTTPException: If episode not found or already queued.
    """
    try:
        episode_uuid = UUID(episode_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid episode ID format")
    
    feed_episode = db.get(FeedEpisode, episode_uuid)
    if feed_episode is None:
        raise HTTPException(status_code=404, detail="Episode not found")
    
    # Check if already has a pending or in_progress job
    existing_job = db.scalar(
        select(TranscriptionJob)
        .where(
            TranscriptionJob.feed_episode_id == episode_uuid,
            TranscriptionJob.status.in_(["pending", "in_progress"])
        )
    )
    
    if existing_job:
        raise HTTPException(status_code=400, detail="Episode is already queued or being processed")
    
    # Get pipeline (default if not specified)
    if pipeline_id:
        try:
            pipeline_uuid = UUID(pipeline_id)
            pipeline = db.get(Pipeline, pipeline_uuid)
            if pipeline is None:
                raise HTTPException(status_code=404, detail="Pipeline not found")
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid pipeline ID format")
    else:
        pipeline = get_default_pipeline(db)
    
    # Create transcription job
    job = TranscriptionJob(
        feed_episode_id=feed_episode.id,
        pipeline_id=pipeline.id,
        status="pending",
        priority=1000,  # Default priority (FIFO)
    )
    db.add(job)
    db.commit()
    
    return RedirectResponse(url=f"/feeds/{feed_episode.series_id}", status_code=303)


# ============================================================================
# Pipeline Routes
# ============================================================================

@app.get("/pipelines", response_class=HTMLResponse)
def list_pipelines(request: Request, db: Session = Depends(get_db)):
    """
    List all pipelines.
    
    Args:
        request: FastAPI request object.
        db: Database session.
        
    Returns:
        HTML template with pipelines list.
    """
    pipelines = list_active_pipelines(db)
    
    return templates.TemplateResponse(
        "pipelines.html",
        {
            "request": request,
            "pipelines": pipelines,
        }
    )


@app.post("/pipelines", response_class=RedirectResponse)
def create_pipeline(
    name: str = Form(...),
    whisper_model: str = Form(...),
    diarization_model: str = Form(...),
    embedding_model: str = Form(...),
    speaker_threshold: float = Form(0.85),
    consolidate_segments: bool = Form(True),
    description: str | None = Form(None),
    db: Session = Depends(get_db),
):
    """
    Create a new pipeline configuration.
    
    Args:
        name: Pipeline name.
        whisper_model: Whisper model identifier.
        diarization_model: Diarization model identifier.
        embedding_model: Embedding model identifier.
        speaker_threshold: Similarity threshold (0.0-1.0).
        consolidate_segments: Whether to consolidate segments.
        description: Optional description.
        db: Database session.
        
    Returns:
        Redirect to pipelines list.
    """
    pipeline, created = create_or_get_pipeline(
        db,
        name=name,
        whisper_model=whisper_model,
        diarization_model=diarization_model,
        embedding_model=embedding_model,
        speaker_similarity_threshold=speaker_threshold,
        consolidate_segments=consolidate_segments,
        description=description,
    )
    db.commit()
    
    return RedirectResponse(url="/pipelines", status_code=303)


@app.get("/pipelines/{pipeline_id}", response_class=HTMLResponse)
def pipeline_detail(request: Request, pipeline_id: str, db: Session = Depends(get_db)):
    """
    Show pipeline detail with runs.
    
    Args:
        request: FastAPI request object.
        pipeline_id: Pipeline UUID string.
        db: Database session.
        
    Returns:
        HTML template with pipeline details.
        
    Raises:
        HTTPException: If pipeline not found.
    """
    try:
        pipeline_uuid = UUID(pipeline_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid pipeline ID format")
    
    pipeline = db.get(Pipeline, pipeline_uuid)
    if pipeline is None:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    
    # Get run count
    run_count = db.scalar(
        select(func.count(PipelineRun.id))
        .where(PipelineRun.pipeline_id == pipeline_uuid)
    ) or 0
    
    return templates.TemplateResponse(
        "pipeline_detail.html",
        {
            "request": request,
            "pipeline": pipeline,
            "run_count": run_count,
        }
    )


@app.get("/episodes/{episode_id}/runs", response_class=HTMLResponse)
def episode_runs(request: Request, episode_id: str, db: Session = Depends(get_db)):
    """
    Show all pipeline runs for an episode, grouped by pipeline.
    
    Args:
        request: FastAPI request object.
        episode_id: Episode UUID string.
        db: Database session.
        
    Returns:
        HTML template with runs grouped by pipeline.
        
    Raises:
        HTTPException: If episode not found.
    """
    try:
        episode_uuid = UUID(episode_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid episode ID format")
    
    episode = db.get(Episode, episode_uuid)
    if episode is None:
        raise HTTPException(status_code=404, detail="Episode not found")
    
    # Get runs grouped by pipeline
    runs_by_pipeline = get_episode_runs(db, episode_uuid)
    
    # Load pipeline details for each group
    pipelines = {}
    for pipeline_id in runs_by_pipeline.keys():
        pipelines[pipeline_id] = db.get(Pipeline, pipeline_id)
    
    return templates.TemplateResponse(
        "episode_runs.html",
        {
            "request": request,
            "episode": episode,
            "runs_by_pipeline": runs_by_pipeline,
            "pipelines": pipelines,
        }
    )


# ============================================================================
# Queue Routes
# ============================================================================

@app.get("/queue", response_class=HTMLResponse)
def queue_page(request: Request, db: Session = Depends(get_db)):
    """
    Queue management page with job list.
    
    Args:
        request: FastAPI request object.
        db: Database session.
        
    Returns:
        HTML template with queue status.
    """
    # Get all jobs ordered by priority, then created_at
    stmt = (
        select(TranscriptionJob)
        .order_by(TranscriptionJob.priority, TranscriptionJob.created_at)
    )
    
    jobs = db.execute(stmt).scalars().all()
    
    # Calculate position for pending jobs
    pending_jobs = [j for j in jobs if j.status == "pending"]
    job_positions = {}
    for idx, job in enumerate(pending_jobs, 1):
        job_positions[job.id] = idx
    
    return templates.TemplateResponse(
        "queue.html",
        {
            "request": request,
            "jobs": jobs,
            "job_positions": job_positions,
        }
    )


@app.post("/queue/process", response_class=HTMLResponse)
def process_queue(request: Request, db: Session = Depends(get_db)):
    """
    Manually trigger processing of next pending job.
    
    Args:
        request: FastAPI request object.
        db: Database session.
        
    Returns:
        Redirect to queue page with status message.
        
    Raises:
        HTTPException: If processing fails or queue is empty.
    """
    try:
        job = process_next_job(db)
        
        if job is None:
            return RedirectResponse(url="/queue?message=Queue+is+empty", status_code=303)
        
        return RedirectResponse(url="/queue?message=Job+started", status_code=303)
        
    except WorkerError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/queue/status", response_class=HTMLResponse)
def queue_status(request: Request, db: Session = Depends(get_db)):
    """
    HTMX partial for queue status updates.
    
    Args:
        request: FastAPI request object.
        db: Database session.
        
    Returns:
        HTML fragment with updated queue status.
    """
    # Get all jobs ordered by priority, then created_at
    stmt = (
        select(TranscriptionJob)
        .options(selectinload(TranscriptionJob.feed_episode).selectinload(FeedEpisode.series))
        .order_by(TranscriptionJob.priority, TranscriptionJob.created_at)
    )
    
    jobs = db.execute(stmt).scalars().all()
    
    # Calculate position for pending jobs
    pending_jobs = [j for j in jobs if j.status == "pending"]
    job_positions = {}
    for idx, job in enumerate(pending_jobs, 1):
        job_positions[job.id] = idx
    
    return templates.TemplateResponse(
        "queue_status.html",
        {
            "request": request,
            "jobs": jobs,
            "job_positions": job_positions,
        }
    )
