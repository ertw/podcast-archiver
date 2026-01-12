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
import psycopg
from psycopg.rows import dict_row

from config import get_config
from database import get_conn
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


# get_conn is imported from database module


@app.get("/", response_class=RedirectResponse)
def root():
    """
    Redirect root to speakers list.
    
    Returns:
        Redirect to /speakers.
    """
    return RedirectResponse(url="/speakers")


@app.get("/speakers", response_class=HTMLResponse)
def list_speakers(request: Request, conn: psycopg.Connection = Depends(get_conn)):
    """
    List all speakers, unverified first.
    
    Args:
        request: FastAPI request object.
        conn: Database connection.
        
    Returns:
        HTML template with speakers list.
    """
    # Query speakers with segment counts
    with conn.cursor() as cur:
        cur.execute("""
            SELECT 
                s.id, s.name, s.embedding_v512, s.embedding_model, s.is_verified,
                COUNT(seg.id) as segment_count
            FROM speakers s
            LEFT JOIN segments seg ON s.id = seg.speaker_id
            GROUP BY s.id, s.name, s.embedding_v512, s.embedding_model, s.is_verified
            ORDER BY s.is_verified, s.name
        """)
        
        rows = cur.fetchall()
        
        speakers = []
        for row in rows:
            speakers.append({
                "speaker": {
                    "id": row[0],
                    "name": row[1],
                    "embedding_v512": row[2],
                    "embedding_model": row[3],
                    "is_verified": row[4],
                },
                "segment_count": row[5] or 0,
            })
    
    return templates.TemplateResponse(
        "speakers.html",
        {
            "request": request,
            "speakers": speakers,
        }
    )


@app.get("/speakers/{speaker_id}", response_class=HTMLResponse)
def speaker_detail(request: Request, speaker_id: str, conn: psycopg.Connection = Depends(get_conn)):
    """
    Show speaker detail page with audio samples.
    
    Args:
        request: FastAPI request object.
        speaker_id: Speaker UUID string.
        conn: Database connection.
        
    Returns:
        HTML template with speaker details and segments.
        
    Raises:
        HTTPException: If speaker not found.
    """
    try:
        speaker_uuid = UUID(speaker_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid speaker ID format")
    
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM speakers WHERE id = %s", [speaker_uuid])
        row = cur.fetchone()
        
        if row is None:
            raise HTTPException(status_code=404, detail="Speaker not found")
        
        speaker = {
            "id": row[0],
            "name": row[1],
            "embedding_v512": row[2],
            "embedding_model": row[3],
            "is_verified": row[4],
        }
        
        # Get sample segments for this speaker (limit to 10 for review)
        cur.execute("""
            SELECT seg.*, e.title as episode_title, e.file_path as episode_file_path
            FROM segments seg
            JOIN episodes e ON seg.episode_id = e.id
            WHERE seg.speaker_id = %s
            ORDER BY seg.start_time
            LIMIT 10
        """, [speaker_uuid])
        
        segment_rows = cur.fetchall()
        segments = [{
            "id": r[0],
            "pipeline_run_id": r[1],
            "episode_id": r[2],
            "speaker_id": r[3],
            "start_time": r[4],
            "end_time": r[5],
            "text": r[6],
            "text_embedding_v1536": r[7],
            "episode_title": r[8],
            "episode_file_path": r[9],
        } for r in segment_rows]
        
        # Get segment count
        cur.execute("SELECT COUNT(*) FROM segments WHERE speaker_id = %s", [speaker_uuid])
        segment_count = cur.fetchone()[0] or 0
    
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
    conn: psycopg.Connection = Depends(get_conn),
):
    """
    Rename a speaker (htmx partial response).
    
    Args:
        speaker_id: Speaker UUID string.
        name: New speaker name.
        conn: Database connection.
        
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
        speaker = rename_speaker(conn, speaker_uuid, name.strip(), verify=True)
        conn.commit()
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    
    # Return HTML fragment for htmx to swap in
    verified_class = "verified" if speaker["is_verified"] else ""
    return HTMLResponse(
        f'<span id="speaker-name" class="speaker-name {verified_class}">{speaker["name"]}</span>'
    )


# ============================================================================
# RSS Feed Routes
# ============================================================================

@app.get("/feeds", response_class=HTMLResponse)
def list_feeds(request: Request, conn: psycopg.Connection = Depends(get_conn)):
    """
    List all RSS feeds with cover images.
    
    Args:
        request: FastAPI request object.
        conn: Database connection.
        
    Returns:
        HTML template with feeds list.
    """
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM series WHERE rss_url IS NOT NULL ORDER BY title")
        feeds = cur.fetchall()
    
    return templates.TemplateResponse(
        "feeds.html",
        {
            "request": request,
            "feeds": feeds,
        }
    )


@app.post("/feeds", response_class=RedirectResponse)
def add_feed(rss_url: str = Form(...), conn: psycopg.Connection = Depends(get_conn)):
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
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM series WHERE rss_url = %s", [rss_url])
        existing = cur.fetchone()
    if existing:
        _log(f"Feed already exists: {existing['title']}")
        raise HTTPException(status_code=400, detail=f"Feed already exists: {existing['title']}")
    
    try:
        # Fetch and parse RSS feed
        _log("Fetching RSS feed...")
        fetch_start = time.time()
        feed_info, all_episodes = fetch_feed(rss_url)
        _log(f"RSS fetch complete in {time.time() - fetch_start:.2f}s - Found {len(all_episodes)} episodes")
        
        # Limit episodes if MAX_FEED_EPISODES is set (0 = unlimited)
        config = get_config()
        if config.max_feed_episodes > 0:
            episodes = all_episodes[:config.max_feed_episodes]
            _log(f"Limiting to first {config.max_feed_episodes} episodes (out of {len(all_episodes)}) - set MAX_FEED_EPISODES=0 for unlimited")
        else:
            episodes = all_episodes
            _log(f"Importing all {len(all_episodes)} episodes")
        
        # Create or get series
        _log(f"Creating series: {feed_info.title}")
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("""
                INSERT INTO series (title, author, rss_url, image_url, last_fetched)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING *
            """, [
                feed_info.title,
                feed_info.author,
                rss_url,
                feed_info.image_url,
                datetime.utcnow(),
            ])
            series = cur.fetchone()
        _log(f"Series created with ID: {series['id']}")
        
        # Cache podcast image if available
        if feed_info.image_url:
            try:
                _log(f"Caching podcast cover image...")
                img_start = time.time()
                cached_path = cache_podcast_image(str(series['id']), feed_info.image_url)
                with conn.cursor() as cur:
                    cur.execute("UPDATE series SET image_cached_path = %s WHERE id = %s", [cached_path, series['id']])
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
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute("""
                    SELECT * FROM feed_episodes 
                    WHERE series_id = %s AND guid = %s
                """, [series['id'], ep_info.guid])
                existing_ep = cur.fetchone()
            
            if existing_ep:
                continue  # Skip duplicates
            
            # Insert feed episode
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute("""
                    INSERT INTO feed_episodes (
                        series_id, guid, title, description, audio_url, 
                        image_url, duration_seconds, pub_date
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING *
                """, [
                    series['id'],
                    ep_info.guid,
                    ep_info.title,
                    ep_info.description,
                    ep_info.audio_url,
                    ep_info.image_url,
                    ep_info.duration_seconds,
                    ep_info.pub_date,
                ])
                feed_episode = cur.fetchone()
            episodes_created += 1
            
            # Cache episode image if available
            if ep_info.image_url:
                try:
                    cached_path = cache_episode_image(str(series['id']), str(feed_episode['id']), ep_info.image_url)
                    with conn.cursor() as cur:
                        cur.execute("UPDATE feed_episodes SET image_cached_path = %s WHERE id = %s", 
                                  [cached_path, feed_episode['id']])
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
        conn.commit()
        _log(f"Database commit complete in {time.time() - commit_start:.2f}s")
        
        total_elapsed = time.time() - total_start
        _log(f"=== Feed added successfully in {total_elapsed:.2f}s ===")
        
        return RedirectResponse(url=f"/feeds/{series['id']}", status_code=303)
        
    except RSSFetchError as e:
        _log(f"ERROR: RSS fetch failed: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/feeds/{feed_id}", response_class=HTMLResponse)
def feed_detail(request: Request, feed_id: str, page: int = 1, conn: psycopg.Connection = Depends(get_conn)):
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
    
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM series WHERE id = %s", [feed_uuid])
        feed = cur.fetchone()
    if feed is None or feed['rss_url'] is None:
        raise HTTPException(status_code=404, detail="Feed not found")
    
    # Paginate episodes (20 per page)
    per_page = 20
    offset = (page - 1) * per_page
    
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            SELECT fe.*, 
                   COALESCE(json_agg(tj.*) FILTER (WHERE tj.id IS NOT NULL), '[]') as transcription_jobs
            FROM feed_episodes fe
            LEFT JOIN transcription_jobs tj ON tj.feed_episode_id = fe.id
            WHERE fe.series_id = %s
            GROUP BY fe.id
            ORDER BY fe.pub_date DESC NULLS LAST, fe.id DESC
            OFFSET %s LIMIT %s
        """, [feed_uuid, offset, per_page])
        episodes = cur.fetchall()
    
    # Get total count for pagination
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM feed_episodes WHERE series_id = %s", [feed_uuid])
        total_count = cur.fetchone()[0] or 0
    
    total_pages = (total_count + per_page - 1) // per_page
    
    # Get active pipelines for dropdown
    pipelines = list_active_pipelines(conn)
    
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
def delete_feed(feed_id: str, conn: psycopg.Connection = Depends(get_conn)):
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
    
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM series WHERE id = %s", [feed_uuid])
        feed = cur.fetchone()
    if feed is None:
        raise HTTPException(status_code=404, detail="Feed not found")
    
    with conn.cursor() as cur:
        cur.execute("DELETE FROM series WHERE id = %s", [feed_uuid])
    conn.commit()
    
    return RedirectResponse(url="/feeds", status_code=303)


@app.post("/feeds/{feed_id}/refresh", response_class=RedirectResponse)
def refresh_feed(feed_id: str, conn: psycopg.Connection = Depends(get_conn)):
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
    
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM series WHERE id = %s", [feed_uuid])
        feed = cur.fetchone()
    if feed is None or feed['rss_url'] is None:
        raise HTTPException(status_code=404, detail="Feed not found")
    
    try:
        # Fetch and parse RSS feed
        feed_info, episodes = fetch_feed(feed['rss_url'])
        
        # Update feed metadata
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE series 
                SET title = %s, author = %s, image_url = %s, last_fetched = %s
                WHERE id = %s
            """, [
                feed_info.title,
                feed_info.author,
                feed_info.image_url,
                datetime.utcnow(),
                feed_uuid,
            ])
        
        # Update cached image if URL changed
        if feed_info.image_url and feed_info.image_url != feed['image_url']:
            try:
                cached_path = cache_podcast_image(str(feed['id']), feed_info.image_url)
                with conn.cursor() as cur:
                    cur.execute("UPDATE series SET image_cached_path = %s WHERE id = %s", 
                              [cached_path, feed_uuid])
            except MediaDownloadError as e:
                print(f"Warning: Failed to cache podcast image: {e}")
        
        # Get existing GUIDs to avoid duplicates
        with conn.cursor() as cur:
            cur.execute("SELECT guid FROM feed_episodes WHERE series_id = %s", [feed_uuid])
            existing_guids = {row[0] for row in cur.fetchall()}
        
        # Add new episodes
        new_count = 0
        for ep_info in episodes:
            if ep_info.guid in existing_guids:
                continue
            
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute("""
                    INSERT INTO feed_episodes (
                        series_id, guid, title, description, audio_url, 
                        image_url, duration_seconds, pub_date
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING *
                """, [
                    feed['id'],
                    ep_info.guid,
                    ep_info.title,
                    ep_info.description,
                    ep_info.audio_url,
                    ep_info.image_url,
                    ep_info.duration_seconds,
                    ep_info.pub_date,
                ])
                feed_episode = cur.fetchone()
            new_count += 1
            
            # Cache episode image if available
            if ep_info.image_url:
                try:
                    cached_path = cache_episode_image(str(feed['id']), str(feed_episode['id']), ep_info.image_url)
                    with conn.cursor() as cur:
                        cur.execute("UPDATE feed_episodes SET image_cached_path = %s WHERE id = %s", 
                                  [cached_path, feed_episode['id']])
                except MediaDownloadError as e:
                    print(f"Warning: Failed to cache episode image: {e}")
        
        conn.commit()
        
        return RedirectResponse(url=f"/feeds/{feed['id']}", status_code=303)
        
    except RSSFetchError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/feeds/{feed_id}/episodes", response_class=HTMLResponse)
def feed_episodes_partial(request: Request, feed_id: str, page: int = 1, conn: psycopg.Connection = Depends(get_conn)):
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
    
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            SELECT fe.*, 
                   COALESCE(json_agg(tj.*) FILTER (WHERE tj.id IS NOT NULL), '[]') as transcription_jobs
            FROM feed_episodes fe
            LEFT JOIN transcription_jobs tj ON tj.feed_episode_id = fe.id
            WHERE fe.series_id = %s
            GROUP BY fe.id
            ORDER BY fe.pub_date DESC NULLS LAST, fe.id DESC
            OFFSET %s LIMIT %s
        """, [feed_uuid, offset, per_page])
        episodes = cur.fetchall()
    
    # Get active pipelines for dropdown
    pipelines = list_active_pipelines(conn)
    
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
    conn: psycopg.Connection = Depends(get_conn),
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
    
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM feed_episodes WHERE id = %s", [episode_uuid])
        feed_episode = cur.fetchone()
    if feed_episode is None:
        raise HTTPException(status_code=404, detail="Episode not found")
    
    # Check if already has a pending or in_progress job
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            SELECT * FROM transcription_jobs 
            WHERE feed_episode_id = %s AND status IN ('pending', 'in_progress')
        """, [episode_uuid])
        existing_job = cur.fetchone()
    
    if existing_job:
        raise HTTPException(status_code=400, detail="Episode is already queued or being processed")
    
    # Get pipeline (default if not specified)
    if pipeline_id:
        try:
            pipeline_uuid = UUID(pipeline_id)
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute("SELECT * FROM pipelines WHERE id = %s", [pipeline_uuid])
                pipeline = cur.fetchone()
            if pipeline is None:
                raise HTTPException(status_code=404, detail="Pipeline not found")
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid pipeline ID format")
    else:
        pipeline = get_default_pipeline(conn)
    
    # Create transcription job
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            INSERT INTO transcription_jobs (feed_episode_id, pipeline_id, status, priority)
            VALUES (%s, %s, %s, %s)
            RETURNING *
        """, [feed_episode['id'], pipeline['id'], "pending", 1000])
        job = cur.fetchone()
    conn.commit()
    
    return RedirectResponse(url=f"/feeds/{feed_episode['series_id']}", status_code=303)


# ============================================================================
# Pipeline Routes
# ============================================================================

@app.get("/pipelines", response_class=HTMLResponse)
def list_pipelines(request: Request, conn: psycopg.Connection = Depends(get_conn)):
    """
    List all pipelines.
    
    Args:
        request: FastAPI request object.
        db: Database session.
        
    Returns:
        HTML template with pipelines list.
    """
    pipelines = list_active_pipelines(conn)
    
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
    conn: psycopg.Connection = Depends(get_conn),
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
        conn,
        name=name,
        whisper_model=whisper_model,
        diarization_model=diarization_model,
        embedding_model=embedding_model,
        speaker_similarity_threshold=speaker_threshold,
        consolidate_segments=consolidate_segments,
        description=description,
    )
    conn.commit()
    
    return RedirectResponse(url="/pipelines", status_code=303)


@app.get("/pipelines/{pipeline_id}", response_class=HTMLResponse)
def pipeline_detail(request: Request, pipeline_id: str, conn: psycopg.Connection = Depends(get_conn)):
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
    
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM pipelines WHERE id = %s", [pipeline_uuid])
        pipeline = cur.fetchone()
    if pipeline is None:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    
    # Get run count
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM pipeline_runs WHERE pipeline_id = %s", [pipeline_uuid])
        run_count = cur.fetchone()[0] or 0
    
    return templates.TemplateResponse(
        "pipeline_detail.html",
        {
            "request": request,
            "pipeline": pipeline,
            "run_count": run_count,
        }
    )


@app.get("/episodes/{episode_id}/runs", response_class=HTMLResponse)
def episode_runs(request: Request, episode_id: str, conn: psycopg.Connection = Depends(get_conn)):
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
    
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM episodes WHERE id = %s", [episode_uuid])
        episode = cur.fetchone()
    if episode is None:
        raise HTTPException(status_code=404, detail="Episode not found")
    
    # Get runs grouped by pipeline
    runs_by_pipeline = get_episode_runs(conn, episode_uuid)
    
    # Load pipeline details for each group
    pipelines = {}
    for pipeline_id in runs_by_pipeline.keys():
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM pipelines WHERE id = %s", [pipeline_id])
            pipelines[pipeline_id] = cur.fetchone()
    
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
def queue_page(request: Request, conn: psycopg.Connection = Depends(get_conn)):
    """
    Queue management page with job list.
    
    Args:
        request: FastAPI request object.
        conn: Database connection.
        
    Returns:
        HTML template with queue status.
    """
    # Get all jobs ordered by priority, then created_at
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            SELECT 
                tj.*,
                fe.title as feed_episode_title,
                s.title as series_title
            FROM transcription_jobs tj
            LEFT JOIN feed_episodes fe ON tj.feed_episode_id = fe.id
            LEFT JOIN series s ON fe.series_id = s.id
            ORDER BY tj.priority ASC, tj.created_at ASC
        """)
        jobs = cur.fetchall()
    
    # Calculate position for pending jobs
    pending_jobs = [j for j in jobs if j["status"] == "pending"]
    job_positions = {}
    for idx, job in enumerate(pending_jobs, 1):
        job_positions[job["id"]] = idx
    
    return templates.TemplateResponse(
        "queue.html",
        {
            "request": request,
            "jobs": jobs,
            "job_positions": job_positions,
        }
    )


@app.post("/queue/process", response_class=HTMLResponse)
def process_queue(request: Request, conn: psycopg.Connection = Depends(get_conn)):
    """
    Manually trigger processing of next pending job.
    
    Args:
        request: FastAPI request object.
        conn: Database connection.
        
    Returns:
        Redirect to queue page with status message.
        
    Raises:
        HTTPException: If processing fails or queue is empty.
    """
    try:
        job = process_next_job(conn)
        
        if job is None:
            return RedirectResponse(url="/queue?message=Queue+is+empty", status_code=303)
        
        return RedirectResponse(url="/queue?message=Job+started", status_code=303)
        
    except WorkerError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/queue/status", response_class=HTMLResponse)
def queue_status(request: Request, conn: psycopg.Connection = Depends(get_conn)):
    """
    HTMX partial for queue status updates.
    
    Args:
        request: FastAPI request object.
        conn: Database connection.
        
    Returns:
        HTML fragment with updated queue status.
    """
    # Get all jobs ordered by priority, then created_at
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            SELECT 
                tj.*,
                fe.title as feed_episode_title,
                s.title as series_title
            FROM transcription_jobs tj
            LEFT JOIN feed_episodes fe ON tj.feed_episode_id = fe.id
            LEFT JOIN series s ON fe.series_id = s.id
            ORDER BY tj.priority ASC, tj.created_at ASC
        """)
        jobs = cur.fetchall()
    
    # Calculate position for pending jobs
    pending_jobs = [j for j in jobs if j["status"] == "pending"]
    job_positions = {}
    for idx, job in enumerate(pending_jobs, 1):
        job_positions[job["id"]] = idx
    
    return templates.TemplateResponse(
        "queue_status.html",
        {
            "request": request,
            "jobs": jobs,
            "job_positions": job_positions,
        }
    )
