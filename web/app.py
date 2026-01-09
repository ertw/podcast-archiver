# web/app.py
"""
FastAPI web application for reviewing and naming speakers.
"""
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, Request, Form, Depends, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.templating import Jinja2Templates
from sqlalchemy import select, func
from sqlalchemy.orm import Session

from config import get_config
from database import engine, Speaker, Segment, Episode
from pipeline.speaker import rename_speaker

# Initialize FastAPI app
app = FastAPI(title="Podcast Archiver - Speaker Review")

# Setup templates
templates = Jinja2Templates(directory="web/templates")

# Add custom Jinja2 filter for extracting filename from path
def basename_filter(path: str) -> str:
    """Extract filename from a path string."""
    return Path(path).name

templates.env.filters["basename"] = basename_filter

# Mount static files
app.mount("/static", StaticFiles(directory="web/static"), name="static")

# Mount audio files
config = get_config()
audio_dir = config.output_wav_dir.resolve()
app.mount("/audio", StaticFiles(directory=str(audio_dir)), name="audio")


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
