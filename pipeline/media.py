# pipeline/media.py
"""
Media download and caching utilities for images.
"""
import httpx
from pathlib import Path
from typing import Optional
from datetime import datetime
import time

from config import get_config
from pipeline.exceptions import PipelineError


# Track download statistics
_download_stats = {"count": 0, "total_time": 0.0, "total_bytes": 0}


def _log(msg: str) -> None:
    """Print debug message with timestamp."""
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[MEDIA {timestamp}] {msg}")


class MediaDownloadError(PipelineError):
    """Raised when media download fails."""
    pass


def get_media_dir() -> Path:
    """
    Get the base media directory for cached images.
    
    Returns:
        Path to media directory.
    """
    config = get_config()
    media_dir = Path("./media")
    media_dir.mkdir(parents=True, exist_ok=True)
    return media_dir


def download_image(image_url: str, save_path: Path) -> Path:
    """
    Download an image from a URL and save it locally.
    
    Args:
        image_url: URL of the image to download.
        save_path: Local path where image should be saved.
        
    Returns:
        Path to the saved image file.
        
    Raises:
        MediaDownloadError: If download fails.
    """
    global _download_stats
    start_time = time.time()
    
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.get(image_url, follow_redirects=True)
            response.raise_for_status()
            
            # Ensure parent directory exists
            save_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Write image data
            content = response.content
            save_path.write_bytes(content)
            
            # Track stats
            elapsed = time.time() - start_time
            _download_stats["count"] += 1
            _download_stats["total_time"] += elapsed
            _download_stats["total_bytes"] += len(content)
            
            # Log every 10th download or if it's slow
            if _download_stats["count"] % 10 == 0 or elapsed > 2.0:
                avg_time = _download_stats["total_time"] / _download_stats["count"]
                total_mb = _download_stats["total_bytes"] / (1024 * 1024)
                _log(f"Downloaded {_download_stats['count']} images ({total_mb:.1f}MB total, avg {avg_time:.2f}s/img)")
            
            return save_path
    except httpx.HTTPError as e:
        raise MediaDownloadError(f"Failed to download image: {e}", details=image_url)
    except Exception as e:
        raise MediaDownloadError(f"Unexpected error downloading image: {e}", details=image_url)


def cache_podcast_image(series_id: str, image_url: str) -> str:
    """
    Download and cache a podcast series cover image.
    
    Args:
        series_id: UUID string of the series.
        image_url: URL of the cover image.
        
    Returns:
        Relative path to cached image (e.g., "podcasts/{series_id}/cover.jpg").
        
    Raises:
        MediaDownloadError: If download fails.
    """
    _log(f"Downloading podcast cover: {image_url[:80]}...")
    media_dir = get_media_dir()
    podcast_dir = media_dir / "podcasts" / series_id
    save_path = podcast_dir / "cover.jpg"
    
    download_image(image_url, save_path)
    _log(f"Podcast cover saved to: {save_path}")
    
    # Return relative path from media directory
    return f"podcasts/{series_id}/cover.jpg"


def cache_episode_image(series_id: str, episode_id: str, image_url: str) -> str:
    """
    Download and cache an episode-specific image.
    
    Args:
        series_id: UUID string of the series.
        episode_id: UUID string of the episode.
        image_url: URL of the episode image.
        
    Returns:
        Relative path to cached image (e.g., "podcasts/{series_id}/episodes/{episode_id}.jpg").
        
    Raises:
        MediaDownloadError: If download fails.
    """
    media_dir = get_media_dir()
    episode_dir = media_dir / "podcasts" / series_id / "episodes"
    
    # Determine file extension from URL or default to jpg
    ext = Path(image_url).suffix.lower()
    if not ext or ext not in [".jpg", ".jpeg", ".png", ".gif", ".webp"]:
        ext = ".jpg"
    
    save_path = episode_dir / f"{episode_id}{ext}"
    
    download_image(image_url, save_path)
    
    # Return relative path from media directory
    return f"podcasts/{series_id}/episodes/{episode_id}{ext}"


def get_cached_image_path(relative_path: str) -> Path:
    """
    Get the full path to a cached image.
    
    Args:
        relative_path: Relative path from media directory (e.g., "podcasts/{series_id}/cover.jpg").
        
    Returns:
        Full Path to the cached image.
    """
    media_dir = get_media_dir()
    return media_dir / relative_path
