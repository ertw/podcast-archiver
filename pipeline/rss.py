# pipeline/rss.py
"""
RSS feed fetching and parsing utilities.
"""
import feedparser
from datetime import datetime
from typing import Optional
from dataclasses import dataclass
import time

from pipeline.exceptions import PipelineError


def _log(msg: str) -> None:
    """Print debug message with timestamp."""
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[RSS {timestamp}] {msg}")


class RSSFetchError(PipelineError):
    """Raised when RSS feed fetching fails."""
    pass


@dataclass
class RSSFeedInfo:
    """Parsed RSS feed metadata."""
    title: str
    description: str
    link: str
    author: str | None
    image_url: str | None
    language: str | None


@dataclass
class RSSEpisodeInfo:
    """Parsed RSS episode information."""
    guid: str
    title: str
    description: str | None
    audio_url: str
    image_url: str | None
    duration_seconds: int | None
    pub_date: datetime | None


def parse_duration(duration_str: str) -> int | None:
    """
    Parse duration string (HH:MM:SS or MM:SS) to seconds.
    
    Args:
        duration_str: Duration string from RSS feed.
        
    Returns:
        Duration in seconds, or None if parsing fails.
    """
    if not duration_str:
        return None
    
    try:
        parts = duration_str.strip().split(":")
        if len(parts) == 3:
            hours, minutes, seconds = map(int, parts)
            return hours * 3600 + minutes * 60 + seconds
        elif len(parts) == 2:
            minutes, seconds = map(int, parts)
            return minutes * 60 + seconds
        elif len(parts) == 1:
            return int(parts[0])
    except (ValueError, AttributeError):
        pass
    
    return None


def fetch_feed(rss_url: str) -> tuple[RSSFeedInfo, list[RSSEpisodeInfo]]:
    """
    Fetch and parse an RSS feed.
    
    Args:
        rss_url: URL of the RSS feed.
        
    Returns:
        Tuple of (feed_info, episodes).
        
    Raises:
        RSSFetchError: If fetching or parsing fails.
    """
    _log(f"Starting fetch: {rss_url}")
    start_time = time.time()
    
    try:
        _log("Downloading and parsing RSS XML...")
        parsed = feedparser.parse(rss_url)
        elapsed = time.time() - start_time
        _log(f"RSS downloaded and parsed in {elapsed:.2f}s")
    except Exception as e:
        raise RSSFetchError(f"Failed to fetch RSS feed: {e}", details=rss_url)
    
    if parsed.bozo:
        error_msg = parsed.bozo_exception if hasattr(parsed, 'bozo_exception') else "Unknown parse error"
        raise RSSFetchError(f"Failed to parse RSS feed: {error_msg}", details=rss_url)
    
    if not parsed.feed:
        raise RSSFetchError("RSS feed appears to be empty", details=rss_url)
    
    # Extract feed metadata
    feed_title = parsed.feed.get("title", "Unknown Podcast")
    feed_description = parsed.feed.get("description", "")
    feed_link = parsed.feed.get("link", "")
    feed_author = parsed.feed.get("author", None)
    feed_language = parsed.feed.get("language", None)
    
    # Extract feed image
    image_url = None
    if "image" in parsed.feed:
        image = parsed.feed.image
        if isinstance(image, dict):
            image_url = image.get("href") or image.get("url")
        elif isinstance(image, str):
            image_url = image
    
    # Try itunes:image as fallback
    if not image_url and "itunes_image" in parsed.feed:
        image_url = parsed.feed.itunes_image
    
    feed_info = RSSFeedInfo(
        title=feed_title,
        description=feed_description,
        link=feed_link,
        author=feed_author,
        image_url=image_url,
        language=feed_language,
    )
    
    # Parse episodes
    episodes = []
    for entry in parsed.entries:
        # Get GUID (required for deduplication)
        guid = entry.get("id") or entry.get("guid", "")
        if not guid:
            # Fallback to link if no GUID
            guid = entry.get("link", "")
        
        if not guid:
            continue  # Skip entries without identifier
        
        # Get title
        title = entry.get("title", "Untitled Episode")
        
        # Get description
        description = None
        if "summary" in entry:
            description = entry.summary
        elif "description" in entry:
            description = entry.description
        
        # Get audio URL from enclosure
        audio_url = None
        if "enclosures" in entry and entry.enclosures:
            for enc in entry.enclosures:
                enc_type = enc.get("type", "").lower()
                if "audio" in enc_type:
                    audio_url = enc.get("href") or enc.get("url")
                    break
        
        if not audio_url:
            continue  # Skip entries without audio
        
        # Get episode image
        episode_image_url = None
        if "image" in entry:
            episode_image_url = entry.image.get("href") if isinstance(entry.image, dict) else entry.image
        elif "itunes_image" in entry:
            episode_image_url = entry.itunes_image
        
        # Get duration
        duration_seconds = None
        if "itunes_duration" in entry:
            duration_seconds = parse_duration(entry.itunes_duration)
        elif "duration" in entry:
            duration_seconds = parse_duration(entry.duration)
        
        # Get publication date
        pub_date = None
        if "published_parsed" in entry and entry.published_parsed:
            try:
                pub_date = datetime(*entry.published_parsed[:6])
            except (ValueError, TypeError):
                pass
        
        episode_info = RSSEpisodeInfo(
            guid=guid,
            title=title,
            description=description,
            audio_url=audio_url,
            image_url=episode_image_url,
            duration_seconds=duration_seconds,
            pub_date=pub_date,
        )
        
        episodes.append(episode_info)
    
    total_elapsed = time.time() - start_time
    _log(f"Feed parsing complete: '{feed_info.title}' with {len(episodes)} episodes in {total_elapsed:.2f}s")
    
    return feed_info, episodes
