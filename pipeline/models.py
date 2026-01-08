# pipeline/models.py
"""
Data models for intermediate pipeline results.
These dataclasses facilitate data flow between pipeline stages.
"""
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class AudioMetadata:
    """Metadata extracted from audio file (ID3 tags or similar)."""
    
    title: str | None = None
    artist: str | None = None  # Often the podcast host/author
    album: str | None = None   # Often the series/show name
    date: datetime | None = None
    duration_seconds: float | None = None
    
    # Original file info
    original_path: Path | None = None
    original_format: str | None = None  # mp3, m4a, etc.
    
    def get_episode_title(self) -> str:
        """Get a title for the episode, with fallback to filename."""
        if self.title:
            return self.title
        if self.original_path:
            return self.original_path.stem
        return "Unknown Episode"
    
    def get_series_title(self) -> str:
        """Get series title from metadata, with fallback."""
        return self.album or self.artist or "Unknown Series"


@dataclass
class Word:
    """A single transcribed word with timing information."""
    
    text: str
    start: float  # Seconds from audio start
    end: float    # Seconds from audio start
    score: float = 1.0  # Confidence score (0-1)
    
    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class TranscriptSegment:
    """A segment of transcript (typically a sentence or phrase)."""
    
    text: str
    start: float
    end: float
    words: list[Word] = field(default_factory=list)
    
    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class TranscriptResult:
    """Complete transcription result from WhisperX."""
    
    segments: list[TranscriptSegment]
    language: str = "en"
    
    @property
    def full_text(self) -> str:
        """Get the complete transcript as a single string."""
        return " ".join(seg.text for seg in self.segments)
    
    @property
    def all_words(self) -> list[Word]:
        """Get all words across all segments."""
        words = []
        for seg in self.segments:
            words.extend(seg.words)
        return words
    
    @property
    def duration(self) -> float:
        """Total duration covered by the transcript."""
        if not self.segments:
            return 0.0
        return self.segments[-1].end - self.segments[0].start


@dataclass
class SpeakerTurn:
    """A speaker turn identified by diarization."""
    
    speaker_label: str  # e.g., "SPEAKER_00", "SPEAKER_01"
    start: float
    end: float
    
    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class SpeakerEmbedding:
    """Voice embedding for a speaker."""
    
    speaker_label: str
    embedding: list[float]  # 192-dim vector for PyAnnote
    
    @property
    def dimension(self) -> int:
        return len(self.embedding)


@dataclass
class DiarizationResult:
    """Complete diarization result from PyAnnote."""
    
    turns: list[SpeakerTurn]
    embeddings: dict[str, SpeakerEmbedding] = field(default_factory=dict)
    
    @property
    def speaker_labels(self) -> list[str]:
        """Get unique speaker labels in order of first appearance."""
        seen = set()
        labels = []
        for turn in self.turns:
            if turn.speaker_label not in seen:
                seen.add(turn.speaker_label)
                labels.append(turn.speaker_label)
        return labels
    
    @property
    def num_speakers(self) -> int:
        return len(self.speaker_labels)
    
    def get_speaker_at_time(self, time: float) -> str | None:
        """Find which speaker is talking at a given timestamp."""
        for turn in self.turns:
            if turn.start <= time <= turn.end:
                return turn.speaker_label
        return None


@dataclass
class MergedSegment:
    """
    A segment that combines transcript text with speaker information.
    This is the output of the merge step, ready for database insertion.
    """
    
    text: str
    start: float
    end: float
    speaker_label: str  # The diarization label, e.g., "SPEAKER_00"
    words: list[Word] = field(default_factory=list)
    
    @property
    def duration(self) -> float:
        return self.end - self.start
    
    @property
    def word_count(self) -> int:
        return len(self.text.split())


@dataclass
class ProcessingResult:
    """
    Complete result of processing an episode.
    Contains all data needed for database persistence.
    """
    
    # Audio info
    wav_path: Path
    metadata: AudioMetadata
    
    # Processing results
    transcript: TranscriptResult
    diarization: DiarizationResult
    merged_segments: list[MergedSegment]
    
    # Processing stats
    processing_time_seconds: float = 0.0
    
    @property
    def num_segments(self) -> int:
        return len(self.merged_segments)
    
    @property
    def num_speakers(self) -> int:
        return self.diarization.num_speakers
    
    @property
    def total_duration(self) -> float:
        return self.metadata.duration_seconds or self.transcript.duration
