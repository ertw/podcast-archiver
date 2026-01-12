# database.py
import os
from datetime import datetime
from typing import List, Optional

from sqlalchemy import String, Float, ForeignKey, create_engine, Text, Boolean, Integer, Index
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, Session
from sqlalchemy.dialects.postgresql import UUID
from pgvector.sqlalchemy import Vector
import uuid

# Database URL - can be overridden via environment variable
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://admin:password@localhost:5433/podcasts"
)

# Global engine instance
engine = create_engine(DATABASE_URL)

# 1. Setup the Base
class Base(DeclarativeBase):
    pass

# 2. Define the Models

class Pipeline(Base):
    """
    Named pipeline configuration.
    Stores model choices and parameters for reproducible processing.
    """
    __tablename__ = "pipelines"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    
    # Model configuration
    whisper_model: Mapped[str] = mapped_column(Text, nullable=False)
    diarization_model: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_model: Mapped[str] = mapped_column(Text, nullable=False)
    
    # Parameters
    speaker_similarity_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.85)
    consolidate_segments: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    
    # Deterministic hash of config for idempotent creation
    config_hash: Mapped[str] = mapped_column(Text, unique=True, nullable=False, index=True)
    
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    
    # Relationships
    runs: Mapped[List["PipelineRun"]] = relationship(back_populates="pipeline")
    transcription_jobs: Mapped[List["TranscriptionJob"]] = relationship(back_populates="pipeline")


class PipelineRun(Base):
    """
    Single execution of a pipeline on an episode.
    Tracks status, metrics, and timing for each run.
    """
    __tablename__ = "pipeline_runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    episode_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("episodes.id", ondelete="CASCADE"))
    pipeline_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("pipelines.id", ondelete="RESTRICT"))
    
    status: Mapped[str] = mapped_column(Text, nullable=False, default="pending")
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    
    started_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)
    completed_at: Mapped[Optional[datetime]] = mapped_column()
    processing_time_seconds: Mapped[Optional[float]] = mapped_column(Float)
    
    # Denormalized metrics
    num_segments: Mapped[Optional[int]] = mapped_column(Integer)
    num_speakers: Mapped[Optional[int]] = mapped_column(Integer)
    
    # Relationships
    episode: Mapped["Episode"] = relationship(back_populates="pipeline_runs")
    pipeline: Mapped["Pipeline"] = relationship(back_populates="runs")
    segments: Mapped[List["Segment"]] = relationship(
        back_populates="pipeline_run",
        cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index('ix_pipeline_runs_episode_id', 'episode_id'),
        Index('ix_pipeline_runs_pipeline_id', 'pipeline_id'),
        Index('ix_pipeline_runs_status', 'status'),
        Index('ix_pipeline_runs_episode_pipeline', 'episode_id', 'pipeline_id'),
    )


class Series(Base):
    """
    Represents a Podcast Series (e.g., 'The Daily', 'Hardcore History')
    """
    __tablename__ = "series"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title: Mapped[str] = mapped_column(String, index=True)
    author: Mapped[Optional[str]] = mapped_column(String)
    rss_url: Mapped[Optional[str]] = mapped_column(String, unique=True)
    
    # RSS metadata fields
    image_url: Mapped[Optional[str]] = mapped_column(String)
    image_cached_path: Mapped[Optional[str]] = mapped_column(String)
    last_fetched: Mapped[Optional[datetime]] = mapped_column()
    
    # Relationships
    episodes: Mapped[List["Episode"]] = relationship(back_populates="series", cascade="all, delete-orphan")
    feed_episodes: Mapped[List["FeedEpisode"]] = relationship(back_populates="series", cascade="all, delete-orphan")

class Episode(Base):
    """
    Represents a single audio file/release.
    """
    __tablename__ = "episodes"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    series_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("series.id"))
    
    title: Mapped[str] = mapped_column(String)
    publish_date: Mapped[Optional[datetime]] = mapped_column()
    file_path: Mapped[str] = mapped_column(String) # Local path to the .wav file
    duration_seconds: Mapped[Optional[float]] = mapped_column(Float)
    
    # Content hash for deduplication (SHA-256 of source file, first 16 chars)
    source_hash: Mapped[Optional[str]] = mapped_column(String(64), unique=True, index=True)
    
    # Relationships
    series: Mapped["Series"] = relationship(back_populates="episodes")
    segments: Mapped[List["Segment"]] = relationship(back_populates="episode", cascade="all, delete-orphan")
    pipeline_runs: Mapped[List["PipelineRun"]] = relationship(
        back_populates="episode",
        cascade="all, delete-orphan"
    )

class Speaker(Base):
    """
    Global registry of known voices.
    """
    __tablename__ = "speakers"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String, default="Unknown Speaker")
    
    # The 'Voice Fingerprint'. PyAnnote's pyannote/embedding uses wespeaker (512-dim).
    embedding: Mapped[Optional[List[float]]] = mapped_column(Vector(512))
    
    # Track which model created this embedding (for compatibility scoping)
    # Default to pyannote/embedding for backward compatibility
    embedding_model: Mapped[str] = mapped_column(
        Text, 
        nullable=False, 
        index=True,
        default="pyannote/embedding"
    )
    
    # Verification flag: "True" means a human confirmed this identity.
    # "False" means the AI guessed it or created a placeholder.
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False)

    # Relationships
    segments: Mapped[List["Segment"]] = relationship(back_populates="speaker")

    # Index for fast vector similarity search (IVFFlat or HNSW)
    __table_args__ = (
        Index(
            'speaker_embedding_idx', 
            'embedding', 
            postgresql_using='hnsw', 
            postgresql_with={'m': 16, 'ef_construction': 64},
            postgresql_ops={'embedding': 'vector_cosine_ops'}
        ),
    )

class Segment(Base):
    """
    The atomic unit of content: "What was said, when, and by whom."
    """
    __tablename__ = "segments"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    
    # Segment belongs to a pipeline run
    pipeline_run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("pipeline_runs.id", ondelete="CASCADE"),
        nullable=False
    )
    
    # Keep episode_id denormalized for convenience queries
    episode_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("episodes.id", ondelete="CASCADE"))
    
    speaker_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        ForeignKey("speakers.id", ondelete="SET NULL")
    )
    
    start_time: Mapped[float] = mapped_column(Float) # In seconds
    end_time: Mapped[float] = mapped_column(Float)   # In seconds
    text: Mapped[str] = mapped_column(Text)          # The actual transcript
    
    # Optional: Semantic embedding for text search (e.g. from OpenAI text-embedding-3-small)
    # This is different from the Speaker embedding! This is for "What are they talking about?"
    text_embedding: Mapped[Optional[List[float]]] = mapped_column(Vector(1536)) 

    # Relationships
    pipeline_run: Mapped["PipelineRun"] = relationship(back_populates="segments")
    episode: Mapped["Episode"] = relationship(back_populates="segments")
    speaker: Mapped["Speaker"] = relationship(back_populates="segments")

    __table_args__ = (
        Index('ix_segments_pipeline_run_id', 'pipeline_run_id'),
        Index('ix_segments_episode_id', 'episode_id'),
        Index('ix_segments_speaker_id', 'speaker_id'),
    )


class FeedEpisode(Base):
    """
    Episodes discovered from RSS feeds (may not be transcribed yet).
    """
    __tablename__ = "feed_episodes"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    series_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("series.id"))
    
    guid: Mapped[str] = mapped_column(String, index=True)  # Unique episode identifier from RSS
    title: Mapped[str] = mapped_column(String)
    description: Mapped[Optional[str]] = mapped_column(Text)
    audio_url: Mapped[str] = mapped_column(String)  # Enclosure URL
    image_url: Mapped[Optional[str]] = mapped_column(String)
    image_cached_path: Mapped[Optional[str]] = mapped_column(String)
    duration_seconds: Mapped[Optional[int]] = mapped_column(Integer)
    pub_date: Mapped[Optional[datetime]] = mapped_column()
    
    # Link to Episode after transcription
    episode_id: Mapped[Optional[uuid.UUID]] = mapped_column(ForeignKey("episodes.id"))
    
    # Relationships
    series: Mapped["Series"] = relationship(back_populates="feed_episodes")
    episode: Mapped[Optional["Episode"]] = relationship("Episode")
    transcription_jobs: Mapped[List["TranscriptionJob"]] = relationship(back_populates="feed_episode", cascade="all, delete-orphan")


class TranscriptionJob(Base):
    """
    Queue for transcription jobs with priority ordering.
    """
    __tablename__ = "transcription_jobs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    feed_episode_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("feed_episodes.id"))
    
    # Which pipeline to use for this job
    pipeline_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("pipelines.id", ondelete="RESTRICT"),
        nullable=False
    )
    
    status: Mapped[str] = mapped_column(String, index=True)  # pending, in_progress, completed, failed
    priority: Mapped[int] = mapped_column(Integer, default=1000, index=True)  # Lower = higher priority
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)
    started_at: Mapped[Optional[datetime]] = mapped_column()
    completed_at: Mapped[Optional[datetime]] = mapped_column()
    
    # Relationships
    feed_episode: Mapped["FeedEpisode"] = relationship(back_populates="transcription_jobs")
    pipeline: Mapped["Pipeline"] = relationship(back_populates="transcription_jobs")

    __table_args__ = (
        Index('ix_transcription_jobs_pipeline_id', 'pipeline_id'),
        Index('ix_transcription_jobs_queue', 'status', 'priority', 'created_at'),
    )
