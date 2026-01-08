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

class Series(Base):
    """
    Represents a Podcast Series (e.g., 'The Daily', 'Hardcore History')
    """
    __tablename__ = "series"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title: Mapped[str] = mapped_column(String, index=True)
    author: Mapped[Optional[str]] = mapped_column(String)
    rss_url: Mapped[Optional[str]] = mapped_column(String, unique=True)
    
    # Relationships
    episodes: Mapped[List["Episode"]] = relationship(back_populates="series", cascade="all, delete-orphan")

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
    
    # Processing Status (Useful for pipeline management)
    is_processed: Mapped[bool] = mapped_column(Boolean, default=False)
    
    # Content hash for deduplication (SHA-256 of source file, first 16 chars)
    source_hash: Mapped[Optional[str]] = mapped_column(String(64), unique=True, index=True)
    
    # Relationships
    series: Mapped["Series"] = relationship(back_populates="episodes")
    segments: Mapped[List["Segment"]] = relationship(back_populates="episode", cascade="all, delete-orphan")

class Speaker(Base):
    """
    Global registry of known voices.
    """
    __tablename__ = "speakers"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String, default="Unknown Speaker")
    
    # The 'Voice Fingerprint'. PyAnnote default embeddings are usually size 192 or 512.
    # We use 192 here as a placeholder for standard PyAnnote embeddings.
    embedding: Mapped[Optional[List[float]]] = mapped_column(Vector(192))
    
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
    episode_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("episodes.id"))
    speaker_id: Mapped[Optional[uuid.UUID]] = mapped_column(ForeignKey("speakers.id"))
    
    start_time: Mapped[float] = mapped_column(Float) # In seconds
    end_time: Mapped[float] = mapped_column(Float)   # In seconds
    text: Mapped[str] = mapped_column(Text)          # The actual transcript
    
    # Optional: Semantic embedding for text search (e.g. from OpenAI text-embedding-3-small)
    # This is different from the Speaker embedding! This is for "What are they talking about?"
    text_embedding: Mapped[Optional[List[float]]] = mapped_column(Vector(1536)) 

    # Relationships
    episode: Mapped["Episode"] = relationship(back_populates="segments")
    speaker: Mapped["Speaker"] = relationship(back_populates="segments")
