# pipeline/definitions.py
"""
Pipeline CRUD operations.
Manages named pipeline configurations with idempotent creation.
"""
from sqlalchemy import select
from sqlalchemy.orm import Session

from config import compute_pipeline_hash, get_config
from database import Pipeline


def create_or_get_pipeline(
    session: Session,
    name: str,
    whisper_model: str,
    diarization_model: str,
    embedding_model: str,
    speaker_similarity_threshold: float = 0.85,
    consolidate_segments: bool = True,
    description: str | None = None,
) -> tuple[Pipeline, bool]:
    """
    Create pipeline or return existing one with matching config hash.
    
    Args:
        session: SQLAlchemy session.
        name: Human-readable pipeline name.
        whisper_model: Whisper model identifier.
        diarization_model: Diarization model identifier.
        embedding_model: Embedding model identifier.
        speaker_similarity_threshold: Similarity threshold (0.0-1.0).
        consolidate_segments: Whether to consolidate consecutive segments.
        description: Optional description of the pipeline.
        
    Returns:
        Tuple of (Pipeline, created: bool). created is True if pipeline was created.
    """
    config_hash = compute_pipeline_hash(
        whisper_model,
        diarization_model,
        embedding_model,
        speaker_similarity_threshold,
        consolidate_segments,
    )
    
    # Check for existing pipeline with same config
    existing = session.scalar(
        select(Pipeline).where(Pipeline.config_hash == config_hash)
    )
    if existing:
        return existing, False
    
    # Create new pipeline
    pipeline = Pipeline(
        name=name,
        description=description,
        whisper_model=whisper_model,
        diarization_model=diarization_model,
        embedding_model=embedding_model,
        speaker_similarity_threshold=speaker_similarity_threshold,
        consolidate_segments=consolidate_segments,
        config_hash=config_hash,
    )
    session.add(pipeline)
    session.flush()
    return pipeline, True


def get_default_pipeline(session: Session) -> Pipeline:
    """
    Get or create the default pipeline from environment configuration.
    
    Args:
        session: SQLAlchemy session.
        
    Returns:
        Pipeline object (created if it doesn't exist).
    """
    config = get_config()
    pipeline, _ = create_or_get_pipeline(
        session,
        name="Default",
        whisper_model=config.whisper_model,
        diarization_model=config.diarization_model,
        embedding_model=config.embedding_model,
        speaker_similarity_threshold=config.speaker_similarity_threshold,
        consolidate_segments=True,
        description="Default pipeline from environment configuration",
    )
    return pipeline


def list_active_pipelines(session: Session) -> list[Pipeline]:
    """
    List all active pipelines.
    
    Args:
        session: SQLAlchemy session.
        
    Returns:
        List of active Pipeline objects, ordered by name.
    """
    return list(session.scalars(
        select(Pipeline)
        .where(Pipeline.is_active == True)
        .order_by(Pipeline.name)
    ).all())
