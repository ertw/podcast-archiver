"""
Pipeline CRUD operations.
Manages named pipeline configurations with idempotent creation.
"""
import psycopg
from typing import TYPE_CHECKING

from config import compute_pipeline_hash, get_config

if TYPE_CHECKING:
    from typing import Any
    Pipeline = Any


def create_or_get_pipeline(
    conn: psycopg.Connection,
    name: str,
    whisper_model: str,
    diarization_model: str,
    embedding_model: str,
    speaker_similarity_threshold: float = 0.85,
    consolidate_segments: bool = True,
    description: str | None = None,
) -> tuple[dict, bool]:
    """
    Create pipeline or return existing one with matching config hash.
    
    Args:
        conn: Database connection.
        name: Human-readable pipeline name.
        whisper_model: Whisper model identifier.
        diarization_model: Diarization model identifier.
        embedding_model: Embedding model identifier.
        speaker_similarity_threshold: Similarity threshold (0.0-1.0).
        consolidate_segments: Whether to consolidate consecutive segments.
        description: Optional description of the pipeline.
        
    Returns:
        Tuple of (pipeline_dict, created: bool). created is True if pipeline was created.
    """
    config_hash = compute_pipeline_hash(
        whisper_model,
        diarization_model,
        embedding_model,
        speaker_similarity_threshold,
        consolidate_segments,
    )
    
    # Check for existing pipeline with same config
    with conn.cursor() as cur:
        cur.execute("SELECT * FROM pipelines WHERE config_hash = %s", [config_hash])
        existing = cur.fetchone()
        
        if existing:
            return {
                "id": existing[0],
                "name": existing[1],
                "description": existing[2],
                "whisper_model": existing[3],
                "diarization_model": existing[4],
                "embedding_model": existing[5],
                "speaker_similarity_threshold": existing[6],
                "consolidate_segments": existing[7],
                "config_hash": existing[8],
                "created_at": existing[9],
                "is_active": existing[10],
            }, False
        
        # Create new pipeline
        cur.execute("""
            INSERT INTO pipelines (
                name, description, whisper_model, diarization_model, embedding_model,
                speaker_similarity_threshold, consolidate_segments, config_hash, is_active
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING *
        """, [
            name, description, whisper_model, diarization_model, embedding_model,
            speaker_similarity_threshold, consolidate_segments, config_hash, True
        ])
        
        result = cur.fetchone()
        return {
            "id": result[0],
            "name": result[1],
            "description": result[2],
            "whisper_model": result[3],
            "diarization_model": result[4],
            "embedding_model": result[5],
            "speaker_similarity_threshold": result[6],
            "consolidate_segments": result[7],
            "config_hash": result[8],
            "created_at": result[9],
            "is_active": result[10],
        }, True


def get_default_pipeline(conn: psycopg.Connection) -> dict:
    """
    Get or create the default pipeline from environment configuration.
    
    Args:
        conn: Database connection.
        
    Returns:
        Pipeline dict (created if it doesn't exist).
    """
    config = get_config()
    pipeline, _ = create_or_get_pipeline(
        conn,
        name="Default",
        whisper_model=config.whisper_model,
        diarization_model=config.diarization_model,
        embedding_model=config.embedding_model,
        speaker_similarity_threshold=config.speaker_similarity_threshold,
        consolidate_segments=True,
        description="Default pipeline from environment configuration",
    )
    return pipeline


def list_active_pipelines(conn: psycopg.Connection) -> list[dict]:
    """
    List all active pipelines.
    
    Args:
        conn: Database connection.
        
    Returns:
        List of active pipeline dicts, ordered by name.
    """
    with conn.cursor() as cur:
        cur.execute("""
            SELECT * FROM pipelines 
            WHERE is_active = true 
            ORDER BY name
        """)
        rows = cur.fetchall()
        
        return [{
            "id": row[0],
            "name": row[1],
            "description": row[2],
            "whisper_model": row[3],
            "diarization_model": row[4],
            "embedding_model": row[5],
            "speaker_similarity_threshold": row[6],
            "consolidate_segments": row[7],
            "config_hash": row[8],
            "created_at": row[9],
            "is_active": row[10],
        } for row in rows]
