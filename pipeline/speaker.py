"""
Speaker matching and management using pgvector.
Matches voice embeddings against known speakers using cosine similarity.
"""
from datetime import datetime
from uuid import UUID
from typing import TYPE_CHECKING

import psycopg

from config import get_config
from database.queries import execute_one, SPEAKERS
from pipeline.exceptions import SpeakerMatchingError
from pipeline.models import SpeakerEmbedding

if TYPE_CHECKING:
    # Type alias for speaker dicts returned from database queries
    from typing import Any
    Speaker = dict[str, Any]

# Expected embedding dimension (pyannote/embedding uses wespeaker which outputs 512-dim)
EMBEDDING_DIM = 512


def _validate_embedding(embedding: list[float]) -> None:
    """
    Validate embedding dimensions.
    
    Raises:
        SpeakerMatchingError: If embedding has wrong dimensions.
    """
    if len(embedding) != EMBEDDING_DIM:
        raise SpeakerMatchingError(
            f"Invalid embedding dimension: expected {EMBEDDING_DIM}, got {len(embedding)}. "
            f"Check that your pyannote embedding model matches EMBEDDING_DIM in speaker.py "
            f"and vector size in database schema",
            embedding_dim=len(embedding)
        )


def _row_to_speaker_dict(row: tuple) -> dict:
    """Convert a speaker query result row to a dict."""
    return {
        "id": row[0],
        "name": row[1],
        "embedding_v512": row[2],
        "embedding_model": row[3],
        "is_verified": row[4],
    }


def find_similar_speaker(
    conn: psycopg.Connection,
    embedding: list[float],
    embedding_model: str,
    threshold: float | None = None,
) -> tuple[dict | None, float]:
    """
    Find the most similar speaker in the database, scoped by embedding model.
    
    Uses pgvector's cosine distance operator (<=>).
    Cosine similarity = 1 - cosine distance.
    
    Args:
        conn: Database connection.
        embedding: 512-dimensional voice embedding.
        embedding_model: Model identifier that created this embedding (for compatibility).
        threshold: Minimum similarity threshold. Defaults to config.
        
    Returns:
        Tuple of (speaker_dict, similarity). speaker_dict is None if no match above threshold.
        
    Raises:
        SpeakerMatchingError: If query fails.
    """
    _validate_embedding(embedding)
    
    config = get_config()
    threshold = threshold if threshold is not None else config.speaker_similarity_threshold
    
    try:
        # Query using pgvector cosine distance
        # Cosine similarity = 1 - cosine_distance
        # Lower distance = more similar
        # We want similarity >= threshold, so distance <= (1 - threshold)
        max_distance = 1.0 - threshold
        
        # Embedding appears 3 times in query: SELECT similarity, WHERE distance check, ORDER BY
        result = execute_one(
            conn,
            SPEAKERS,
            "FindSimilarSpeaker",
            [embedding, embedding_model, embedding, max_distance, embedding],
        )
        
        if result is None:
            return None, 0.0
        
        speaker_dict = _row_to_speaker_dict(result)
        similarity = float(result[5])  # similarity is the 6th column
        
        return speaker_dict, similarity
        
    except Exception as e:
        raise SpeakerMatchingError(
            f"Speaker similarity query failed: {e}",
            embedding_dim=len(embedding)
        )


def match_or_create_speaker(
    conn: psycopg.Connection,
    embedding: list[float],
    embedding_model: str,
    threshold: float | None = None,
    label_hint: str | None = None,
) -> tuple[dict, bool]:
    """
    Match embedding to existing speaker or create a new one.
    
    Args:
        conn: Database connection.
        embedding: 512-dimensional voice embedding.
        embedding_model: Model identifier that created this embedding.
        threshold: Similarity threshold. Defaults to config (0.85).
        label_hint: Optional hint for naming new speakers (e.g., "SPEAKER_00").
        
    Returns:
        Tuple of (speaker_dict, is_new). is_new is True if speaker was created.
        
    Raises:
        SpeakerMatchingError: If operation fails.
    """
    _validate_embedding(embedding)
    
    # Try to find existing match
    existing_speaker, similarity = find_similar_speaker(
        conn,
        embedding,
        embedding_model=embedding_model,
        threshold=threshold,
    )
    
    if existing_speaker is not None:
        return existing_speaker, False
    
    # No match - create new speaker
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if label_hint:
        # Use the diarization label as part of the name
        name = f"Unknown Speaker ({label_hint}) - {timestamp}"
    else:
        name = f"Unknown Speaker - {timestamp}"
    
    result = execute_one(
        conn,
        SPEAKERS,
        "CreateSpeaker",
        [name, embedding_model, embedding, False],
    )
    
    new_speaker = _row_to_speaker_dict(result)
    return new_speaker, True


def get_speaker_mapping(
    conn: psycopg.Connection,
    speaker_embeddings: dict[str, SpeakerEmbedding],
    embedding_model: str,
    threshold: float | None = None,
) -> dict[str, dict]:
    """
    Map diarization speaker labels to database Speaker records.
    
    For each speaker detected in diarization, either matches to an
    existing speaker or creates a new one.
    
    Args:
        conn: Database connection.
        speaker_embeddings: Dict mapping speaker labels to embeddings.
        embedding_model: Model identifier for speaker embeddings.
        threshold: Similarity threshold.
        
    Returns:
        Dict mapping speaker labels (e.g., "SPEAKER_00") to speaker dicts.
    """
    mapping: dict[str, dict] = {}
    
    for label, speaker_emb in speaker_embeddings.items():
        try:
            print(f"      Processing speaker {label} (embedding dim: {len(speaker_emb.embedding)})")
            speaker, is_new = match_or_create_speaker(
                conn,
                speaker_emb.embedding,
                embedding_model=embedding_model,
                threshold=threshold,
                label_hint=label,
            )
            mapping[label] = speaker
            
            if is_new:
                print(f"      → Created new speaker: {speaker['name']}")
            else:
                print(f"      → Matched {label} to existing speaker: {speaker['name']}")
                
        except SpeakerMatchingError as e:
            # If matching fails for one speaker, use a fallback
            print(f"      ⚠️  Speaker matching failed for {label}: {e}")
            print(f"         Falling back to Unknown Speaker")
            # Try to find or create "Unknown Speaker" as fallback
            fallback = get_or_create_unknown_speaker(conn, embedding_model)
            mapping[label] = fallback
    
    if not speaker_embeddings:
        print(f"      ⚠️  No speaker embeddings available - speaker separation may fail")
    
    return mapping


def get_or_create_unknown_speaker(conn: psycopg.Connection, embedding_model: str | None = None) -> dict:
    """
    Get the default "Unknown Speaker" placeholder.
    
    This is used when speaker matching fails or when no embedding
    is available for a detected speaker.
    
    Args:
        conn: Database connection.
        embedding_model: Optional embedding model identifier. If None, uses config default.
        
    Returns:
        The Unknown Speaker record as a dict.
    """
    if embedding_model is None:
        from config import get_config
        embedding_model = get_config().embedding_model
    
    # Try to find existing Unknown Speaker with matching embedding_model
    result = execute_one(
        conn,
        SPEAKERS,
        "GetUnknownSpeaker",
        [embedding_model],
    )
    
    if result is not None:
        return _row_to_speaker_dict(result)
    
    # Create if doesn't exist
    result = execute_one(
        conn,
        SPEAKERS,
        "CreateSpeakerWithoutEmbedding",
        ["Unknown Speaker", embedding_model, True],
    )
    
    return _row_to_speaker_dict(result)


def update_speaker_embedding(
    conn: psycopg.Connection,
    speaker_id: UUID,
    new_embedding: list[float],
    replace: bool = False,
) -> dict:
    """
    Update a speaker's voice embedding.
    
    Useful for improving speaker recognition over time.
    
    Args:
        conn: Database connection.
        speaker_id: Speaker UUID.
        new_embedding: New 512-dim embedding.
        replace: If True, replace embedding. If False, average with existing.
        
    Returns:
        Updated speaker dict.
        
    Raises:
        ValueError: If speaker not found.
    """
    _validate_embedding(new_embedding)
    
    # Get existing speaker embedding
    result = execute_one(
        conn,
        SPEAKERS,
        "GetSpeakerEmbedding",
        [speaker_id],
    )
    
    if result is None:
        raise ValueError(f"Speaker not found: {speaker_id}")
    
    old_embedding = result[0]
    
    if replace or old_embedding is None:
        final_embedding = new_embedding
    else:
        # Average the embeddings (simple approach)
        # A more sophisticated approach would use weighted averaging
        averaged = [(o + n) / 2 for o, n in zip(old_embedding, new_embedding)]
        final_embedding = averaged
    
    # Update - parameter order: embedding, speaker_id
    result = execute_one(
        conn,
        SPEAKERS,
        "UpdateSpeakerEmbedding",
        [final_embedding, speaker_id],
    )
    
    return _row_to_speaker_dict(result)


def rename_speaker(
    conn: psycopg.Connection,
    speaker_id: UUID,
    new_name: str,
    verify: bool = True,
) -> dict:
    """
    Rename a speaker (e.g., after human verification).
    
    Args:
        conn: Database connection.
        speaker_id: Speaker UUID.
        new_name: New display name.
        verify: Whether to mark as verified.
        
    Returns:
        Updated speaker dict.
        
    Raises:
        ValueError: If speaker not found.
    """
    # Parameter order: name, is_verified, speaker_id
    result = execute_one(
        conn,
        SPEAKERS,
        "UpdateSpeakerName",
        [new_name, verify, speaker_id],
    )
    
    if result is None:
        raise ValueError(f"Speaker not found: {speaker_id}")
    
    return _row_to_speaker_dict(result)
