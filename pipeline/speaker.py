# pipeline/speaker.py
"""
Speaker matching and management using pgvector.
Matches voice embeddings against known speakers using cosine similarity.
"""
from datetime import datetime
from uuid import UUID

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from config import get_config
from database import Speaker
from pipeline.exceptions import SpeakerMatchingError
from pipeline.models import SpeakerEmbedding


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
            f"and Vector() size in database.py",
            embedding_dim=len(embedding)
        )


def find_similar_speaker(
    session: Session,
    embedding: list[float],
    embedding_model: str,
    threshold: float | None = None,
) -> tuple[Speaker | None, float]:
    """
    Find the most similar speaker in the database, scoped by embedding model.
    
    Uses pgvector's cosine distance operator (<=>).
    Cosine similarity = 1 - cosine distance.
    
    Args:
        session: SQLAlchemy session.
        embedding: 512-dimensional voice embedding.
        embedding_model: Model identifier that created this embedding (for compatibility).
        threshold: Minimum similarity threshold. Defaults to config.
        
    Returns:
        Tuple of (speaker, similarity). Speaker is None if no match above threshold.
        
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
        
        # Raw SQL for the vector query (SQLAlchemy ORM integration with pgvector)
        # Filter by embedding_model to ensure compatibility
        query = text("""
            SELECT 
                id,
                name,
                embedding,
                is_verified,
                1 - (embedding <=> :query_embedding) AS similarity
            FROM speakers
            WHERE embedding IS NOT NULL
              AND embedding_model = :embedding_model
              AND (embedding <=> :query_embedding) <= :max_distance
            ORDER BY embedding <=> :query_embedding
            LIMIT 1
        """)
        
        result = session.execute(
            query,
            {
                "query_embedding": str(embedding),
                "embedding_model": embedding_model,
                "max_distance": max_distance,
            }
        ).fetchone()
        
        if result is None:
            return None, 0.0
        
        # Fetch the full Speaker object
        speaker = session.get(Speaker, result.id)
        similarity = float(result.similarity)
        
        return speaker, similarity
        
    except Exception as e:
        raise SpeakerMatchingError(
            f"Speaker similarity query failed: {e}",
            embedding_dim=len(embedding)
        )


def match_or_create_speaker(
    session: Session,
    embedding: list[float],
    embedding_model: str,
    threshold: float | None = None,
    label_hint: str | None = None,
) -> tuple[Speaker, bool]:
    """
    Match embedding to existing speaker or create a new one.
    
    Args:
        session: SQLAlchemy session.
        embedding: 512-dimensional voice embedding.
        embedding_model: Model identifier that created this embedding.
        threshold: Similarity threshold. Defaults to config (0.85).
        label_hint: Optional hint for naming new speakers (e.g., "SPEAKER_00").
        
    Returns:
        Tuple of (Speaker, is_new). is_new is True if speaker was created.
        
    Raises:
        SpeakerMatchingError: If operation fails.
    """
    _validate_embedding(embedding)
    
    # Try to find existing match
    existing_speaker, similarity = find_similar_speaker(
        session,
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
    
    new_speaker = Speaker(
        name=name,
        embedding=embedding,
        embedding_model=embedding_model,
        is_verified=False,
    )
    
    session.add(new_speaker)
    session.flush()  # Get the ID without committing
    
    return new_speaker, True


def get_speaker_mapping(
    session: Session,
    speaker_embeddings: dict[str, SpeakerEmbedding],
    embedding_model: str,
    threshold: float | None = None,
) -> dict[str, Speaker]:
    """
    Map diarization speaker labels to database Speaker records.
    
    For each speaker detected in diarization, either matches to an
    existing speaker or creates a new one.
    
    Args:
        session: SQLAlchemy session.
        speaker_embeddings: Dict mapping speaker labels to embeddings.
        embedding_model: Model identifier that created these embeddings.
        threshold: Similarity threshold.
        
    Returns:
        Dict mapping speaker labels (e.g., "SPEAKER_00") to Speaker objects.
    """
    mapping: dict[str, Speaker] = {}
    
    for label, speaker_emb in speaker_embeddings.items():
        try:
            print(f"      Processing speaker {label} (embedding dim: {len(speaker_emb.embedding)})")
            speaker, is_new = match_or_create_speaker(
                session,
                speaker_emb.embedding,
                embedding_model=embedding_model,
                threshold=threshold,
                label_hint=label,
            )
            mapping[label] = speaker
            
            if is_new:
                print(f"      → Created new speaker: {speaker.name}")
            else:
                print(f"      → Matched {label} to existing speaker: {speaker.name}")
                
        except SpeakerMatchingError as e:
            # If matching fails for one speaker, use a fallback
            print(f"      ⚠️  Speaker matching failed for {label}: {e}")
            print(f"         Falling back to Unknown Speaker")
            # Try to find or create "Unknown Speaker" as fallback
            fallback = get_or_create_unknown_speaker(session, embedding_model)
            mapping[label] = fallback
    
    if not speaker_embeddings:
        print(f"      ⚠️  No speaker embeddings available - speaker separation may fail")
    
    return mapping


def get_or_create_unknown_speaker(session: Session, embedding_model: str | None = None) -> Speaker:
    """
    Get the default "Unknown Speaker" placeholder.
    
    This is used when speaker matching fails or when no embedding
    is available for a detected speaker.
    
    Args:
        session: SQLAlchemy session.
        embedding_model: Optional embedding model identifier. If None, uses config default.
        
    Returns:
        The Unknown Speaker record.
    """
    if embedding_model is None:
        from config import get_config
        embedding_model = get_config().embedding_model
    
    # Try to find existing Unknown Speaker with matching embedding_model
    stmt = select(Speaker).where(
        Speaker.name == "Unknown Speaker",
        Speaker.embedding_model == embedding_model
    )
    speaker = session.execute(stmt).scalars().first()
    
    if speaker is None:
        # Create if doesn't exist
        speaker = Speaker(
            name="Unknown Speaker",
            embedding_model=embedding_model,
            is_verified=True,  # System placeholder
            embedding=None,
        )
        session.add(speaker)
        session.flush()
    
    return speaker


def update_speaker_embedding(
    session: Session,
    speaker_id: UUID,
    new_embedding: list[float],
    replace: bool = False,
) -> Speaker:
    """
    Update a speaker's voice embedding.
    
    Useful for improving speaker recognition over time.
    
    Args:
        session: SQLAlchemy session.
        speaker_id: Speaker UUID.
        new_embedding: New 512-dim embedding.
        replace: If True, replace embedding. If False, average with existing.
        
    Returns:
        Updated Speaker.
        
    Raises:
        ValueError: If speaker not found.
    """
    _validate_embedding(new_embedding)
    
    speaker = session.get(Speaker, speaker_id)
    if speaker is None:
        raise ValueError(f"Speaker not found: {speaker_id}")
    
    if replace or speaker.embedding is None:
        speaker.embedding = new_embedding
    else:
        # Average the embeddings (simple approach)
        # A more sophisticated approach would use weighted averaging
        old = speaker.embedding
        averaged = [(o + n) / 2 for o, n in zip(old, new_embedding)]
        speaker.embedding = averaged
    
    return speaker


def rename_speaker(
    session: Session,
    speaker_id: UUID,
    new_name: str,
    verify: bool = True,
) -> Speaker:
    """
    Rename a speaker (e.g., after human verification).
    
    Args:
        session: SQLAlchemy session.
        speaker_id: Speaker UUID.
        new_name: New display name.
        verify: Whether to mark as verified.
        
    Returns:
        Updated Speaker.
        
    Raises:
        ValueError: If speaker not found.
    """
    speaker = session.get(Speaker, speaker_id)
    if speaker is None:
        raise ValueError(f"Speaker not found: {speaker_id}")
    
    speaker.name = new_name
    if verify:
        speaker.is_verified = True
    
    return speaker
