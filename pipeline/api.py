# pipeline/api.py
"""
Query helpers for pipeline runs and episodes.
"""
from collections import defaultdict
from uuid import UUID

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from database import PipelineRun


def is_episode_processed(session: Session, episode_id: UUID) -> bool:
    """
    Check if episode has any completed pipeline run.
    
    Args:
        session: SQLAlchemy session.
        episode_id: Episode UUID.
        
    Returns:
        True if episode has at least one completed run.
    """
    count = session.scalar(
        select(func.count(PipelineRun.id))
        .where(PipelineRun.episode_id == episode_id)
        .where(PipelineRun.status == "completed")
    ) or 0
    return count > 0


def get_episode_runs(session: Session, episode_id: UUID) -> dict[UUID, list[PipelineRun]]:
    """
    Get all runs for an episode, grouped by pipeline.
    
    Args:
        session: SQLAlchemy session.
        episode_id: Episode UUID.
        
    Returns:
        Dict mapping pipeline_id to list of PipelineRun objects (newest first).
    """
    runs = list(session.scalars(
        select(PipelineRun)
        .where(PipelineRun.episode_id == episode_id)
        .order_by(PipelineRun.pipeline_id, PipelineRun.started_at.desc())
    ).all())
    
    grouped = defaultdict(list)
    for run in runs:
        grouped[run.pipeline_id].append(run)
    return dict(grouped)


def get_latest_run(
    session: Session,
    episode_id: UUID,
    pipeline_id: UUID | None = None,
) -> PipelineRun | None:
    """
    Get most recent completed run for an episode.
    
    Args:
        session: SQLAlchemy session.
        episode_id: Episode UUID.
        pipeline_id: Optional pipeline ID to filter by.
        
    Returns:
        Most recent completed PipelineRun, or None if none exists.
    """
    stmt = (
        select(PipelineRun)
        .where(PipelineRun.episode_id == episode_id)
        .where(PipelineRun.status == "completed")
        .order_by(PipelineRun.completed_at.desc())
        .limit(1)
    )
    if pipeline_id:
        stmt = stmt.where(PipelineRun.pipeline_id == pipeline_id)
    return session.scalar(stmt)
