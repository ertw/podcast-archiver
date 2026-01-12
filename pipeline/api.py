"""
Query helpers for pipeline runs and episodes.
"""
from collections import defaultdict
from uuid import UUID

import psycopg


def is_episode_processed(conn: psycopg.Connection, episode_id: UUID) -> bool:
    """
    Check if episode has any completed pipeline run.
    
    Args:
        conn: Database connection.
        episode_id: Episode UUID.
        
    Returns:
        True if episode has at least one completed run.
    """
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*) FROM pipeline_runs 
            WHERE episode_id = %s AND status = 'completed'
        """, [episode_id])
        count = cur.fetchone()[0] or 0
        return count > 0


def get_episode_runs(conn: psycopg.Connection, episode_id: UUID) -> dict[UUID, list[dict]]:
    """
    Get all runs for an episode, grouped by pipeline.
    
    Args:
        conn: Database connection.
        episode_id: Episode UUID.
        
    Returns:
        Dict mapping pipeline_id to list of pipeline run dicts (newest first).
    """
    with conn.cursor() as cur:
        cur.execute("""
            SELECT * FROM pipeline_runs 
            WHERE episode_id = %s 
            ORDER BY pipeline_id, started_at DESC
        """, [episode_id])
        rows = cur.fetchall()
        
        runs = [{
            "id": row[0],
            "episode_id": row[1],
            "pipeline_id": row[2],
            "status": row[3],
            "error_message": row[4],
            "started_at": row[5],
            "completed_at": row[6],
            "processing_time_seconds": row[7],
            "num_segments": row[8],
            "num_speakers": row[9],
        } for row in rows]
        
        grouped = defaultdict(list)
        for run in runs:
            grouped[run["pipeline_id"]].append(run)
        return dict(grouped)


def get_latest_run(
    conn: psycopg.Connection,
    episode_id: UUID,
    pipeline_id: UUID | None = None,
) -> dict | None:
    """
    Get most recent completed run for an episode.
    
    Args:
        conn: Database connection.
        episode_id: Episode UUID.
        pipeline_id: Optional pipeline ID to filter by.
        
    Returns:
        Most recent completed pipeline run dict, or None if none exists.
    """
    with conn.cursor() as cur:
        if pipeline_id:
            cur.execute("""
                SELECT * FROM pipeline_runs 
                WHERE episode_id = %s AND status = 'completed' AND pipeline_id = %s
                ORDER BY completed_at DESC 
                LIMIT 1
            """, [episode_id, pipeline_id])
        else:
            cur.execute("""
                SELECT * FROM pipeline_runs 
                WHERE episode_id = %s AND status = 'completed'
                ORDER BY completed_at DESC 
                LIMIT 1
            """, [episode_id])
        
        row = cur.fetchone()
        if row is None:
            return None
        
        return {
            "id": row[0],
            "episode_id": row[1],
            "pipeline_id": row[2],
            "status": row[3],
            "error_message": row[4],
            "started_at": row[5],
            "completed_at": row[6],
            "processing_time_seconds": row[7],
            "num_segments": row[8],
            "num_speakers": row[9],
        }
