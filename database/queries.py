"""
SQL query loader with prepared statement support.

Loads SQL from .sql files and executes them as prepared statements for safety and performance.
"""
from pathlib import Path
from functools import lru_cache

import psycopg


QUERIES_DIR = Path(__file__).parent / "queries"

# Query cache: maps (file, query_name) to SQL string
_query_cache: dict[tuple[str, str], str] = {}


@lru_cache(maxsize=32)
def _load_queries_from_file(filename: str) -> dict[str, str]:
    """
    Parse a .sql file and extract named queries.
    
    Expects format:
        -- name: QueryName :one/:many/:exec
        SELECT ...;
    
    Args:
        filename: Name of the SQL file (e.g., "speakers.sql").
        
    Returns:
        Dict mapping query names to SQL strings.
        
    Raises:
        FileNotFoundError: If the SQL file doesn't exist.
    """
    filepath = QUERIES_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"SQL file not found: {filepath}")
    
    content = filepath.read_text()
    queries: dict[str, str] = {}
    
    current_name: str | None = None
    current_sql: list[str] = []
    
    for line in content.split("\n"):
        stripped = line.strip()
        
        # Check for query name comment
        if stripped.startswith("-- name:"):
            # Save previous query if exists
            if current_name and current_sql:
                queries[current_name] = "\n".join(current_sql).strip()
            
            # Parse new query name (format: "-- name: QueryName :one")
            parts = stripped[8:].strip().split()
            current_name = parts[0] if parts else None
            current_sql = []
        elif current_name is not None:
            # Skip comment-only lines at the start of a query
            if stripped.startswith("--"):
                continue
            current_sql.append(line)
    
    # Save last query
    if current_name and current_sql:
        queries[current_name] = "\n".join(current_sql).strip()
    
    return queries


def get_query(filename: str, query_name: str) -> str:
    """
    Get a named SQL query from a file.
    
    Args:
        filename: SQL file name (e.g., "speakers.sql").
        query_name: Name of the query (e.g., "FindSimilarSpeaker").
        
    Returns:
        The SQL query string.
        
    Raises:
        KeyError: If query name not found.
        FileNotFoundError: If SQL file not found.
    """
    queries = _load_queries_from_file(filename)
    if query_name not in queries:
        raise KeyError(f"Query '{query_name}' not found in {filename}. Available: {list(queries.keys())}")
    return queries[query_name]


def execute_one(
    conn: psycopg.Connection,
    filename: str,
    query_name: str,
    params: list | tuple | None = None,
    *,
    prepare: bool = True,
) -> tuple | None:
    """
    Execute a query and return one row.
    
    Uses prepared statements by default for safety and performance.
    
    Args:
        conn: Database connection.
        filename: SQL file name.
        query_name: Query name.
        params: Query parameters.
        prepare: Whether to use prepared statement (default True).
        
    Returns:
        Single row tuple or None if no results.
    """
    sql = get_query(filename, query_name)
    with conn.cursor() as cur:
        cur.execute(sql, params, prepare=prepare)
        return cur.fetchone()


def execute_many(
    conn: psycopg.Connection,
    filename: str,
    query_name: str,
    params: list | tuple | None = None,
    *,
    prepare: bool = True,
) -> list[tuple]:
    """
    Execute a query and return all rows.
    
    Args:
        conn: Database connection.
        filename: SQL file name.
        query_name: Query name.
        params: Query parameters.
        prepare: Whether to use prepared statement (default True).
        
    Returns:
        List of row tuples.
    """
    sql = get_query(filename, query_name)
    with conn.cursor() as cur:
        cur.execute(sql, params, prepare=prepare)
        return cur.fetchall()


def execute(
    conn: psycopg.Connection,
    filename: str,
    query_name: str,
    params: list | tuple | None = None,
    *,
    prepare: bool = True,
) -> int:
    """
    Execute a query without returning results (INSERT/UPDATE/DELETE).
    
    Args:
        conn: Database connection.
        filename: SQL file name.
        query_name: Query name.
        params: Query parameters.
        prepare: Whether to use prepared statement (default True).
        
    Returns:
        Number of rows affected.
    """
    sql = get_query(filename, query_name)
    with conn.cursor() as cur:
        cur.execute(sql, params, prepare=prepare)
        return cur.rowcount


# Convenience constants for common query files
SPEAKERS = "speakers.sql"
