"""Database connection pool with pgvector support."""
import os
import psycopg
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector


def _build_database_url() -> str:
    """
    Build database URL from environment variables.
    
    Uses DATABASE_URL if set, otherwise constructs from component parts.
    """
    if url := os.getenv("DATABASE_URL"):
        return url
    
    user = os.getenv("POSTGRES_USER", "admin")
    password = os.getenv("POSTGRES_PASSWORD")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5433")
    db = os.getenv("POSTGRES_DB", "podcasts")
    
    if not password:
        raise RuntimeError(
            "Database password not configured. "
            "Set DATABASE_URL or POSTGRES_PASSWORD in .env file."
        )
    
    return f"postgresql://{user}:{password}@{host}:{port}/{db}"


DATABASE_URL = _build_database_url()

def _configure_connection(conn: psycopg.Connection) -> None:
    """Register pgvector type adapter on each connection."""
    register_vector(conn)

pool = ConnectionPool(
    conninfo=DATABASE_URL,
    min_size=2,
    max_size=10,
    configure=_configure_connection,
)

def get_conn():
    """FastAPI dependency for database connections."""
    with pool.connection() as conn:
        yield conn

# For direct use (non-FastAPI contexts)
def get_connection():
    """Get a connection from the pool (use as context manager)."""
    return pool.connection()
