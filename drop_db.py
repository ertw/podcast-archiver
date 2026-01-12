"""
Drop all database tables and optionally the pgvector extension.
Run this script before init_db.py when you need to reset the schema.
"""
import os
import psycopg


def _build_database_url() -> str:
    """Build database URL from environment variables."""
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

def drop_db(drop_extension: bool = False):
    """
    Drop all database tables.
    
    Args:
        drop_extension: If True, also drop the pgvector extension.
                       Defaults to False to avoid permission issues.
    """
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            # Drop all tables (in reverse dependency order)
            print("🗑️  Dropping all tables...")
            
            tables = [
                "transcription_jobs",
                "feed_episodes",
                "segments",
                "pipeline_runs",
                "episodes",
                "speakers",
                "series",
                "pipelines",
            ]
            
            for table in tables:
                cur.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
            
            conn.commit()
            print("✅ All tables dropped.")
            
            # Optionally drop the vector extension
            if drop_extension:
                print("🗑️  Dropping pgvector extension...")
                cur.execute("DROP EXTENSION IF EXISTS vector CASCADE")
                conn.commit()
                print("✅ Extension dropped.")
            else:
                print("ℹ️  pgvector extension preserved (use --drop-extension to remove)")

if __name__ == "__main__":
    import sys
    
    # Check for --drop-extension flag
    drop_ext = "--drop-extension" in sys.argv
    
    try:
        drop_db(drop_extension=drop_ext)
        print("\n✅ Database schema reset complete.")
        print("💡 Run 'just db-init' to recreate the schema.")
    except Exception as e:
        print(f"❌ Error dropping database schema: {e}")
        sys.exit(1)
