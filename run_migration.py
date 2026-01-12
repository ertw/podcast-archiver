"""
Execute a SQL migration file against the database.
"""
import os
import sys
from pathlib import Path

import psycopg


def run_migration(migration_file: Path) -> None:
    """
    Execute a SQL migration file.
    
    Args:
        migration_file: Path to the SQL migration file.
        
    Raises:
        FileNotFoundError: If migration file doesn't exist.
        psycopg.Error: If SQL execution fails.
    """
    if not migration_file.exists():
        raise FileNotFoundError(f"Migration file not found: {migration_file}")
    
    print(f"📝 Executing migration: {migration_file}")
    
    # Read the SQL file
    sql_content = migration_file.read_text()
    
    # Get database URL (don't import from database module to avoid creating pool)
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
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
        database_url = f"postgresql://{user}:{password}@{host}:{port}/{db}"
    
    # Connect and execute
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            try:
                # Execute the SQL (may contain multiple statements)
                # psycopg3's execute() handles multiple statements automatically
                cur.execute(sql_content)
                conn.commit()
                print("✅ Migration executed successfully")
            except psycopg.Error as e:
                conn.rollback()
                print(f"❌ Migration failed: {e}")
                print(f"   File: {migration_file}")
                raise


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run python run_migration.py <migration_file.sql>")
        sys.exit(1)
    
    migration_path = Path(sys.argv[1])
    
    try:
        run_migration(migration_path)
        sys.exit(0)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except psycopg.Error as e:
        print(f"Database error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
