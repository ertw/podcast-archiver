# drop_db.py
"""
Drop all database tables and optionally the pgvector extension.
Run this script before init_db.py when you need to reset the schema.
"""
from sqlalchemy import text
from database import Base, engine

def drop_db(drop_extension: bool = False):
    """
    Drop all database tables.
    
    Args:
        drop_extension: If True, also drop the pgvector extension.
                       Defaults to False to avoid permission issues.
    """
    with engine.connect() as conn:
        # Drop all tables (SQLAlchemy handles foreign key constraints)
        print("🗑️  Dropping all tables...")
        Base.metadata.drop_all(engine)
        conn.commit()
        print("✅ All tables dropped.")
        
        # Optionally drop the vector extension
        if drop_extension:
            print("🗑️  Dropping pgvector extension...")
            conn.execute(text("DROP EXTENSION IF EXISTS vector"))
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
        print("💡 Run 'uv run python init_db.py' to recreate the schema.")
    except Exception as e:
        print(f"❌ Error dropping database schema: {e}")
        sys.exit(1)
