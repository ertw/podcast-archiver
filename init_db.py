# init_db.py
import uuid
from sqlalchemy import text, select
from sqlalchemy.orm import Session
from database import Base, engine, Speaker, Series
from pipeline.definitions import get_default_pipeline
from config import get_config

def init_db():
    # 1. Enable Extensions
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.commit()
    
    # 2. Create Tables (Idempotent: skips if they exist)
    Base.metadata.create_all(engine)
    print("✅ Database Schema verified.")

def seed_data():
    """
    Populates the DB with required baseline data.
    """
    with Session(engine) as session:
        # Check for 'Unknown Speaker' placeholder with default embedding model
        # We look up by name and embedding_model to avoid creating duplicates
        config = get_config()
        stmt = select(Speaker).where(
            Speaker.name == "Unknown Speaker",
            Speaker.embedding_model == config.embedding_model
        )
        existing_unknown = session.execute(stmt).scalars().first()

        if not existing_unknown:
            print("🌱 Seeding 'Unknown Speaker'...")
            unknown_speaker = Speaker(
                name="Unknown Speaker",
                embedding_model=config.embedding_model,
                is_verified=True, # It is a 'known' system placeholder
                embedding=None    # No specific voice vector yet
            )
            session.add(unknown_speaker)
        else:
            print("ℹ️ 'Unknown Speaker' already exists.")

        # Optional: Seed a Test Series
        stmt = select(Series).where(Series.title == "Test Series")
        existing_series = session.execute(stmt).scalars().first()
        
        if not existing_series:
            print("🌱 Seeding 'Test Series'...")
            test_series = Series(
                title="Test Series",
                author="System Admin",
                rss_url="http://localhost/rss"
            )
            session.add(test_series)
        
        # Seed default pipeline
        print("🌱 Seeding default pipeline...")
        get_default_pipeline(session)
        
        session.commit()
        print("✅ Seeding complete.")

if __name__ == "__main__":
    try:
        init_db()
        seed_data()
    except Exception as e:
        print(f"❌ Error initializing database: {e}")
