# init_db.py
import uuid
from sqlalchemy import text, select
from sqlalchemy.orm import Session
from database import Base, create_engine, Speaker, Series

# Connection String
DATABASE_URL = "postgresql+psycopg://admin:password@localhost:5433/podcasts"
engine = create_engine(DATABASE_URL)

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
        # Check for 'Unknown Speaker' placeholder
        # We look up by name to avoid creating duplicates on re-runs
        stmt = select(Speaker).where(Speaker.name == "Unknown Speaker")
        existing_unknown = session.execute(stmt).scalars().first()

        if not existing_unknown:
            print("🌱 Seeding 'Unknown Speaker'...")
            unknown_speaker = Speaker(
                name="Unknown Speaker",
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
        
        session.commit()
        print("✅ Seeding complete.")

if __name__ == "__main__":
    try:
        init_db()
        seed_data()
    except Exception as e:
        print(f"❌ Error initializing database: {e}")
