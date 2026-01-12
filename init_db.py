"""Initialize default pipeline (requires Python for config hash computation)."""
from database import pool
from config import compute_pipeline_hash, get_config

def seed_default_pipeline():
    """
    Seed the default pipeline configuration.
    
    This requires Python because we need to compute the config_hash
    deterministically from environment variables.
    """
    config = get_config()
    config_hash = compute_pipeline_hash(
        config.whisper_model,
        config.diarization_model,
        config.embedding_model,
        config.speaker_similarity_threshold,
        True,  # consolidate_segments
    )
    
    with pool.connection() as conn:
        # Check if pipeline with this config_hash already exists
        existing = conn.execute(
            "SELECT id FROM pipelines WHERE config_hash = %s",
            [config_hash]
        ).fetchone()
        
        if existing:
            print("ℹ️  Default pipeline already exists.")
            return
        
        # Create default pipeline
        conn.execute("""
            INSERT INTO pipelines (
                name, description, whisper_model, diarization_model, embedding_model,
                speaker_similarity_threshold, consolidate_segments, config_hash, is_active
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s
            )
        """, [
            "Default",
            "Default pipeline from environment configuration",
            config.whisper_model,
            config.diarization_model,
            config.embedding_model,
            config.speaker_similarity_threshold,
            True,  # consolidate_segments
            config_hash,
            True,  # is_active
        ])
        conn.commit()
        print("🌱 Seeded default pipeline.")

if __name__ == "__main__":
    try:
        seed_default_pipeline()
        print("✅ Default pipeline initialization complete.")
    except Exception as e:
        print(f"❌ Error initializing default pipeline: {e}")
        raise
