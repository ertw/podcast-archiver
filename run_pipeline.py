from pathlib import Path
from database import pool
from pipeline import process_episode

# Process a single episode
with pool.connection() as conn:
    episode = process_episode(
        audio_path=Path("./a09504b9-b574-505e-a2ff-d7458597a07d.mp3"),
        conn=conn
    )
    
    # Commit the transaction to persist data
    conn.commit()
    
    print(f"\n📻 Episode: {episode['title']}")
    
    # Get series info
    with conn.cursor() as cur:
        cur.execute("SELECT title FROM series WHERE id = %s", [episode['series_id']])
        series_row = cur.fetchone()
        series_title = series_row[0] if series_row else "Unknown"
    
    print(f"   Series: {series_title}")
    print(f"   Duration: {episode.get('duration_seconds', 0):.1f}s")
    
    # Count segments
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM segments WHERE episode_id = %s", [episode['id']])
        segment_count = cur.fetchone()[0] or 0
    
    print(f"   Segments: {segment_count}")
    
    # Preview first few segments
    with conn.cursor() as cur:
        cur.execute("""
            SELECT seg.start_time, seg.text, s.name
            FROM segments seg
            LEFT JOIN speakers s ON seg.speaker_id = s.id
            WHERE seg.episode_id = %s
            ORDER BY seg.start_time
            LIMIT 5
        """, [episode['id']])
        
        for row in cur.fetchall():
            speaker = row[2] if row[2] else "Unknown"
            print(f"   [{row[0]:.1f}s] {speaker}: {row[1][:60]}...")
