from pathlib import Path
from sqlalchemy.orm import Session
from database import engine
from pipeline import process_episode

# Process a single episode
with Session(engine) as session:
    episode = process_episode(
        audio_path=Path("./a09504b9-b574-505e-a2ff-d7458597a07d.mp3"),
        session=session
    )
    
    # Commit the transaction to persist data
    session.commit()
    
    print(f"\n📻 Episode: {episode.title}")
    print(f"   Series: {episode.series.title}")
    print(f"   Duration: {episode.duration_seconds:.1f}s")
    print(f"   Segments: {len(episode.segments)}")
    
    # Preview first few segments
    for seg in episode.segments[:5]:
        speaker = seg.speaker.name if seg.speaker else "Unknown"
        print(f"   [{seg.start_time:.1f}s] {speaker}: {seg.text[:60]}...")
