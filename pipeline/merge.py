# pipeline/merge.py
"""
Merge transcript with speaker diarization.
Aligns word-level timestamps with speaker turns to create speaker-attributed segments.
"""
from pipeline.exceptions import MergeError
from pipeline.models import (
    TranscriptResult,
    DiarizationResult,
    MergedSegment,
    Word,
    SpeakerTurn,
)


def _calculate_overlap(
    word_start: float,
    word_end: float,
    turn_start: float,
    turn_end: float,
) -> float:
    """
    Calculate the overlap duration between a word and a speaker turn.
    
    Returns:
        Overlap duration in seconds (0 if no overlap).
    """
    overlap_start = max(word_start, turn_start)
    overlap_end = min(word_end, turn_end)
    return max(0, overlap_end - overlap_start)


def _find_speaker_for_word(
    word: Word,
    turns: list[SpeakerTurn],
    default_speaker: str = "UNKNOWN",
) -> str:
    """
    Find the speaker for a given word based on maximum overlap.
    
    If the word falls in a gap between speakers, assigns to the
    speaker with the closest turn boundary.
    
    Args:
        word: The word to assign.
        turns: List of speaker turns.
        default_speaker: Fallback if no speaker found.
        
    Returns:
        Speaker label string.
    """
    if not turns:
        return default_speaker
    
    # Find the turn with maximum overlap
    best_overlap = 0.0
    best_speaker = None
    
    for turn in turns:
        overlap = _calculate_overlap(word.start, word.end, turn.start, turn.end)
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = turn.speaker_label
    
    if best_speaker is not None:
        return best_speaker
    
    # No overlap found - word is in a gap between speaker turns
    # Find the closest turn boundary
    word_mid = (word.start + word.end) / 2
    min_distance = float("inf")
    closest_speaker = default_speaker
    
    for turn in turns:
        # Distance to turn start
        dist_to_start = abs(word_mid - turn.start)
        if dist_to_start < min_distance:
            min_distance = dist_to_start
            closest_speaker = turn.speaker_label
        
        # Distance to turn end
        dist_to_end = abs(word_mid - turn.end)
        if dist_to_end < min_distance:
            min_distance = dist_to_end
            closest_speaker = turn.speaker_label
    
    return closest_speaker


def _group_words_by_speaker(
    words: list[Word],
    turns: list[SpeakerTurn],
    max_gap_seconds: float = 1.0,
) -> list[tuple[str, list[Word]]]:
    """
    Group consecutive words by speaker.
    
    Words with the same speaker are grouped together.
    Long gaps (silence) can also trigger a new group even with the same speaker.
    
    Args:
        words: List of words with timestamps.
        turns: List of speaker turns.
        max_gap_seconds: Maximum gap before starting a new segment.
        
    Returns:
        List of (speaker_label, words) tuples.
    """
    if not words:
        return []
    
    groups: list[tuple[str, list[Word]]] = []
    current_speaker = None
    current_words: list[Word] = []
    
    for word in words:
        speaker = _find_speaker_for_word(word, turns)
        
        # Check if we should start a new group
        should_break = False
        
        if speaker != current_speaker:
            should_break = True
        elif current_words:
            # Check for long gap (indicates pause/new thought)
            gap = word.start - current_words[-1].end
            if gap > max_gap_seconds:
                should_break = True
        
        if should_break and current_words:
            groups.append((current_speaker, current_words))
            current_words = []
        
        current_speaker = speaker
        current_words.append(word)
    
    # Don't forget the last group
    if current_words and current_speaker:
        groups.append((current_speaker, current_words))
    
    return groups


def merge_transcript_with_speakers(
    transcript: TranscriptResult,
    diarization: DiarizationResult,
    max_gap_seconds: float = 1.0,
    min_segment_words: int = 1,
) -> list[MergedSegment]:
    """
    Merge transcription with speaker diarization.
    
    This is the core alignment step. For each word in the transcript,
    we determine which speaker was talking based on the diarization
    timestamps. Consecutive words from the same speaker are grouped
    into segments.
    
    Args:
        transcript: TranscriptResult from WhisperX.
        diarization: DiarizationResult from PyAnnote.
        max_gap_seconds: Maximum gap before forcing a segment break.
        min_segment_words: Minimum words per segment (filters noise).
        
    Returns:
        List of MergedSegments with speaker labels.
        
    Raises:
        MergeError: If merging fails (empty inputs, etc.)
    """
    if not transcript.segments:
        raise MergeError("Empty transcript - no segments to merge")
    
    if not diarization.turns:
        raise MergeError("Empty diarization - no speaker turns detected")
    
    # Get all words from transcript
    all_words = transcript.all_words
    
    if not all_words:
        # Fall back to segment-level if no word timestamps
        return _merge_segment_level(transcript, diarization)
    
    # Group words by speaker
    word_groups = _group_words_by_speaker(
        all_words,
        diarization.turns,
        max_gap_seconds=max_gap_seconds,
    )
    
    # Convert groups to MergedSegments
    merged_segments: list[MergedSegment] = []
    
    for speaker_label, words in word_groups:
        if len(words) < min_segment_words:
            continue
        
        # Build text from words
        text = " ".join(w.text for w in words).strip()
        
        if not text:
            continue
        
        merged_segments.append(MergedSegment(
            text=text,
            start=words[0].start,
            end=words[-1].end,
            speaker_label=speaker_label,
            words=words,
        ))
    
    return merged_segments


def _merge_segment_level(
    transcript: TranscriptResult,
    diarization: DiarizationResult,
) -> list[MergedSegment]:
    """
    Fallback: merge at segment level when word timestamps unavailable.
    
    Uses the midpoint of each transcript segment to determine speaker.
    Less accurate but works when alignment fails.
    """
    merged_segments: list[MergedSegment] = []
    
    for seg in transcript.segments:
        # Use segment midpoint to find speaker
        midpoint = (seg.start + seg.end) / 2
        
        # Find speaker at midpoint
        speaker = None
        for turn in diarization.turns:
            if turn.start <= midpoint <= turn.end:
                speaker = turn.speaker_label
                break
        
        if speaker is None:
            # Find closest speaker
            min_dist = float("inf")
            for turn in diarization.turns:
                dist = min(abs(midpoint - turn.start), abs(midpoint - turn.end))
                if dist < min_dist:
                    min_dist = dist
                    speaker = turn.speaker_label
        
        speaker = speaker or "UNKNOWN"
        
        merged_segments.append(MergedSegment(
            text=seg.text,
            start=seg.start,
            end=seg.end,
            speaker_label=speaker,
            words=seg.words,
        ))
    
    return merged_segments


def merge_consecutive_same_speaker(
    segments: list[MergedSegment],
    max_gap_seconds: float = 2.0,
) -> list[MergedSegment]:
    """
    Optional post-processing: merge consecutive segments from same speaker.
    
    This can reduce segment count by combining short utterances.
    
    Args:
        segments: List of merged segments.
        max_gap_seconds: Maximum gap to allow when merging.
        
    Returns:
        Consolidated list of segments.
    """
    if not segments:
        return []
    
    merged: list[MergedSegment] = []
    current = segments[0]
    
    for next_seg in segments[1:]:
        gap = next_seg.start - current.end
        
        if (next_seg.speaker_label == current.speaker_label 
            and gap <= max_gap_seconds):
            # Merge with current
            current = MergedSegment(
                text=f"{current.text} {next_seg.text}",
                start=current.start,
                end=next_seg.end,
                speaker_label=current.speaker_label,
                words=current.words + next_seg.words,
            )
        else:
            merged.append(current)
            current = next_seg
    
    merged.append(current)
    return merged
