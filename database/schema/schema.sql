-- Extensions
CREATE EXTENSION IF NOT EXISTS vector;

-- Tables

CREATE TABLE pipelines (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL UNIQUE,
    description TEXT,
    whisper_model TEXT NOT NULL,
    diarization_model TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    speaker_similarity_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.85,
    consolidate_segments BOOLEAN NOT NULL DEFAULT true,
    config_hash TEXT NOT NULL UNIQUE,
    created_at TIMESTAMP WITHOUT TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN NOT NULL DEFAULT true
);

CREATE INDEX idx_pipelines_config_hash ON pipelines(config_hash);

CREATE TABLE series (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title VARCHAR NOT NULL,
    author VARCHAR,
    rss_url VARCHAR UNIQUE,
    image_url VARCHAR,
    image_cached_path VARCHAR,
    last_fetched TIMESTAMP WITHOUT TIME ZONE
);

CREATE INDEX idx_series_title ON series(title);

CREATE TABLE episodes (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    series_id UUID NOT NULL REFERENCES series(id),
    title VARCHAR NOT NULL,
    publish_date TIMESTAMP WITHOUT TIME ZONE,
    file_path VARCHAR NOT NULL,
    duration_seconds DOUBLE PRECISION,
    source_hash VARCHAR(64) UNIQUE
);

CREATE INDEX idx_episodes_source_hash ON episodes(source_hash);
CREATE INDEX idx_episodes_series_id ON episodes(series_id);

CREATE TABLE speakers (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR NOT NULL DEFAULT 'Unknown Speaker',
    embedding_v512 vector(512),
    embedding_model TEXT NOT NULL DEFAULT 'pyannote/embedding',
    is_verified BOOLEAN NOT NULL DEFAULT false
);

CREATE INDEX idx_speakers_embedding_model ON speakers(embedding_model);
CREATE INDEX speaker_embedding_idx ON speakers 
    USING hnsw (embedding_v512 vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE TABLE pipeline_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    episode_id UUID NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    pipeline_id UUID NOT NULL REFERENCES pipelines(id) ON DELETE RESTRICT,
    status TEXT NOT NULL DEFAULT 'pending',
    error_message TEXT,
    started_at TIMESTAMP WITHOUT TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP WITHOUT TIME ZONE,
    processing_time_seconds DOUBLE PRECISION,
    num_segments INTEGER,
    num_speakers INTEGER
);

CREATE INDEX ix_pipeline_runs_episode_id ON pipeline_runs(episode_id);
CREATE INDEX ix_pipeline_runs_pipeline_id ON pipeline_runs(pipeline_id);
CREATE INDEX ix_pipeline_runs_status ON pipeline_runs(status);
CREATE INDEX ix_pipeline_runs_episode_pipeline ON pipeline_runs(episode_id, pipeline_id);

CREATE TABLE segments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    pipeline_run_id UUID NOT NULL REFERENCES pipeline_runs(id) ON DELETE CASCADE,
    episode_id UUID NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    speaker_id UUID REFERENCES speakers(id) ON DELETE SET NULL,
    start_time DOUBLE PRECISION NOT NULL,
    end_time DOUBLE PRECISION NOT NULL,
    text TEXT NOT NULL,
    text_embedding_v1536 vector(1536)
);

CREATE INDEX ix_segments_pipeline_run_id ON segments(pipeline_run_id);
CREATE INDEX ix_segments_episode_id ON segments(episode_id);
CREATE INDEX ix_segments_speaker_id ON segments(speaker_id);

CREATE TABLE feed_episodes (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    series_id UUID NOT NULL REFERENCES series(id),
    guid VARCHAR NOT NULL,
    title VARCHAR NOT NULL,
    description TEXT,
    audio_url VARCHAR NOT NULL,
    image_url VARCHAR,
    image_cached_path VARCHAR,
    duration_seconds INTEGER,
    pub_date TIMESTAMP WITHOUT TIME ZONE,
    episode_id UUID REFERENCES episodes(id)
);

CREATE INDEX idx_feed_episodes_guid ON feed_episodes(guid);
CREATE INDEX idx_feed_episodes_series_id ON feed_episodes(series_id);

CREATE TABLE transcription_jobs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    feed_episode_id UUID NOT NULL REFERENCES feed_episodes(id),
    pipeline_id UUID NOT NULL REFERENCES pipelines(id) ON DELETE RESTRICT,
    status VARCHAR NOT NULL,
    priority INTEGER NOT NULL DEFAULT 1000,
    error_message TEXT,
    created_at TIMESTAMP WITHOUT TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    started_at TIMESTAMP WITHOUT TIME ZONE,
    completed_at TIMESTAMP WITHOUT TIME ZONE
);

CREATE INDEX ix_transcription_jobs_pipeline_id ON transcription_jobs(pipeline_id);
CREATE INDEX ix_transcription_jobs_queue ON transcription_jobs(status, priority, created_at);
