-- Seed Unknown Speaker (idempotent)
-- Note: This uses a unique constraint on (name, embedding_model) to prevent duplicates
-- If that constraint doesn't exist, we'll need to handle it differently

INSERT INTO speakers (name, embedding_model, is_verified, embedding_v512)
VALUES ('Unknown Speaker', 'pyannote/embedding', true, NULL)
ON CONFLICT DO NOTHING;

-- Seed Test Series (optional, for development)
INSERT INTO series (title, author, rss_url)
VALUES ('Test Series', 'System Admin', 'http://localhost/rss')
ON CONFLICT DO NOTHING;

-- Note: Default pipeline seeding requires config hash computation,
-- which stays in Python (see init_db.py changes)
