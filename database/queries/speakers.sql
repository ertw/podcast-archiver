-- Speaker queries for pgvector similarity matching
-- All vector parameters must be cast to ::vector for pgvector compatibility

-- name: GetSpeakerById :one
SELECT * FROM speakers WHERE id = %s;

-- name: FindSimilarSpeaker :one
-- Find the most similar speaker by cosine distance, scoped by embedding model
SELECT 
    id, name, embedding_v512, embedding_model, is_verified,
    1 - (embedding_v512 <=> %s::vector) AS similarity
FROM speakers
WHERE embedding_v512 IS NOT NULL
  AND embedding_model = %s
  AND (embedding_v512 <=> %s::vector) <= %s
ORDER BY embedding_v512 <=> %s::vector
LIMIT 1;

-- name: CreateSpeaker :one
-- Create a new speaker with embedding
INSERT INTO speakers (name, embedding_model, embedding_v512, is_verified)
VALUES (%s, %s, %s::vector, %s)
RETURNING id, name, embedding_v512, embedding_model, is_verified;

-- name: CreateSpeakerWithoutEmbedding :one
-- Create a speaker without embedding (e.g., Unknown Speaker placeholder)
INSERT INTO speakers (name, embedding_model, is_verified, embedding_v512)
VALUES (%s, %s, %s, NULL)
RETURNING id, name, embedding_v512, embedding_model, is_verified;

-- name: GetUnknownSpeaker :one
-- Find existing Unknown Speaker for a given embedding model
SELECT id, name, embedding_v512, embedding_model, is_verified
FROM speakers 
WHERE name = 'Unknown Speaker' AND embedding_model = %s
LIMIT 1;

-- name: UpdateSpeakerEmbedding :one
-- Update a speaker's embedding
UPDATE speakers SET embedding_v512 = %s::vector WHERE id = %s
RETURNING id, name, embedding_v512, embedding_model, is_verified;

-- name: UpdateSpeakerName :one
-- Rename a speaker and optionally mark as verified
UPDATE speakers SET name = %s, is_verified = %s WHERE id = %s
RETURNING id, name, embedding_v512, embedding_model, is_verified;

-- name: GetSpeakerEmbedding :one
-- Get just the embedding for a speaker (for averaging)
SELECT embedding_v512 FROM speakers WHERE id = %s;

-- name: ListSpeakers :many
-- List all speakers, optionally filtered by embedding model
SELECT id, name, embedding_model, is_verified, created_at
FROM speakers
WHERE (%s::text IS NULL OR embedding_model = %s)
ORDER BY name;
