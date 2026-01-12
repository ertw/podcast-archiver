# Podcast Archiver - Task Runner
# Run `just` to see all available commands

# Load .env file automatically for all recipes
set dotenv-load

# Default recipe: list all available commands
default:
    @just --list

# ─────────────────────────────────────────────────────────────
# Web & Pipeline
# ─────────────────────────────────────────────────────────────

# Run the web server
web:
    uv run python run_web.py

# Run the processing pipeline
pipeline *ARGS:
    uv run python run_pipeline.py {{ARGS}}

# ─────────────────────────────────────────────────────────────
# Database
# ─────────────────────────────────────────────────────────────

# Start PostgreSQL container
db-up:
    docker compose up -d

# Stop PostgreSQL container
db-down:
    docker compose down

# Initialize the database schema and seed data
db-init:
    uv run python init_db.py

# Drop all database tables
db-drop:
    uv run python drop_db.py

# Drop tables including pgvector extension
db-drop-all:
    uv run python drop_db.py --drop-extension

# Full database reset (drop + init)
db-reset: db-drop db-init

# ─────────────────────────────────────────────────────────────
# Dependencies
# ─────────────────────────────────────────────────────────────

# Sync all dependencies
sync:
    uv sync

# Add a new dependency
add *PACKAGES:
    uv add {{PACKAGES}}

# Add a dev dependency
add-dev *PACKAGES:
    uv add --dev {{PACKAGES}}

# ─────────────────────────────────────────────────────────────
# Code Quality
# ─────────────────────────────────────────────────────────────

# Run tests
test *ARGS:
    uv run pytest {{ARGS}}

# Format code with ruff
fmt:
    uv run ruff format .

# Lint code with ruff
lint:
    uv run ruff check .

# Lint and auto-fix
lint-fix:
    uv run ruff check --fix .

# Run all checks (lint + test)
check: lint test
