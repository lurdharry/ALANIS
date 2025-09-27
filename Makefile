.PHONY: build build-nocache run up down logs frontend backend clean rebuild all

# Build all services
build:
	docker compose build

# Build specific services
build-backend:
	docker compose build app

build-frontend:
	docker compose build frontend

# Build without cache (fresh build)
build-nocache:
	docker compose build --no-cache

# Run with build
run: build
	docker compose up

# Run in background (build first if needed)
up:
	docker compose up -d --build

# Start everything properly
all: build
	docker compose up -d
	@echo "✅ All services running:"
	@echo "  API: http://localhost:8000/docs"
	@echo "  Frontend: http://localhost:8501"
	@echo "  PgAdmin: http://localhost:5050"

# Backend only
backend: build-backend
	docker compose up -d db redis app
	@echo "API running at http://localhost:8000/docs"

# Frontend only (no deps on backend build)
frontend: build-frontend
	docker compose up -d frontend --no-deps
	@echo "Frontend running at http://localhost:8501"

down:
	docker compose down

logs:
	docker compose logs -f app

logs-frontend:
	docker compose logs -f frontend

# Clean everything
clean:
	docker compose down -v
	docker system prune -f
	rm -rf __pycache__ wheels/ *.egg-info

# Full rebuild and restart
rebuild: clean build-nocache up
	@echo "System rebuilt and running!"

# Quick restart without rebuild
restart:
	docker compose restart app frontend