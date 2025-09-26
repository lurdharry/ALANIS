.PHONY: build build-nocache run up down logs

# Build with cache
build:
	docker compose build

# Build without cache (fresh build)
build-nocache:
	docker compose build --no-cache

# Run with build
run: build
	docker compose up

# Run in background
up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f app

# Build wheels locally (for testing)
build-wheels:
	pip wheel --no-cache-dir --wheel-dir ./wheels -r requirements.txt

# Clean everything
clean:
	docker compose down -v
	docker system prune -f
	rm -rf __pycache__ wheels/ *.egg-info