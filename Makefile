.PHONY: help up down logs shell clean test

help:
	@echo "Commands:"
	@echo "  make up      - Start all services"
	@echo "  make down    - Stop all services"
	@echo "  make logs    - View logs"
	@echo "  make shell   - Enter app container"
	@echo "  make clean   - Clean everything"
	@echo "  make test    - Test the API"

up:
	docker-compose up -d
	@echo "✅ Services started!"
	@echo "📚 API Docs: http://localhost:8000/docs"
	@echo "🔍 Health Check: http://localhost:8000/health"

down:
	docker-compose down

logs:
	docker-compose logs -f app

shell:
	docker-compose exec app bash

clean:
	docker-compose down -v
	rm -rf __pycache__ logs/* data/*

test:
	@echo "Testing API..."
	@curl -s http://localhost:8000/health | python -m json.tool