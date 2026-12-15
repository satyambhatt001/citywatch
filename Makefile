# Common commands. Usage: make up | make clean-up | make logs | make test | make tune

up:            ## build and start the whole stack
	docker compose up --build

clean-up:      ## wipe data volumes and start fresh
	docker compose down -v && docker compose up --build

down:
	docker compose down

logs:
	docker compose logs -f api consumer simulator

test:          ## offline backend + vision tests
	cd backend && python -m pytest -q tests/test_core.py
	cd vision && python -m pytest -q test_vision.py

tune:          ## re-run all tuning (classifier, detectors, risk model)
	cd backend && python -m app.nlp.tune && python -m app.detection.tune && python -m app.ml.tune

.PHONY: up clean-up down logs test tune
