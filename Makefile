.PHONY: install run lint test

install:
	pip install -r requirements.txt

run:
	python -m qwen_autothinker --hours $(HOURS) --temp $(TEMP)

lint:
	# Add your preferred linter command here, e.g., flake8 or pylint
	@echo "Linter not configured yet."

test:
	pytest