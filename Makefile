install:
	pip install -e .[dev]

test:
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest

lint:
	ruff check src tests

serve:
	uvicorn food_delivery_ops.api:app --host 0.0.0.0 --port 8000
