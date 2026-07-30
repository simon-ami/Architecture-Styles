.PHONY: setup lint format tree clean check-structure kaggle-login download-data \
		import-data audit prepare-review rank-outliers review replenish-review \
		validate-review split dataset-check baseline-majority train-hog train-resnet \
		train-swin explain-final explainability-check activation-maximization \
		robustness-run robustness-check freeze-final final-test

setup:
	uv sync --dev

lint:
	uv run ruff check src

format:
	uv run ruff format src

kaggle-login:
	uv run kaggle auth login

download-data:
	mkdir -p data/download
	uv run kaggle datasets download dumitrux/architectural-styles-dataset --unzip --path data/download
	uv run python -m archstyle.data --config configs/dataset.yaml import --source data/download
	@echo "Dataset imported. Next run: make audit"

import-data:
	@test -n "$(SOURCE)" || (echo 'Usage: make import-data SOURCE="/path/to/extracted/archive"' && exit 1)
	uv run python -m archstyle.data --config configs/dataset.yaml import --source "$(SOURCE)"


audit:
	uv run python -m archstyle.data --config configs/dataset.yaml audit

prepare-review:
	uv run python -m archstyle.data --config configs/dataset.yaml prepare-review

rank-outliers:
	uv run python -m archstyle.data --config configs/dataset.yaml rank-outliers

review:
	@echo "MANUAL STEP: Open notebooks/01_dataset_audit.ipynb in VS Code over SSH."
	@echo "Run all cells, then decide Keep/Remove for every item in Required pending."
	@echo "Your decisions are saved immediately to data/metadata/cleaned_images.csv."

replenish-review:
	uv run python -m archstyle.data --config configs/dataset.yaml replenish-review

validate-review:
	uv run python -m archstyle.data --config configs/dataset.yaml validate-review

split:
	uv run python -m archstyle.data --config configs/dataset.yaml split

dataset-check:
	uv run python -m archstyle.data --config configs/dataset.yaml check

baseline-majority:
	uv run python -m archstyle.baseline_majority --dataset-config configs/dataset.yaml

train-hog:
	uv run python -m archstyle.train_hog_svm --config configs/hog_svm.yaml --dataset-config configs/dataset.yaml

train-resnet:
	uv run python -m archstyle.train_resnet --config configs/resnet18.yaml --dataset-config configs/dataset.yaml

train-swin:
	uv run python -m archstyle.train_swin --config configs/swin_tiny.yaml --dataset-config configs/dataset.yaml

explain-final:
	uv run python -m archstyle.explain --config configs/explainability.yaml --dataset-config configs/dataset.yaml

activation-maximization:
	uv run python -m archstyle.maximize_activations --config configs/activation_maximization.yaml --dataset-config configs/dataset.yaml

explainability-check: lint check-structure dataset-check

robustness-run:
	uv run python -m archstyle.run_robustness --config configs/robustness.yaml --dataset-config configs/dataset.yaml

robustness-check: lint check-structure dataset-check

freeze-final:
	uv run python -m archstyle.final_evaluation freeze --dataset-config configs/dataset.yaml --robustness-config configs/robustness.yaml --output reports/final_model_manifest.json

final-test:
	@test "$(CONFIRM)" = "FINAL_TEST" || (echo 'MANUAL SAFETY GATE: use make final-test CONFIRM=FINAL_TEST only after committing reports/final_model_manifest.json' && exit 1)
	uv run python -m archstyle.final_evaluation run --dataset-config configs/dataset.yaml --manifest reports/final_model_manifest.json --final --confirmation "$(CONFIRM)"

tree:
	find . -maxdepth 4 -type f | sort

clean:
	rm -rf .ruff_cache .pytest_cache

check-structure:
	@test -f pyproject.toml
	@test -f README.md
	@test -f configs/dataset.yaml
	@test -f configs/hog_svm.yaml
	@test -f configs/resnet18.yaml
	@test -f configs/swin_tiny.yaml
	@test -f configs/explainability.yaml
	@test -f configs/activation_maximization.yaml
	@test -f configs/robustness.yaml
	@test -f notebooks/01_dataset_audit.ipynb
	@test -f notebooks/02_hog_baseline.ipynb
	@test -f notebooks/03_resnet_validation.ipynb
	@test -f notebooks/04_swin_validation.ipynb
	@test -f notebooks/05_explainability.ipynb
	@test -f notebooks/06_robustness.ipynb
	@test -f notebooks/07_final_test.ipynb
	@test -d data/raw
	@test -d data/metadata
	@test -d src/archstyle
	@test -d reports/figures
	@test -d reports/tables
	@echo "Structure looks OK."
