# BeeFast developer task helpers (offline checks only; no GPU/CUDA needed).
PYTHON ?= python3

.PHONY: check check-bash help

check:
	$(PYTHON) tests/check_repo.py

check-bash:
	bash tests/check_repo.sh

help:
	@echo "make check       - run offline repository checks (python3 tests/check_repo.py)"
	@echo "make check-bash  - run tests/check_repo.sh (Linux / Git Bash)"
