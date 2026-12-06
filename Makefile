PYTHON ?= python3

.PHONY: reproduce check-data verify

reproduce: check-data
	$(PYTHON) results/run_diverse_clean_stack.py
	$(PYTHON) results/run_discrete_hazard.py
	$(PYTHON) results/run_neural_128.py
	$(PYTHON) scripts/check_submission.py

check-data:
	$(PYTHON) scripts/check_inputs.py

verify:
	$(PYTHON) scripts/check_submission.py
