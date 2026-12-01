.PHONY: check test plan

check:
	PYTHONDONTWRITEBYTECODE=1 python3 tools/check_repo.py

test:
	PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v

plan:
	bash scripts/day1/install_env.sh
	bash scripts/day1/preflight.sh
	bash scripts/day1/preprocess_text.sh
	bash scripts/day1/smoke_distill.sh
	bash scripts/day1/export_student.sh
	bash scripts/day1/infer_student.sh
