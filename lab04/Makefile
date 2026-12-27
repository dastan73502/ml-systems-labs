.PHONY: all install test clean

all:
	python run.py

install:
	pip install -r requirements.txt

test:
	python -m pytest -q tests

# results/label_audit_sample.csv holds the manual verdicts, so clean keeps it
clean:
	rm -rf data data_card.md
	if [ -d results ]; then find results -type f ! -name label_audit_sample.csv -delete; fi
