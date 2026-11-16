PYTHON ?= python3

N_CLUSTERS ?= 4
MAX_ITERS ?= 100
SEED ?= 42

.PHONY: install data run explain notebook clean

install:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) src/main.py data --seed $(SEED)

run:
	$(PYTHON) src/main.py run --n-clusters $(N_CLUSTERS) --max-iters $(MAX_ITERS) --seed $(SEED)

explain:
	$(PYTHON) src/main.py explain

notebook:
	jupyter notebook jupyter-notebook/kmeans.ipynb

# Remove generated artifacts (keeps source).
clean:
	rm -rf output
	rm -f dataset/blobs.csv dataset/centers.csv dataset/blobs.pt
	find . -type d -name '__pycache__' -exec rm -rf {} +
	find . -type d -name '.ipynb_checkpoints' -exec rm -rf {} +
