# SAFER: A Controllable Safeguard for LLMs against Backdoor Attacks

This repository contains the implementation of **SAFER**, a defense framework for controlling the **False Acceptance Rate (FAR)** in backdoor detection for NLP models. The code supports multiple backdoor attack settings, scoring functions, and datasets.

---

## Environment Setup 

### 1. Install uv

First, install `uv` (a fast Python package manager):

```bash
pip install uv
```

### 2. Create Virtual Environment

Our code is tested with **Python 3.10.19**. Create a virtual environment:

```bash
uv venv --python 3.10.19
```

Activate the environment:

```bash
source .venv/bin/activate
```

### 3. Sync Dependencies

This project uses `pyproject.toml` and `uv.lock` to manage dependencies.
To install the exact, reproducible environment, run:

```bash
uv sync
```

This will install all dependencies according to the locked versions in `uv.lock`.


## Running Experiments

We provide a `run.sh` script to reproduce our experiments across different datasets, backdoor attack methods, and scoring functions.

### Supported Configurations

* **Dataset**: `yelp`
* **Backdoor Attack (Poisoner)**:

  * `badnets`
  * `addsent`
  * `stylebkd`
  * `synbkd`
* **Scoring Functions**:

  * `md` (Mahalanobis Distance)
  * `badacts`
* **Defense Method**:

  * `SAFER`
* **Pretrained Model**:

  * `roberta-base` (default)
  * `bert-base-uncased` (optional)

### Run All Experiments

Make sure `run.sh` is executable:

```bash
chmod +x run.sh
```

Then run:

```bash
bash run.sh
```

The script iterates over all combinations of:

* scoring functions,
* backdoor attack methods,
* and datasets,
  and executes `main.py` with the corresponding arguments.

---

## Script Details

The core command executed in `run.sh` is:

```bash
python main.py \
  --dataset_name yelp \
  --poisoner_name <poisoner_name> \
  --method SAFER \
  --score_name <score_name> \
  --model_name roberta-base
```

To switch to BERT, uncomment the following line in `run.sh`:

```bash
# --model_name bert-base-uncased
```

---

## Model Checkpoints

Trained models and intermediate results are saved under:

```bash
./models
```

You may modify `MODEL_SAVE_PATH` in `run.sh` if needed.

