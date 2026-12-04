# Human vs AI Text Classifier

A length-gated Mixture-of-Experts model that tells human-written text from AI-generated text, including short inputs.

[Live demo](https://moe-text-classifier-pravesh12.vercel.app/) · [API](https://moe-text-classifier-pravesh12.vercel.app/api/predict) · [Quickstart](#quickstart) · [Contributing](CONTRIBUTING.md)

![Web interface showing a classification result](assets/live-inference.png)

**Try it online, nothing to install: https://moe-text-classifier-pravesh12.vercel.app**

**Run it on your computer** (needs [Git](https://git-scm.com/downloads) and [Python](https://www.python.org/downloads/) 3.11 to 3.14):

macOS / Linux:

```bash
git clone https://github.com/pravesh34/AI_generated_text_classification.git
cd AI_generated_text_classification
./run.sh --install
```

Windows (Command Prompt or PowerShell):

```bat
git clone https://github.com/pravesh34/AI_generated_text_classification.git
cd AI_generated_text_classification
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python scripts\serve_site.py
```

Then open http://localhost:8000. See [Quickstart](#quickstart) for restarting, stopping and the optional API.

## Why

Detectors usually report accuracy on long essays. On a chat reply or the first paragraph of an answer, a single model trained on essays loses most of its signal. This project routes each input to an expert trained on text of that length.

## Results

Measured on 5,000 held-out essays unless noted.

| Condition | Single model | Mixture of experts |
|---|---:|---:|
| Full text | 99.26% | 98.96% |
| First 200 words | 98.36% | 97.62% |
| First 150 words | 97.40% | 95.58% |
| First 100 words | 94.10% | 95.20% |
| First 50 words | 83.28% | 93.12% |
| First 25 words | 67.42% | 86.06% |
| First sentence | 59.82% | 81.64% |
| Unseen chat domain (HC3 holdout) | 48.56% | 98.52% |
| Modern LLM holdout (GPT-4, Claude) | 85.52% | 95.70% |

The experts give up a little accuracy on longer essays in exchange for large gains on short and unfamiliar text. Raw numbers are in [`results/`](results/).

## How it works

```text
text
 └─ length gate (word count)
     ├─ ≤ 150 words  → short expert
     ├─ 151–400      → long expert
     └─ > 400        → very long expert
          word TF-IDF + character TF-IDF + logistic regression
 └─ type gate (chat / casual / essay)
 └─ length-adaptive threshold → label, confidence, warning
```

Inputs under 25 words return a warning. Details are in [`moe/README.md`](moe/README.md).

## Quickstart

To just try it, use the [live demo](https://moe-text-classifier-pravesh12.vercel.app/). To run it on your own computer:

You need [Git](https://git-scm.com/downloads) and [Python](https://www.python.org/downloads/) 3.11 to 3.14. Trained models are included, so nothing has to be trained. Only four small packages are installed: `numpy`, `scipy`, `scikit-learn` and `joblib`.

### macOS / Linux

```bash
git clone https://github.com/pravesh34/AI_generated_text_classification.git
cd AI_generated_text_classification
./run.sh --install
```

Open http://localhost:8000. Later runs only need `./run.sh`. Stop the website with:

```bash
pkill -f 'serve_site.py|serving/api.py'
```

Run `./run.sh --help` for options.

### Windows

In Command Prompt or PowerShell:

```bat
git clone https://github.com/pravesh34/AI_generated_text_classification.git
cd AI_generated_text_classification
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python scripts\serve_site.py
```

Open http://localhost:8000 and press Ctrl+C in the window to stop. Later runs only need the last line.

If `python` opens the Microsoft Store or shows an older version, install Python from python.org and use `py -3.13` in place of `python` in the `venv` line.

### Optional: REST API

The website does not need it. To also run the API at http://localhost:8001/docs and the tests in `serving/`:

```bash
venv/bin/python -m pip install -r serving/requirements.txt   # Windows: venv\Scripts\python -m pip install -r serving\requirements.txt
./run.sh                                                 # Windows: venv\Scripts\python serving\api.py
```

## Usage

Command line:

```bash
venv/bin/python moe/predict_moe.py "I think sports are great because they keep kids busy after school"
# Windows: venv\Scripts\python moe\predict_moe.py "I think sports are great because they keep kids busy after school"
```

Python, from the project folder:

```python
from moe.predict_moe import predict

print(predict("Paste the text to check here."))
```

Hosted API:

```bash
curl -X POST "https://moe-text-classifier-pravesh12.vercel.app/api/predict" \
  -H "Content-Type: application/json" \
  -d '{"text":"I think sports are great because they keep kids busy after school"}'
```

## Training

You don't need this to run the website. Training installs much larger packages (including PyTorch for the notebooks) and has only been run on the authors' machines.

The training data is not stored in Git. Download the essay corpus from [Kaggle](https://www.kaggle.com/datasets/praveshgedonsharma/ai-vs-human/) and save it as `data/train.csv` and `data/test.csv`; see [`data/README.md`](data/README.md). The HC3 and modern-LLM data are downloaded by the first command below.

```bash
python -m pip install -r moe/requirements-train.txt
PYTHONPATH=. python moe/download_small_text.py
PYTHONPATH=. python moe/train_moe.py
PYTHONPATH=. python moe/calibrate_thresholds.py
```

On Windows, run `set PYTHONPATH=.` (Command Prompt) or `$env:PYTHONPATH="."` (PowerShell) first and leave `PYTHONPATH=.` off each line.

To retrain the single-model baseline, run `./run.sh --train`. Retraining overwrites the files in `models/`.

| File | Installs |
|---|---|
| `requirements.txt` | Website and command line (4 packages) |
| `serving/requirements.txt` | Optional REST API and tests |
| `moe/requirements-train.txt` | Training, evaluation and notebooks |

| Data source | Used for |
|---|---|
| [HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3) | Short, chat and casual text |
| [llm-generated-texts](https://huggingface.co/datasets/artnitolog/llm-generated-texts) | Longer text from modern LLMs |
| [Essay corpus (Kaggle)](https://www.kaggle.com/datasets/praveshgedonsharma/ai-vs-human/) | Essays and truncation augmentation |

## Project structure

```text
AI_generated_text_classification/
│
├── run.sh                    start the website
├── requirements.txt          website (4 packages)
│
├── models/                   trained models
│   ├── *.pkl                 single-model baseline
│   └── moe/
│       ├── expert_short.pkl
│       ├── expert_long.pkl
│       ├── expert_verylong.pkl
│       ├── type_gate.pkl
│       └── thresholds.json
│
├── moe/                      mixture of experts
│   ├── requirements-train.txt  training, notebooks
│   ├── predict_moe.py        make a prediction
│   ├── type_features.py
│   ├── train_moe.py
│   ├── calibrate_thresholds.py
│   └── download_small_text.py
│
├── src/                      shared text code
│   ├── preprocessing.py      do not move
│   ├── stylometrics.py
│   ├── semantic.py
│   └── evaluate.py
│
├── scripts/
│   ├── serve_site.py         local website
│   └── train_baseline.py
│
├── serving/                  optional API and CLI
│   ├── requirements.txt      API packages
│   ├── api.py
│   ├── inference.py
│   ├── predict.py
│   └── example_texts/
│
├── web/                      website (Vercel)
│   ├── index.html
│   ├── about.html
│   ├── style.css
│   ├── brain.js
│   ├── api/predict.py        prediction endpoint
│   ├── figures/
│   ├── src/                  copy for Vercel
│   └── moe/                  copy for Vercel
│
├── notebooks/                experiments 01 to 06
├── results/                  metrics and figures
├── data/                     samples, data notes
└── assets/                   README images
```

**Where to start**

| I want to | Look at |
|---|---|
| Run the website | `run.sh`, `scripts/serve_site.py`, `web/` |
| See how a prediction is made | `moe/predict_moe.py` |
| Change the website | `web/index.html`, `web/brain.js`, `web/style.css` |
| Retrain the models | `moe/train_moe.py`, `moe/calibrate_thresholds.py`, `scripts/train_baseline.py` |
| Check the numbers | `results/` and `notebooks/06_evaluation_ablation_and_comparison.ipynb` |

Keep `src/preprocessing.py` where it is: the saved models refer to it by that path and will not load if it moves.

## Limitations

- Very short text is uncertain. At 25 words accuracy is 86.1% and recall is 0.679.
- New genres and newer models can behave differently from the test data.
- A result is not proof of authorship. Do not use it alone for academic or disciplinary decisions.

## Authors

Pravesh Gedon Sharma and Ankit Rawat, Department of Computer Science and Engineering, NIT Sikkim.

## License

The code is released under the [MIT License](LICENSE). The training datasets keep their own licenses and terms.
