# Human vs AI Text Classifier

A length-gated Mixture-of-Experts model that tells human-written text from AI-generated text, including short inputs.

[Website](https://moe-text-classifier-pravesh12.vercel.app/) · [API](https://moe-text-classifier-pravesh12.vercel.app) · [Quickstart](#quickstart) · [Contributing](CONTRIBUTING.md)

![Web interface showing a classification result](assets/live-inference.png)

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

Requires Python 3.10 or later. Trained models are included.

```bash
git clone https://github.com/pravesh34/AI_generated_text_classification.git
cd AI_generated_text_classification
./run.sh --install
```

Later runs only need `./run.sh`.

| Service | Address |
|---|---|
| Website | http://localhost:8000 |
| REST API docs | http://localhost:8001/docs |
| Streamlit app | http://localhost:8501 |

Run `./run.sh --help` for options. Stop everything with:

```bash
pkill -f 'serve_site.py|serving/api.py|streamlit run app/app.py'
```

## Usage

Command line:

```bash
PYTHONPATH=. python3 moe/predict_moe.py "I think sports are great because they keep kids busy after school"
```

Python:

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

The training data is not stored in Git. See [`data/README.md`](data/README.md) for the essay corpus.

```bash
pip install -r requirements.txt huggingface_hub pyarrow
PYTHONPATH=. python3 moe/download_small_text.py
PYTHONPATH=. python3 moe/train_moe.py
PYTHONPATH=. python3 moe/calibrate_thresholds.py
```

To retrain the single-model baseline, run `./run.sh --train`.

| Data source | Used for |
|---|---|
| [HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3) | Short, chat and casual text |
| [llm-generated-texts](https://huggingface.co/datasets/artnitolog/llm-generated-texts) | Longer text from modern LLMs |
| Local essay corpus | Essays and truncation augmentation |

## Project structure

```text
app/         Streamlit app
moe/         Mixture-of-experts training and prediction
src/         Preprocessing and text features
serving/     Inference engine, REST API, CLI, example texts
scripts/     Baseline training and local website server
models/      Trained models
notebooks/   Exploration and experiments
results/     Metrics and figures
web/         Website and serverless API (Vercel)
assets/      README images
data/        Samples and data notes
run.sh       Start everything locally
```

## Limitations

- Very short text is uncertain. At 25 words accuracy is 86.1% and recall is 0.679.
- New genres and newer models can behave differently from the test data.
- A result is not proof of authorship. Do not use it alone for academic or disciplinary decisions.

## Authors

Pravesh Gedon Sharma and Ankit Rawat, Department of Computer Science and Engineering, NIT Sikkim.
