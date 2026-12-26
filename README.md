---
language:
  - id
license: apache-2.0
library_name: transformers
pipeline_tag: text-classification
tags:
  - sentiment-analysis
  - indonesian
  - onnx
  - edge
  - text-classification
---

<h1 align="center">🇮🇩 Indonesian Sentiment Analysis — Edge-Optimized (ONNX)</h1>

<p align="center">
  A fine-tuned IndoBERT-base classifier for Indonesian sentiment, exported to ONNX for fast, lightweight edge deployment.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white">
  <img alt="ONNX" src="https://img.shields.io/badge/ONNX-005DAE?logo=onnx&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-Apache2.0-blue">
  <img alt="Hugging Face" src="https://img.shields.io/badge/🤗%20Hugging%20Face-Model-ffcf4b">
</p>

---

## ✨ Why this model?

- **Fine-tuned, not generic** — trained on 50k Indonesian samples for **81.2% accuracy** and **73.7% macro F1** (vs ~40% for the raw base model).
- **Edge-ready** — exported to ONNX (opset 14) for low-latency inference on constrained hardware.
- **Straightforward** — one-line load from Hugging Face, or run locally with PyTorch / ONNX Runtime.

## 📊 Results

Fine-tuned on `carant-ai/indonesian_sentiment_dataset` (50,000 samples, 3 epochs):

| Metric | Value |
|--------|------:|
| Accuracy | **81.2%** |
| Macro F1 | **73.7%** |
| Weighted F1 | **81.0%** |

**Per-class performance:**

| Label | Precision | Recall | F1-Score | Support |
|-------|---------:|-------:|---------:|--------:|
| negative | 0.79 | 0.76 | 0.77 | 1,929 |
| neutral | 0.55 | 0.53 | 0.54 | 1,817 |
| positive | 0.89 | 0.91 | 0.90 | 6,254 |

## 🧩 Model Details

| Property | Value |
|----------|-------|
| **Architecture** | IndoBERT-base |
| **Framework** | PyTorch → ONNX (opset 14) |
| **Parameters** | ~110M |
| **File Size** | ~498 MB |
| **Languages** | Indonesian (id) |
| **Labels** | negative · neutral · positive |
| **License** | Apache-2.0 |

## 🚀 Quick Start

### Download

```bash
pip install huggingface_hub

# Fine-tuned PyTorch model
huggingface-cli download artha-agastya/indonesian-sentiment-analysis-v1 model.safetensors config.json tokenizer.json --local-dir models/fine-tuned/

# ONNX model for edge deployment
huggingface-cli download artha-agastya/indonesian-sentiment-analysis-v1 sentiment.onnx --local-dir models/edge/
huggingface-cli download artha-agastya/indonesian-sentiment-analysis-v1 tokenizer/tokenizer.json --local-dir models/edge/tokenizer/
huggingface-cli download artha-agastya/indonesian-sentiment-analysis-v1 tokenizer/tokenizer_config.json --local-dir models/edge/tokenizer/
```

### 🐍 PyTorch

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

LABELS = ["negative", "neutral", "positive"]

model = AutoModelForSequenceClassification.from_pretrained(
    "artha-agastya/indonesian-sentiment-analysis-v1"
)
tokenizer = AutoTokenizer.from_pretrained(
    "artha-agastya/indonesian-sentiment-analysis-v1"
)

text = "Produk ini sangat bagus dan berkualitas tinggi!"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
logits = model(**inputs).logits
idx = int(logits.argmax())
print(f"Label: {LABELS[idx]}")
```

### ⚡ ONNX Runtime (edge)

```python
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
import onnxruntime as ort
import torch

LABELS = ["negative", "neutral", "positive"]

model_path = hf_hub_download(
    repo_id="artha-agastya/indonesian-sentiment-analysis-v1",
    filename="sentiment.onnx",
)
tokenizer = AutoTokenizer.from_pretrained(
    "artha-agastya/indonesian-sentiment-analysis-v1",
    subfolder="tokenizer",
)

session = ort.InferenceSession(model_path)
text = "Produk ini sangat bagus dan berkualitas tinggi!"
inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
outputs = session.run(None, {
    "input_ids": inputs["input_ids"].numpy(),
    "attention_mask": inputs["attention_mask"].numpy(),
})
probs = torch.nn.functional.softmax(torch.tensor(outputs[0]), dim=-1)[0]
idx = int(probs.argmax())
print(f"Label: {LABELS[idx]} | Confidence: {probs[idx]:.3f}")
```

### 🏋️ Fine-tune your own

```bash
source /home/artha/miniconda3/bin/activate seg_py311

python scripts/fine_tune.py \
  --hf-dataset carant-ai-indonesian-sentiment \
  --max-samples 50000 \
  --epochs 3 \
  --batch-size 16 \
  --lr 2e-5 \
  --max-length 128 \
  --output-dir ./models/fine-tuned \
  --export-onnx \
  --onnx-path ./models/edge/sentiment.onnx
```

### 🌐 FastAPI inference server

```bash
git clone https://github.com/arthaAgastya/indonesian-sentiment-edge.git
cd indonesian-sentiment-edge
pip install -e ".[inference]"

python -m inference.server --port 8001

curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Pelayanan buruk, tidak akan beli lagi."}'
```

### 🐳 Docker

```bash
docker build -t indonesian-sentiment-edge:latest -f Dockerfile .
docker run -p 8001:8001 indonesian-sentiment-edge:latest
```

## 🏷️ Labels

| ID | Label | Indonesian |
|---:|-------|------------|
| 0 | negative | negatif |
| 1 | neutral | netral |
| 2 | positive | positif |

## 📄 Citation

```bibtex
@misc{agastya2026indonesianedge,
  title={Indonesian Sentiment Analysis for Edge Devices},
  author={Agastya, I Made Artha},
  year={2026},
  url={https://github.com/arthaAgastya/indonesian-sentiment-edge}
}
```

---

<p align="center">
  Built with 🇮🇩 by <a href="https://github.com/arthaAgastya">I Made Artha Agastya</a> · Apache-2.0 License
</p>
