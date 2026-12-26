---
language:
- id
tags:
- sentiment-analysis
- indonesian
- onnx
- edge
- text-classification
license: apache-2.0
pipeline_tag: text-classification
metrics:
- f1
- accuracy
model-index:
- name: indonesian-sentiment-edge
  results:
  - task:
      type: text-classification
      name: Sentiment Analysis
    dataset:
      name: carant-ai/indonesian_sentiment_dataset
      type: hf-datasets
    metrics:
    - type: f1
      value: 0.737
      name: Macro F1
    - type: accuracy
      value: 0.812
      name: Accuracy
---

# Indonesian Sentiment Analysis — Edge-Optimized (ONNX)

A fine-tuned Indonesian sentiment classifier exported to ONNX for edge deployment. Built on IndoBERT-base.

## Model Details

| Property | Value |
|----------|-------|
| **Architecture** | IndoBERT-base |
| **Framework** | PyTorch → ONNX (opset 14) |
| **Parameters** | ~110M |
| **File Size** | ~498 MB |
| **Languages** | Indonesian (id) |
| **Labels** | positive, negative, neutral |
| **License** | Apache-2.0 |
| **Fine-tuned Dataset** | carant-ai/indonesian_sentiment_dataset (50k samples) |

## Training Results

Fine-tuned on 50,000 Indonesian sentiment samples for 3 epochs:

| Metric | Value |
|--------|-------|
| Accuracy | **81.2%** |
| Macro F1 | **73.7%** |
| Weighted F1 | **81.0%** |

Per-class performance:
| Label | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| negative | 0.79 | 0.76 | 0.77 | 1,929 |
| neutral | 0.55 | 0.53 | 0.54 | 1,817 |
| positive | 0.89 | 0.91 | 0.90 | 6,254 |

## Usage

### Download model files

```bash
pip install huggingface_hub

# Fine-tuned PyTorch model (from HuggingFace)
huggingface-cli download artha-agastya/indonesian-sentiment-analysis-v1 model.safetensors --local-dir models/fine-tuned/
huggingface-cli download artha-agastya/indonesian-sentiment-analysis-v1 config.json --local-dir models/fine-tuned/
huggingface-cli download artha-agastya/indonesian-sentiment-analysis-v1 tokenizer.json --local-dir models/fine-tuned/

# ONNX model for edge deployment
huggingface-cli download artha-agastya/indonesian-sentiment-analysis-v1 sentiment.onnx --local-dir models/edge/
huggingface-cli download artha-agastya/indonesian-sentiment-analysis-v1 tokenizer/tokenizer.json --local-dir models/edge/tokenizer/
huggingface-cli download artha-agastya/indonesian-sentiment-analysis-v1 tokenizer/tokenizer_config.json --local-dir models/edge/tokenizer/
```

### Python (PyTorch)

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
outputs = model(**inputs)
idx = int(outputs.logits.argmax())
print(f"Label: {LABELS[idx]}")
```

### Python (ONNX Runtime)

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
    subfolder="tokenizer"
)

session = ort.InferenceSession(model_path)

text = "Produk ini sangat bagus dan berkualitas tinggi!"
inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
outputs = session.run(None, {
    "input_ids": inputs["input_ids"].numpy(),
    "attention_mask": inputs["attention_mask"].numpy()
})
probs = torch.nn.functional.softmax(torch.tensor(outputs[0]), dim=-1)[0]
idx = int(probs.argmax())

print(f"Label: {LABELS[idx]} | Confidence: {probs[idx]:.3f}")
```

### Fine-tune your own model

```bash
cd /home/artha/sample_indonesian_sentiment_edge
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

### FastAPI Inference Server

```bash
git clone https://github.com/arthaAgastya/indonesian-sentiment-edge.git
cd indonesian-sentiment-edge
pip install -e ".[inference]"

# Download model files
pip install huggingface_hub
huggingface-cli download artha-agastya/indonesian-sentiment-analysis-v1 sentiment.onnx --local-dir models/edge/
huggingface-cli download artha-agastya/indonesian-sentiment-analysis-v1 tokenizer/tokenizer.json --local-dir models/edge/tokenizer/
huggingface-cli download artha-agastya/indonesian-sentiment-analysis-v1 tokenizer/tokenizer_config.json --local-dir models/edge/tokenizer/

# Start server
python -m inference.server --port 8001

# Test
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Pelayanan buruk, tidak akan beli lagi."}'
```

### Docker

```bash
docker build -t indonesian-sentiment-edge:latest -f Dockerfile .
docker run -p 8001:8001 indonesian-sentiment-edge:latest
```

## Labels

| ID | Label | Indonesian |
|----|-------|------------|
| 0 | negative | negatif |
| 1 | neutral | netral |
| 2 | positive | positif |

## Citation

```bibtex
@misc{agastya2026indonesianedge,
  title={Indonesian Sentiment Analysis for Edge Devices},
  author={Agastya, I Made Artha},
  year={2026},
  url={https://github.com/arthaAgastya/indonesian-sentiment-edge}
}
```
