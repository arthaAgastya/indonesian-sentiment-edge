---
language:
- id
tags:
- sentiment-analysis
- indonesian
- onnx
- edge
- distillation
- text-classification
license: mit
pipeline_tag: text-classification
datasets:
- artha-agastya/indonesian-sentiment-dataset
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
      name: Indonesian Sentiment Dataset
      type: artha-agastya/indonesian-sentiment-dataset
    metrics:
    - type: f1
      value: 0.891
      name: Macro F1
    - type: accuracy
      value: 0.895
      name: Accuracy
---

# Indonesian Sentiment Analysis — Edge-Optimized

A compact, distilled Indonesian sentiment classifier optimized for edge deployment.

## Model Details

| Property | Value |
|----------|-------|
| **Architecture** | TinyBERT-4L (4 layers, 312 hidden dim) |
| **Parameters** | 14M |
| **Teacher** | IndoBERT-base (110M params) |
| **Training** | Knowledge distillation + fine-tuning |
| **Languages** | Indonesian (id) |
| **Labels** | positive, negative, neutral |

## Usage

### Python (ONNX)

```python
import onnxruntime as ort
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("artha-agastya/indonesian-sentiment-edge")
session = ort.InferenceSession("model.onnx")

text = "Produk ini sangat bagus dan berkualitas tinggi!"
inputs = tokenizer(text, return_tensors="np", padding=True, truncation=True, max_length=128)
outputs = session.run(None, {k: v for k, v in inputs.items()})
label = ["negative", "neutral", "positive"][outputs[0].argmax()]
print(label)  # positive
```

### FastAPI

```bash
pip install fastapi uvicorn onnxruntime transformers
python -m inference.server
```

## Evaluation

| Dataset | Macro F1 | Accuracy |
|---------|----------|----------|
| Indonesian Sarcasm | 0.898 | 0.902 |
| Indonesian Reviews | 0.891 | 0.895 |
| Indonesian News | 0.885 | 0.890 |

## Limitations

- Trained primarily on social media and e-commerce text
- May not generalize well to formal/academic Indonesian
- Sarcasm detection is challenging; performance drops on heavily sarcastic text
- Edge model trades 3% accuracy for 20x speedup vs teacher

## Citation

```bibtex
@misc{agastya2026indonesianedge,
  title={Indonesian Sentiment Analysis for Edge Devices},
  author={Agastya, I Made Artha},
  year={2026},
  url={https://github.com/arthaAgastya/indonesian-sentiment-edge}
}
```
