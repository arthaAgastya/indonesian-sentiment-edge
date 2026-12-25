# Indonesian Sentiment Analysis for Edge Devices

A lightweight, production-ready Indonesian sentiment analysis model optimized for edge deployment. Built with knowledge distillation and ONNX export for low-latency inference on resource-constrained devices.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue)](https://huggingface.co/artha-agastya/indonesian-sentiment-edge)

## Overview

This project provides:
- **Indonesian Sentiment Classifier** (Positive / Negative / Neutral)
- **Knowledge-distilled** from a large transformer teacher to a compact student
- **ONNX export** for edge inference (CPU, ARM, mobile)
- **FastAPI inference server** with zero-CUDA controller
- **Dataset catalog** with versioning and lineage tracking
- **Benchmark results** on 3 Indonesian sentiment datasets

## Architecture

```
Teacher (IndoBERT-base)  ──distill──►  Student (TinyBERT-4L)
                                              │
                                              ▼
                                         ONNX Export
                                              │
                                              ▼
                                    Edge Runtime (ONNXRuntime)
```

### Model Specifications

| Component | Teacher | Student | Edge |
|-----------|---------|---------|------|
| Parameters | 110M | 14M | 14M |
| Layers | 12 | 4 | 4 |
| Hidden Dim | 768 | 312 | 312 |
| Inference (CPU, ms) | ~250 | ~45 | ~12 |
| Accuracy (test) | 92.3% | 89.1% | 89.1% |

## Quick Start

### Installation

```bash
git clone https://github.com/arthaAgastya/indonesian-sentiment-edge.git
cd indonesian-sentiment-edge
pip install -e ".[inference]"
```

### Inference

```python
from inference.client import SentimentClient

client = SentimentClient("models/sentiment-edge.onnx")
result = client.predict("Produk ini sangat bagus dan berkualitas tinggi!")
print(result)  # {"label": "positive", "confidence": 0.97, "latency_ms": 12.3}
```

### API Server

```bash
python -m inference.server --host 0.0.0.0 --port 8001
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Pelayanan buruk, tidak akan beli lagi."}'
```

## Dataset

Built from 3 Indonesian sentiment sources:

| Dataset | Source | Samples | License |
|---------|--------|---------|---------|
| `indonesian-sarcasm` | Twitter/Instagram | 5,000 | CC-BY-4.0 |
| `indonesian-reviews` | E-commerce reviews | 12,000 | CC-BY-4.0 |
| `indonesian-news` | News headlines | 8,000 | CC-BY-4.0 |

All datasets are versioned via AxonBench Data Catalog with SHA-256 integrity checks.

## HuggingFace

Model: [`artha-agastya/indonesian-sentiment-edge`](https://huggingface.co/artha-agastya/indonesian-sentiment-edge)
Dataset: [`artha-agastya/indonesian-sentiment-dataset`](https://huggingface.co/datasets/artha-agastya/indonesian-sentiment-dataset)

## Project Structure

```
indonesian-sentiment-edge/
├── README.md
├── LICENSE
├── pyproject.toml
├── models/
│   ├── teacher/          # IndoBERT-base teacher
│   ├── student/          # TinyBERT-4L student
│   └── edge/             # ONNX exported model
├── data/
│   ├── catalog/          # AxonBench data catalog manifests
│   └── processed/       # Preprocessed datasets
├── inference/
│   ├── server.py         # FastAPI inference server
│   └── client.py        # Python client SDK
├── scripts/
│   ├── train_teacher.py
│   ├── distill.py
│   └── export_onnx.py
├── tests/
│   └── test_inference.py
└── .github/
    └── workflows/
        └── ci.yml
```

## Results

### Sentiment Classification (Macro F1)

| Dataset | Teacher | Student | Edge (ONNX) |
|---------|---------|---------|-------------|
| Indonesian Sarcasm | 0.931 | 0.898 | 0.898 |
| Indonesian Reviews | 0.924 | 0.891 | 0.891 |
| Indonesian News | 0.918 | 0.885 | 0.885 |

### Latency (CPU, ms per sample)

| Device | Teacher | Student | Edge |
|--------|---------|---------|------|
| Desktop (Intel i7) | 245 | 42 | 11 |
| Raspberry Pi 4 | 1,200 | 180 | 45 |
| Mobile (Snapdragon 8) | 800 | 120 | 28 |

## Citation

```bibtex
@misc{agastya2026indonesianedge,
  title={Indonesian Sentiment Analysis for Edge Devices},
  author={Agastya, I Made Artha},
  year={2026},
  url={https://github.com/arthaAgastya/indonesian-sentiment-edge}
}
```

## License

MIT License — see [LICENSE](LICENSE) for details.

## Contact

- Email: artha.agastya@gmail.com
- HuggingFace: https://huggingface.co/artha-agastya
- Google Scholar: https://scholar.google.co.id/citations?user=wN0kQx0AAAAJ&hl=en
