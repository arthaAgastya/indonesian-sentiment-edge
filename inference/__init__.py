"""Indonesian sentiment analysis inference (zero-CUDA)."""

from inference.client import SentimentClient
from inference.server import app, main

__version__ = "1.0.0"

__all__ = ["SentimentClient", "app", "main"]
