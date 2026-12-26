"""watch-log: find a video you watched from a fragment of what it said, in any language."""
import os

# ONNX Runtime, under the embedding model and the speech-to-text, reports its use to Microsoft unless this is set before it
# loads.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

__version__ = "0.1.0"
