# Tests

Unit tests for the Gradio demo (`app/`) — `app/data.py` (loading predictions,
IG attributions, calibration bands) and `app/panels.py` (result card, stat
tiles, charts). No `code/.env`, model checkpoints, or TensorFlow required —
same as the app itself, everything runs off committed JSON/`.npy` files.

```bash
python3 -m pip install -r app/requirements.txt
python3 -m pytest tests/ -v
```

Run from the repository root. See [`app/README.md`](../app/README.md) for
what each input file supplies.
