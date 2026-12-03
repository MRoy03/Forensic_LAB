# models/

This directory holds exported/trained model artifacts. `.gitignore` excludes
all of them by default (they're large binaries), but the ones Render's
**core** service actually needs at runtime are **force-committed** anyway
(`git add -f`) -- Render rebuilds this image from a fresh `git clone` on
every deploy, so anything not actually in git silently disappears on the
next push, with no error (each second-opinion/RAG model is optional and
skipped quietly if its file is missing -- see
`services/detection/ensemble.py`/`services/explainability/rag.py`). This
bit the project for real once: Organika/detectra-v1/RAG had been placed in
the Render container some other way, and an unrelated deploy silently wiped
them out.

## Expected files

| File | Produced by | Used by | Committed? |
|---|---|---|---|
| `image_model.onnx` | `services/detection/export_onnx.py` (training checkpoint, or random weights if none yet) | The live app (`services/detection/loader.py`), via ONNX Runtime | Yes (force-added) |
| `image_model.pth` | `notebooks/01_stage1_train_image_datasets.ipynb` / Stage 3b retrain | `export_onnx.py` (training-side only) | No |
| `ensemble/detectra_v1.onnx` | Downloaded from `TensorFold/detectra-v1`'s model card | `services/detection/ensemble.py` (always-on second opinion) | Yes (force-added) |
| `ensemble/organika_sdxl_detector.onnx` | `scripts/convert_organika_to_onnx.py` + `scripts/quantize_organika.py` | `services/detection/ensemble.py` (opt-in second opinion) | Yes (force-added) |
| `rag/minilm.onnx` + `rag/model.onnx_data` | Downloaded from `onnx-community/all-MiniLM-L6-v2-ONNX` | `services/explainability/rag.py` | Yes (force-added) |
| `audio/wav2vec2_deepfake.onnx` | `scripts/quantize_audio_model.py` | `services/audio/loader.py` | No -- served from the Oracle VM instead, a persistent machine the user builds/runs on manually (see `DEPLOYMENT.md`), not rebuilt from git on every push the way Render is |
| `video_model.pth` / `video_model.onnx` | Stage 2-3 notebooks | Reserved for a dedicated video-specific checkpoint; the current scaffold reuses `image_model.onnx` for per-frame video inference | No |

`*_fp32.onnx` backups (pre-quantization originals, kept locally for
reference) are never committed and never read by serving code.

Note: `image_model.onnx` may be paired with an `image_model.onnx.data`
file (PyTorch's ONNX exporter stores weights externally by default on some
versions). Keep both files together -- `onnxruntime` loads the `.data` file
automatically by reference from the `.onnx` file.

## Getting started without any trained weights

The app ships with `image_model.onnx` already exported from a
**randomly-initialized** `ForensicMultiHeadNet` (see `services/detection/model.py`),
so `/predict/image`, `/predict/video`, and the Streamlit UI all work
out of the box. Predictions will be low-quality/noisy until real weights are
trained -- that's expected, not a bug.

## Dropping in trained weights later

After training in Colab/Kaggle (see `notebooks/`), copy the resulting
`.onnx` file over the matching path above (or update the path in
`config/settings.yaml`). No serving code changes are required -- the ONNX
Runtime session is loaded by path alone.
