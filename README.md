# NDLOCR-Lite v2 FP16-storage ONNX models

This repository distributes a size-reduced conversion of the four core NDLOCR-Lite v2.0 ONNX models. Float32 weight initializers are stored as float16 and explicitly cast back to float32 before use, so inference still runs as float32 rather than as an fp16 model.

- Original total: 157,416,207 bytes
- Converted total: 82,935,797 bytes
- Reduction: 47.3%
- Conversion script: [`tools/fp16_store_convert.py`](tools/fp16_store_convert.py)
- Validation summary: [`VALIDATION.md`](VALIDATION.md)

These are derived model artifacts. Use the pinned SHA-256 values below and treat this repository as a distribution mirror, not as the OCR upstream.

## Models

| Purpose | File | SHA-256 |
| --- | --- | --- |
| Layout detection | `models/deim-s-1024x1024-261124.onnx` | `d0e9209dc19e4ae907d2cbc0326bb1687ce5e1e8f41f1c69f449cf05d17c598d` |
| Recognition, 30 chars | `models/parseq-ndl-24x256-30-tiny-499epoch-261124.onnx` | `117633bc8b159c682823b6197cd9947ae63a290dd6542ffa52bdf0b66c7340ff` |
| Recognition, 50 chars | `models/parseq-ndl-24x384-50-tiny-278epoch-261124.onnx` | `8cb9e97f0aff052510faf78e430ed83df374887706ef1cce4df36200fd6c557d` |
| Recognition, 100 chars | `models/parseq-ndl-24x768-100-tiny-153epoch-261124.onnx` | `8cdf77503456019376f62d50326c4cc1d8e9c050c40fa53c2f3a494aca74bc3d` |

## Reproduction

Tested with Python 3.13, `onnx==1.23.2`, `onnxruntime==1.32.0`, and NumPy. Place the original v2 ONNX files in one directory, then run:

```sh
python3 tools/fp16_store_convert.py /path/to/original-models /path/to/fp16-models
```

The conversion was byte-reproducible in the validation environment. The original model SHA-256 values are the NDLOCR-Lite v2.0 values published in upstream `model_download.py`.

## Attribution and licenses

- Original models and OCR pipeline: National Diet Library, [NDLOCR-Lite](https://github.com/ndl-lab/ndlocr-lite), licensed [CC BY 4.0](licenses/LICENSE-ndlocr-lite.txt).
- Browser pipeline used for validation: [yuta1984/ndlocrlite-web](https://github.com/yuta1984/ndlocrlite-web), CC BY 4.0.
- The layout model uses a backbone distilled from DINOv3. Redistribution includes the [DINOv3 license](licenses/LICENSE-dinov3.md), which also applies to derivatives.

Change made here: float32 model weights were converted to float16 storage with explicit float32 casts; OCR code, charset, and model architecture were otherwise unchanged.
