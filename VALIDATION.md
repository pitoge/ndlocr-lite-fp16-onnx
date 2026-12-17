# Validation summary

Validation date: 2026-12-17

Runtime under test: `onnxruntime-web/wasm` 1.31.1 through the `yuta1984/ndlocrlite-web` Node/Vitest integration harness, single WASM thread. The compared models differed only in weight storage: upstream FP32 versus the FP16-storage files in this repository.

## Result

The FP16-storage conversion passed the available accuracy gate: no tested fixture regressed versus FP32. Some differences were neutral or favorable because weight rounding can shift borderline predictions in either direction. This is evidence for the tested fixtures, not a mathematical guarantee for every possible page.

### Upstream reference-image comparison

`bagF1` is the harness's reading-order-insensitive bag-of-characters F1 score; higher is better. `CER` is order-sensitive character error rate; lower is better. The table-heavy image has high CER in both variants mostly because line ordering differs from the upstream reference, so F1 is the meaningful comparison there.

| Fixture | FP32 CER | FP16-storage CER | FP32 bagF1 | FP16-storage bagF1 |
| --- | ---: | ---: | ---: | ---: |
| `kumonoito.png` | 0.0037 | 0.0037 | 0.9981 | 0.9981 |
| `digidepo_2531162_0024.jpg` | 0.0021 | 0.0021 | 0.9979 | 0.9979 |
| `digidepo_3048008_0025.jpg` | 0.5298 | 0.5292 | 0.9981 | 0.9987 |
| `digidepo_11048278_po_geppo1803_00021.jpg` | 0.0019 | 0.0019 | 1.0000 | 1.0000 |
| `tategaki2026-04-24-094138.png` | 0.0127 | 0.0000 | 0.9873 | 1.0000 |
| `yokogaki2026-04-24-103617.png` | 0.0000 | 0.0000 | 1.0000 | 1.0000 |
| Average bagF1 | — | — | 0.9969 | 0.9991 |

### Bookhopper scanned Kindle sample pages

Three publicly readable sample pages captured through Bookhopper were compared against manual transcription:

| Page crop | Result |
| --- | --- |
| Copyright/novel line using `recognition100` | FP32 and FP16-storage both had 4 character errors in an 86-character reference; errors differed but CER was equal |
| Short title/free-sample line using `recognition30` | outputs identical and correct |
| Ten-line table of contents using `recognition30` | outputs identical and correct |

### Rejected public INT8 artifact

The separately published PlaMo INT8/FP16 hybrid artifacts were also evaluated as a reference point. They were not adopted because the quantized layout model degraded Bookhopper fixture text, and quantized recognition produced a severe numeric hallucination (`02` became a long zero run) in the dense table fixture. Their full-pipeline average bagF1 was 0.9803 versus 0.9969 for FP32, with especially large regressions on the small synthetic vertical/horizontal fixtures. A follow-up mixed run used the INT8 layout artifact with the FP16-storage recognition models from this repository and still regressed to average bagF1 0.9805 (`tategaki` 0.9560, `yokogaki` 0.9606, dense table 0.9743), so the layout artifact alone is also outside Bookhopper's accuracy gate.

## Speed and memory notes

FP16-storage conversion is primarily a download/cache-size optimization. In the Node harness, per-image runtime remained in the same several-second range as FP32; it should not be presented as a speed optimization. IndexedDB/cache and network download size are reduced by 47.3%.

A real-Chrome Bookhopper check on 2026-12-17 used a clean public Kindle sample copyright crop and a fresh dedicated browser profile. Both variants produced the same manually correct text. Only the layout and 50-character recognition models were needed because Bookhopper safely split the long clean digital line at a whitespace valley. The memory rows below are warm-cache measurements so network download buffering did not distort them:

| Variant | Model bytes if downloaded | Renderer RSS increase at peak | Elapsed |
| --- | ---: | ---: | ---: |
| FP32 | 78,089,518 | about 416 MB | 11.3 s |
| FP16-storage | 40,806,756 | about 381 MB | 10.0 s |

This is a single directional measurement, not a benchmark. It confirms the expected limitation: because the casts produce float32 tensors for inference, RAM reduction is much smaller than the 48% download reduction for the same two models. Closing the ONNX sessions alone did not return the WASM high-water memory to the renderer process during the measurement. Bookhopper therefore now isolates the recogniser in a dedicated Web Worker and terminates that worker after OCR. In a same-day Chrome check with a crop fixture, extension-renderer RSS rose from 172 MB to a 564 MB peak during OCR, then fell to 206 MB five seconds after close and 197 MB after thirty seconds. `enableCpuMemArena` and `enableMemPattern` did not materially reduce the peak in the same harness.

## Rejected alternatives and limitations

- The public INT8 layout artifact is not safe enough for Bookhopper's narrow vertical crops under the tested harness.
- FP16 rounding can change borderline OCR predictions. The available regression fixtures did not regress, but a larger and more diverse corpus would be needed before claiming universal equivalence.
- The conversion does not remove the need for the 100-character recognition model because long lines without a safe whitespace split may still need it.
