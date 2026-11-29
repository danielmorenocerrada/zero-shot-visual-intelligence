# MVP Roadmap

**Priority P0.** Estimated total effort is 20 hours. See the [proposed architecture](architecture.md).

## Phase 0 — Project infrastructure

Estimated effort — 2 h

- [X] Create the GitHub repository.
- [X] Configure Python, uv, PyTorch, and CUDA.
- [ ] Define common model interfaces.
- [ ] Define input and output structures.
- [ ] Set up configuration, logging, and basic tests.

## Phase 1 — Open-vocabulary object detection

Estimated effort — 3 h

- [ ] Integrate Grounding DINO.
- [ ] Implement detection using text prompts.
- [ ] Support multiple categories in a single pass.
- [ ] Configure thresholds and detection filtering.
- [ ] Visualize bounding boxes and confidence scores.

## Phase 2 — Zero-shot instance segmentation

Estimated effort — 2 h

- [ ] Integrate SAM 2.
- [ ] Pass the detector's bounding boxes to the segmenter.
- [ ] Generate instance masks.
- [ ] Implement visualization and object extraction.

## Phase 3 — Visual embeddings and retrieval

Estimated effort — 3 h

- [ ] Integrate CLIP and, time permitting, DINOv2.
- [ ] Implement zero-shot image classification with CLIP.
- [ ] Extract image and object embeddings.
- [ ] Implement text-to-image and image-to-image retrieval.
- [ ] Implement basic prototype-based few-shot classification.

## Phase 4 — Automatic annotation

Estimated effort — 2 h

- [ ] Implement processing for entire datasets.
- [ ] Generate annotations automatically from prompts.
- [ ] Export annotations in COCO format.
- [ ] Support filtering predictions by confidence.

## Phase 5 — Evaluation and benchmarking

Estimated effort — 3 h

- [ ] Select a subset of a public dataset.
- [ ] Evaluate detection using precision, recall, and mAP.
- [ ] Evaluate segmentation using IoU and Dice.
- [ ] Evaluate classification and retrieval.
- [ ] Measure latency and VRAM usage.
- [ ] Document failure cases.

## Phase 6 — Interactive demo

Estimated effort — 3 h

- [ ] Build an interface with Gradio.
- [ ] Support image uploads and text prompts.
- [ ] Visualize detections and segmentation masks.
- [ ] Display semantic search results.
- [ ] Allow users to download predictions.

## Phase 7 — Portfolio release

Estimated effort — 2 h

- [ ] Write the README in English.
- [ ] Document the architecture and results.
- [ ] Prepare reproducible examples.
- [ ] Record a 60–90 second demo video.
- [ ] Publish the repository.

## Completion criteria

- Text-prompted object detection.
- Automatic segmentation of detected objects.
- Zero-shot classification.
- Semantic and visual search.
- Automatic dataset labeling.
- Reproducible quantitative benchmark.
- Working interactive demo.
- Public repository with English documentation.
