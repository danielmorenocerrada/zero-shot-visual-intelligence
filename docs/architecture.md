# Proposed Architecture

Zero-Shot Visual Intelligence brings together detection, segmentation, classification, and visual search capabilities based on text or reference images, depending on the task.

## Design principles

- Models are interchangeable through common interfaces and shared input and output structures. Grounding DINO, SAM 2, and CLIP are the proposed initial integrations. DINOv2 is optional.
- Modules can be used independently. For example, callers can run segmentation with bounding boxes they provide.
- Pipelines combine modules into end-to-end workflows. In the detection and segmentation workflow, the detector receives a text prompt and the segmenter uses the detected boxes to produce instance masks.

## Modules

| Module | Planned responsibility |
| --- | --- |
| core | Common interfaces and input and output structures. |
| detection | Text-prompted object detection with Grounding DINO. |
| segmentation | Instance masks from bounding boxes with SAM 2. |
| classification | Zero-shot classification with CLIP and prototype-based few-shot classification. |
| embeddings | Extraction of image and object representations. |
| retrieval | Text-to-image and image-to-image retrieval. |
| annotation | Dataset labeling and COCO export. |
| pipelines | Composition of modules into end-to-end workflows. |

## Target repository structure

```
zero-shot-visual-intelligence/
├── src/
│   └── visual_intelligence/
│       ├── core/
│       ├── detection/
│       ├── segmentation/
│       ├── classification/
│       ├── embeddings/
│       ├── retrieval/
│       ├── annotation/
│       └── pipelines/
├── evaluation/
├── configs/
├── examples/
├── tests/
├── demo/
├── docs/
│   ├── architecture.md
│   └── roadmap.md
├── pyproject.toml
├── README.md
└── LICENSE
```
