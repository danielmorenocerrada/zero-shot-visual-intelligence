# Arquitectura propuesta

Zero-Shot Visual Intelligence reúne capacidades de detección, segmentación, clasificación y búsqueda visual a partir de texto o imágenes de referencia, según la tarea.

## Principios de diseño

- Los modelos son intercambiables mediante interfaces comunes y estructuras de entrada y salida compartidas. Grounding DINO, SAM 2 y CLIP son las integraciones iniciales propuestas. DINOv2 es opcional.
- Los módulos se pueden usar de forma independiente. Por ejemplo, la segmentación se puede ejecutar con cajas proporcionadas por el consumidor del módulo.
- Los pipelines componen los módulos para flujos completos. En el flujo de detección y segmentación, el detector recibe un prompt de texto y el segmentador usa las cajas detectadas para producir máscaras por instancia.

## Módulos

| Módulo | Responsabilidad prevista |
| --- | --- |
| core | Interfaces comunes y estructuras de entrada y salida. |
| detection | Detección de objetos por texto con Grounding DINO. |
| segmentation | Máscaras por instancia a partir de cajas con SAM 2. |
| classification | Clasificación zero-shot con CLIP y clasificación few-shot mediante prototipos. |
| embeddings | Extracción de representaciones de imágenes y objetos. |
| retrieval | Búsqueda texto-imagen e imagen-imagen. |
| annotation | Etiquetado de datasets y exportación a COCO. |
| pipelines | Composición de módulos para flujos de trabajo completos. |

## Estructura objetivo del repositorio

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
