# Roadmap del MVP

**Prioridad P0.** Estimación total de 20 horas. Consulta la [arquitectura propuesta](architecture.md).

## Phase 0 — Project infrastructure

Esfuerzo estimado de la fase — 2 h

- [X] Crear repositorio GitHub.
- [ ] Configurar Python, UV, PyTorch y CUDA.
- [ ] Definir interfaces comunes para los modelos.
- [ ] Definir estructuras de entrada y salida.
- [ ] Preparar configuración, logging y tests básicos.

## Phase 1 — Open-vocabulary object detection

Esfuerzo estimado de la fase — 3 h

- [ ] Integrar Grounding DINO.
- [ ] Implementar detección mediante prompts de texto.
- [ ] Soportar múltiples categorías simultáneamente.
- [ ] Configurar thresholds y filtrado de detecciones.
- [ ] Visualizar bounding boxes y confidence scores.

## Phase 2 — Zero-shot instance segmentation

Esfuerzo estimado de la fase — 2 h

- [ ] Integrar SAM 2.
- [ ] Conectar bounding boxes del detector con el segmentador.
- [ ] Generar máscaras por instancia.
- [ ] Implementar visualización y extracción de objetos.

## Phase 3 — Visual embeddings and retrieval

Esfuerzo estimado de la fase — 3 h

- [ ] Integrar CLIP y, si el tiempo lo permite, DINOv2.
- [ ] Implementar zero-shot image classification con CLIP.
- [ ] Extraer embeddings de imágenes y objetos.
- [ ] Implementar búsqueda texto-imagen e imagen-imagen.
- [ ] Implementar clasificación few-shot básica mediante prototipos.

## Phase 4 — Automatic annotation

Esfuerzo estimado de la fase — 2 h

- [ ] Implementar procesamiento de datasets completos.
- [ ] Generar anotaciones automáticamente mediante prompts.
- [ ] Exportar anotaciones en formato COCO.
- [ ] Permitir filtrado de predicciones por confianza.

## Phase 5 — Evaluation and benchmarking

Esfuerzo estimado de la fase — 3 h

- [ ] Seleccionar un subconjunto de un dataset público.
- [ ] Evaluar detección mediante precision, recall y mAP.
- [ ] Evaluar segmentación mediante IoU y Dice.
- [ ] Evaluar clasificación y retrieval.
- [ ] Medir latencia y consumo de VRAM.
- [ ] Documentar failure cases.

## Phase 6 — Interactive demo

Esfuerzo estimado de la fase — 3 h

- [ ] Crear interfaz con Gradio.
- [ ] Permitir cargar imágenes e introducir prompts.
- [ ] Visualizar detecciones y segmentaciones.
- [ ] Mostrar resultados de búsqueda semántica.
- [ ] Permitir descargar predicciones.

## Phase 7 — Portfolio release

Esfuerzo estimado de la fase — 2 h

- [ ] Escribir README en inglés.
- [ ] Documentar arquitectura y resultados.
- [ ] Preparar ejemplos reproducibles.
- [ ] Grabar vídeo demostrativo de 60-90 segundos.
- [ ] Publicar repositorio.

## Criterios de finalización

- Detección de objetos mediante texto.
- Segmentación automática de las detecciones.
- Clasificación zero-shot.
- Búsqueda semántica y visual.
- Autoetiquetado de datasets.
- Benchmark cuantitativo reproducible.
- Demo interactiva funcional.
- Repositorio público documentado en inglés.
