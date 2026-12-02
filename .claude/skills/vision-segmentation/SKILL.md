---
name: vision-segmentation
description: Use for computer vision, detection, image segmentation, SAM or MapSAM prompts, tile-based train/evaluation splits, prediction artifacts, and qualitative overlays.
---

1. Trace image loading, preprocessing, inference, post-processing, evaluation, and export as distinct stages. Keep their inputs and outputs explicit. Use the existing modules or functions.
2. Keep masks, boxes, labels, prompts, and available confidence scores linked to source identifiers. For tiled images retain the parent image or map-sheet ID. Assign related tiles to a split by parent group before sampling. Check that no parent group crosses train and evaluation for the claimed evaluation unit.
3. Record the model variant and checkpoint, prompt type and source, and post-processing thresholds for SAM/MapSAM or similar workflows. Label zero-shot, prompted, and few-shot conditions separately. Record the conditions explicitly when two labels both apply to a run.
4. Use deterministic sampling, naming, and processing where practical. Retain quantitative results and representative qualitative overlays keyed to the same source IDs so a reviewer can trace an error to an input and evaluation condition.
5. Verify an affected path with a small fixture or authorized sample. The shared approval rule applies to expensive training and full-dataset processing.
