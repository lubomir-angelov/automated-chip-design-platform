---
name: ocr-documents
description: Use for OCR or PDF ingestion, layout parsing, text normalization, persistence, and diagnosis of skipped pages, malformed documents, or partial extraction.
---

1. Preserve the source document identifier and page number through extraction, layout parsing, post-processing, and persistence. Give these stages separate responsibilities within the existing pipeline.
2. Keep the raw OCR output and normalized text explicitly labeled. Preserve reading order, blocks, and available bounding boxes and confidence scores. Flatten layout only for a task that explicitly requests plain text alone.
3. Keep the OCR engine and its configuration visible and reproducible. Handle malformed PDFs explicitly. Distinguish an empty page from a skipped page and an extraction failure.
4. Log safe document/page identifiers, skipped or failed pages, fallback behavior, and partial completion. Report which pages produced results. Protect the underlying document content.
5. Check a small representative fixture through the ordinary entry point. Inspect its page references, layout, and raw/normalized outputs. For changes to failure handling, exercise a malformed or partial input.
