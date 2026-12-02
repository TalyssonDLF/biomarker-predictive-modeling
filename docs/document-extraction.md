# Controlled document extraction protocol

Two locally generated artificial PDFs share a known four-row fixed template. One has embedded text; the other is rasterized into an image-only PDF. PyMuPDF extracts embedded text or renders the scan at 3x scale. Tesseract runs locally with English data, a bounded subprocess timeout and TSV output; word boxes are converted to PDF points and grouped by line. OCR minimum word confidence is descriptive only.

Rows must fit their expected template bands and exact grammar: LOINC | value | UCUM unit | lower bound | upper bound. Numeric fields must be nonnegative decimal representations; unsupported concepts, units and invalid intervals are rejected. Exact decimal comparison with known artificial fixture values is required. No automatic repair, guessed values or diagnosis. All rows must pass before normalization. The UI acknowledgment only reveals a verified preview and is not an audited approval; direct read-only API access is intentionally possible.

The public repository contains no clinical files. The API never accepts uploads; fixture data are generated at startup and served locally. This is not a robust parser for arbitrary labs, handwritten notes or images. The four fixture rows do not establish OCR accuracy. Future work requires labeled diverse templates, page segmentation, independently reviewed field-level accuracy, audit and correction workflow, PHI minimization, security review and institutional authorization before any clinical document processing.

## Reproduction
Install the demo extra and Tesseract (English language data) on PATH, or use the provided Dockerfile. Run pytest and the local dashboard. Missing OCR software or OCR mismatches produce explicit blocked status rather than a normalized result.
