# Synthetic dataset interchange (v0.3.0)

One JSON object per line, UTF-8. Exact fields only. Example:

```json
{"patient_id":"synthetic-1","panel_id":"synthetic-p1","collected_at":"2025-01-01T08:00:00+00:00","available_at":"2025-01-01T10:00:00+00:00","observations":[{"loinc":"2160-0","value":1.0,"unit":"mg/dL","source_id":"synthetic-s1","reference_low":null,"reference_high":null}]}
```

Use read_jsonl from biomarker_modeling.dataset_adapter. Every row is validated; invalid lines fail closed. Timestamps must include a timezone. Missing measurements are omitted, never estimated. This format does not contain outcomes and is not a cohort definition. Synthetic prefixes do not anonymize real data.

Future authorized adapters require documented licenses, explicit cohort criteria, result availability timestamps, specimen and assay mappings, patient linkage and validated label ascertainment. In particular, blood urea nitrogen is not interchangeable with total urea; HbA1c percent and IFCC molar fractions are not interchangeable without a verified mapping. Do not store restricted data or derived identifying artifacts in GitHub.
