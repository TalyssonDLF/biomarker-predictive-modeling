"""Local extraction from controlled synthetic PDF fixtures only.

No arbitrary file ingestion, patient data, external APIs or clinical use.
OCR is untrusted; exact comparison with fixture truth is required.
"""
import csv
import hashlib
import io
import re
import shutil
import subprocess
from dataclasses import asdict
from decimal import Decimal

import fitz

from .observations import Observation
from .normalization import normalize
from .panel import ResearchPanel, extract_features

FIXTURES = ("text", "scanned")
# Deliberately short, deterministic template. Bounds are synthetic constants.
ROWS = (
    ("718-7", "130", "g/L", "120", "160"),
    ("2345-7", "95", "mg/dL", "70", "100"),
    ("787-2", "84", "fL", "80", "100"),
    ("2160-0", "1.2", "mg/dL", "0.5", "1.5"),
)
HEADER = "SYNTHETIC LAB REPORT - NOT FOR CLINICAL USE"
NUMBER = r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?"
ROW_RE = re.compile(
    rf"^([0-9]{{1,5}}-[0-9])\s*\|\s*({NUMBER})\s*\|\s*([A-Za-z0-9%/*]+)"
    rf"\s*\|\s*({NUMBER})\s*\|\s*({NUMBER})$"
)


def make_pdf(kind: str) -> bytes:
    if kind not in FIXTURES:
        raise ValueError("Unknown synthetic fixture")
    with fitz.open() as doc:
        page = doc.new_page(width=595, height=420)
        page.insert_text((36, 40), HEADER, fontsize=13, fontname="hebo", color=(.1,.25,.3))
        page.insert_text((36, 65), "Fictional measurements. No personal information.", fontsize=10)
        page.insert_text((36, 105), "LOINC | VALUE | UNIT | LOW | HIGH", fontsize=12, fontname="cour")
        for i, row in enumerate(ROWS):
            page.insert_text((36, 140+i*42), " | ".join(row), fontsize=15, fontname="cour")
        page.insert_text((36, 340), "Reference bounds are artificial simulation constants.", fontsize=10)
        if kind == "text":
            return doc.tobytes(garbage=4, deflate=True)
        pix = page.get_pixmap(matrix=fitz.Matrix(3,3), alpha=False)
        with fitz.open() as scan:
            scan.new_page(width=595, height=420).insert_image(page.rect, pixmap=pix)
            return scan.tobytes(garbage=4, deflate=True)


def _text_lines(page):
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"])
            lines.append((text, list(line["bbox"]), None))
    return lines


def _ocr_lines(page):
    if shutil.which("tesseract") is None:
        raise RuntimeError("Local Tesseract executable unavailable")
    scale = 3
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "6", "tsv"],
        input=pix.tobytes("png"), capture_output=True, timeout=20, check=True,
    )
    groups = {}
    for word in csv.DictReader(io.StringIO(result.stdout.decode("utf-8")), delimiter="\t"):
        if word.get("level") != "5" or not word.get("text", "").strip():
            continue
        key = tuple(word[k] for k in ("block_num","par_num","line_num"))
        groups.setdefault(key, []).append(word)
    lines = []
    for words in groups.values():
        left = min(int(w["left"]) for w in words)
        top = min(int(w["top"]) for w in words)
        right = max(int(w["left"])+int(w["width"]) for w in words)
        bottom = max(int(w["top"])+int(w["height"]) for w in words)
        confidence = min(float(w["conf"]) for w in words)
        lines.append((" ".join(w["text"] for w in words),
                      [v/scale for v in (left,top,right,bottom)], confidence))
    return lines


def parse_row(text):
    match = ROW_RE.fullmatch(text.strip())
    if match is None:
        raise ValueError("Row does not match exact fixture grammar")
    code, value, unit, low, high = match.groups()
    obs = Observation(code, float(value), unit, "synthetic-document-row", float(low), float(high))
    normalize(obs)
    return code, value, unit, low, high


def inspect_fixture(kind, pdf=None):
    # The optional byte argument is internal only; API always generates its own fixtures.
    if kind not in FIXTURES:
        raise ValueError("Unknown synthetic fixture")
    pdf = make_pdf(kind) if pdf is None else pdf
    digest = hashlib.sha256(pdf).hexdigest()
    rows, issues = [], []
    method = "embedded_text" if kind == "text" else "tesseract_ocr"
    try:
        with fitz.open(stream=pdf, filetype="pdf") as doc:
            if len(doc) != 1:
                raise ValueError("Expected exactly one fixture page")
            page = doc[0]
            lines = _text_lines(page) if kind == "text" else _ocr_lines(page)
    except (RuntimeError, ValueError, subprocess.SubprocessError):
        lines = []
        issues.append("Extraction unavailable or failed; no normalization allowed.")
    # Expected row bands are specific to this fixture layout (PDF points).
    for index, expected in enumerate(ROWS):
        y = 140 + index*42
        matches = [(t,b,c) for t,b,c in lines if y-22 <= (b[1]+b[3])/2 <= y+10]
        entry = {"row": index+1, "page": 1, "text": " ".join(x[0] for x in matches),
                 "bbox": matches[0][1] if len(matches)==1 else None,
                 "ocr_confidence": matches[0][2] if len(matches)==1 else None,
                 "parsed": None, "verified": False}
        if len(matches) != 1:
            issues.append(f"Row {index+1}: missing or ambiguous line.")
        else:
            try:
                parsed = parse_row(matches[0][0])
                entry["parsed"] = {"loinc": parsed[0], "value": parsed[1],
                                   "unit": parsed[2], "reference_low": parsed[3],
                                   "reference_high": parsed[4]}
                entry["verified"] = (parsed[0] == expected[0] and parsed[2] == expected[2]
                    and all(Decimal(parsed[j]) == Decimal(expected[j]) for j in (1,3,4)))
                if not entry["verified"]:
                    issues.append(f"Row {index+1}: differs from known synthetic source.")
            except (ValueError, OverflowError):
                issues.append(f"Row {index+1}: invalid or unsupported extraction.")
        rows.append(entry)
    verified = not issues and all(row["verified"] for row in rows)
    return {"scope": "synthetic_fixture_only", "fixture": kind, "sha256": digest,
            "method": method, "rows": rows, "issues": issues, "verified": verified,
            "note": "Fixture truth comparison is not clinical validation. OCR confidence is not a probability of correctness."}


def normalized_preview(inspection):
    if not inspection["verified"] or not all(r["verified"] for r in inspection["rows"]):
        raise ValueError("Unverified document; normalization blocked")
    observations = tuple(Observation(
        r["parsed"]["loinc"], float(r["parsed"]["value"]), r["parsed"]["unit"],
        f"synthetic-document-{r['row']}", float(r["parsed"]["reference_low"]),
        float(r["parsed"]["reference_high"])) for r in inspection["rows"])
    panel = ResearchPanel("synthetic-document", "synthetic-document-panel", observations)
    return {"scope": "synthetic_fixture_only",
            "observations": [asdict(normalize(obs)) for obs in observations],
            "features": extract_features(panel)}
