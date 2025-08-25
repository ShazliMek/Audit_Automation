import re, io, sys, json, pathlib, hashlib
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image
import pytesseract
import pdfplumber
import numpy as np
import cv2
from price_parser import Price
import dateparser

# ---------- Config ----------
IN_DIR = sys.argv[1] if len(sys.argv) > 1 else "receipts_in"
OUT_XLSX = sys.argv[2] if len(sys.argv) > 2 else "output.xlsx"
SHEET = "Entries"

# Labels you care about (add/modify as needed)
LABELS = {
    "total": [
        r"total\s+due(?:\s*\(credit\))?", r"balance\s+due", r"amount\s+due",
        r"total\s*[:=]?\s*\$?", r"\btotal\b", r"grand\s+total", r"net\s+total",
        r"total\s+de\s+la\s+facture",  # fr: TOTAL DE LA FACTURE
        r"amount\s+paid", r"total\s+amount", r"final\s+total",
        r"montant\s+total", r"somme\s+totale", r"total\s+à\s+payer"  # More French patterns
    ],
    "subtotal": [
        r"sous[-\s]?total", r"\bsubtotal\b", r"sub\s*total", 
        r"subtotal\s*[:=]?\s*\$?", r"before\s+tax"
    ],
    "gst_hst": [
        r"gst/hst", r"tps/tvh", r"\bgst\b", r"\btvh\b", r"hst",
        r"gst\s*[:=]?\s*\$?", r"hst\s*[:=]?\s*\$?"
    ],   # Canada
    "qst_pst": [
        r"qst/pst", r"tvq/tvp", r"\bqst\b", r"\btvp\b", r"\bpst\b",
        r"qst\s*[:=]?\s*\$?", r"pst\s*[:=]?\s*\$?"
    ],  # Quebec/Prov
    "tax": [
        r"\btax(?:es)?\b", r"sales\s+tax", r"taxe[s]?", 
        r"tax\s*[:=]?\s*\$?", r"vat"
    ],  # generic catch-all
    "tip": [r"\btip\b", r"gratuity", r"pourboire", r"tip\s*[:=]?\s*\$?"],
}

DATE_PAT = re.compile(
    r"(\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b[A-Za-z]{3,9}\s+\d{1,2},\s*\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}\b)"
)
MONEY_PAT = re.compile(r"(?:[$€£¥₹]\s?)?(\d+(?:,\d{3})*(?:\.\d{2})?)\s?(?:[$€£¥₹]|CAD|USD|EUR|GBP)?")
PRICE_PAT = re.compile(r"(?:[$€£¥₹])\s?(\d+(?:,\d{3})*(?:\.\d{2})?)|(\d+(?:,\d{3})*(?:\.\d{2}))\s?(?:[$€£¥₹]|CAD|USD|EUR|GBP)")

# ---------- Utilities ----------
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def price_to_float(s: str) -> Optional[float]:
    p = Price.fromstring(s)
    return p.amount_float if p and p.amount_float is not None else None

def detect_currency(text: str) -> Optional[str]:
    if " CAD" in text or " CAD" in text.upper() or "$" in text:
        return "CAD"
    if "USD" in text or " US$" in text:
        return "USD"
    if "€" in text or "EUR" in text:
        return "EUR"
    if "£" in text or "GBP" in text:
        return "GBP"
    return None

def ocr_with_preproc(pil_img: Image.Image) -> str:
    """OpenCV preprocessing + Tesseract OCR for images/scanned PDFs."""
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Enhanced preprocessing for better OCR
    gray = cv2.fastNlMeansDenoising(gray, h=30)
    
    # Apply multiple threshold techniques and choose the best
    thr1 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 2)
    thr2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, 2)
    
    # Use the threshold with more readable text (more white pixels)
    thr = thr1 if np.sum(thr1 == 255) > np.sum(thr2 == 255) else thr2
    
    # Deskew
    coords = np.column_stack(np.where(thr > 0))
    if len(coords) > 0:
        angle = cv2.minAreaRect(coords)[-1]
        angle = -(90 + angle) if angle < -45 else -angle
        if abs(angle) > 0.5:  # Only rotate if significant skew
            (h, w) = thr.shape
            M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
            thr = cv2.warpAffine(thr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    
    pil = Image.fromarray(thr)
    
    # Try multiple OCR configurations and combine results
    configs = [
        "--psm 6",  # Uniform block of text
        "--psm 4",  # Single column of text
        "--psm 3",  # Fully automatic page segmentation
    ]
    
    texts = []
    for config in configs:
        try:
            text = pytesseract.image_to_string(pil, config=config)
            if text.strip():
                texts.append(text)
        except:
            continue
    
    # Return the longest text result (usually most complete)
    return max(texts, key=len) if texts else ""

def read_pdf_text(path: str) -> str:
    """Prefer text layer; if none, fallback to raster+OCR."""
    try:
        text_parts: List[str] = []
        raster_needed = False
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                if not t.strip():
                    raster_needed = True
                text_parts.append(t)
        text = "\n".join(text_parts)
        if raster_needed or not text.strip():
            # Render pages as images and OCR
            ocr_parts = []
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    pil = page.to_image(resolution=300).original.convert("RGB")
                    ocr_parts.append(ocr_with_preproc(pil))
            return "\n".join(ocr_parts)
        return text
    except Exception:
        # Last resort: open with PIL then OCR (for odd PDFs)
        pil = Image.open(path)
        return ocr_with_preproc(pil)

def read_image_text(path: str) -> str:
    pil = Image.open(path).convert("RGB")
    return ocr_with_preproc(pil)

def get_text(path: str) -> Tuple[str, str]:
    suf = pathlib.Path(path).suffix.lower()
    if suf in [".pdf"]:
        return "pdf", read_pdf_text(path)
    elif suf in [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"]:
        return "image", read_image_text(path)
    else:
        raise ValueError(f"Unsupported file type: {suf}")

# ---------- Extraction ----------
def first_nonempty_line(text: str) -> str:
    """Extract vendor name from first meaningful line, cleaning common OCR artifacts"""
    lines = text.splitlines()
    for line in lines:
        line = line.strip()
        if line:
            # Clean common OCR artifacts and extract meaningful vendor name
            line = re.sub(r'^\W+', '', line)  # Remove leading non-word chars
            line = re.sub(r'\W+$', '', line)  # Remove trailing non-word chars
            line = re.sub(r'\(cid:\d+\)', ' ', line)  # Remove OCR artifacts like (cid:8)
            line = re.sub(r'[^\w\s&.-]', ' ', line)  # Replace other special chars with space
            line = re.sub(r'\s+', ' ', line).strip()  # Normalize whitespace
            
            # Skip lines that are mostly numbers, dates, or single characters
            if len(line) > 2 and not re.match(r'^[\d\s/.-]+$', line):
                return line[:80]  # Limit length
    return ""

def parse_date(text: str) -> Optional[str]:
    # Take the earliest plausible date occurrence
    candidates = DATE_PAT.findall(text)
    for c in candidates:
        dt = dateparser.parse(c, settings={"PREFER_DAY_OF_MONTH": "first"})
        if dt:
            return dt.date().isoformat()
    return None

def find_amount_near_labels(lines: List[str], label_regexes: List[str]) -> Optional[float]:
    """Search line-by-line: if a label appears, pick the nearest money value on the same
    or next line. Returns the first confident hit."""
    label_res = [re.compile(pat, re.I) for pat in label_regexes]
    for i, line in enumerate(lines):
        for lr in label_res:
            match = lr.search(line)
            if match:
                # Look for money pattern on same line, after the label
                line_after_label = line[match.end():]
                m = MONEY_PAT.search(line_after_label)
                if m:
                    val = price_to_float(m.group(0))
                    if val is not None and val > 0:
                        return val
                        
                # Look on the same line before the label (sometimes amounts precede labels)
                line_before_label = line[:match.start()]
                m = MONEY_PAT.search(line_before_label)
                if m:
                    val = price_to_float(m.group(0))
                    if val is not None and val > 0:
                        return val
                
                # Fallback: next line
                if i + 1 < len(lines):
                    m2 = MONEY_PAT.search(lines[i+1])
                    if m2:
                        val = price_to_float(m2.group(0))
                        if val is not None and val > 0:
                            return val
                            
                # Also check previous line (sometimes labels come after amounts)
                if i > 0:
                    m3 = MONEY_PAT.search(lines[i-1])
                    if m3:
                        val = price_to_float(m3.group(0))
                        if val is not None and val > 0:
                            return val
    return None

def find_largest_amount(text: str) -> Optional[float]:
    vals = [price_to_float(x) for x in MONEY_PAT.findall(text)]
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None

def extract_fields(text: str) -> Dict[str, Optional[float]]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    vendor = first_nonempty_line(text)[:80]
    currency = detect_currency(text)
    doc_date = parse_date(text)

    subtotal = find_amount_near_labels(lines, LABELS["subtotal"])
    gst_hst = find_amount_near_labels(lines, LABELS["gst_hst"])
    qst_pst = find_amount_near_labels(lines, LABELS["qst_pst"])
    tip = find_amount_near_labels(lines, LABELS["tip"])

    # Prefer anchored total; if missing, pick the largest number seen
    total = find_amount_near_labels(lines, LABELS["total"])
    if total is None:
        total = find_largest_amount(text)

    # If we have gst/qst but no generic tax, sum them as 'tax'
    tax = None
    parts = [x for x in [gst_hst, qst_pst] if isinstance(x, (int, float))]
    if parts:
        tax = round(sum(parts), 2)

    # Confidence proxy
    conf = sum(v is not None for v in [vendor, doc_date, total]) / 3

    return {
        "vendor": vendor,
        "date": doc_date,
        "currency": currency,
        "subtotal": subtotal,
        "gst_hst": gst_hst,
        "qst_pst": qst_pst,
        "tax": tax,
        "tip": tip,
        "total": total,
        "ocr_confidence": round(conf, 2),
        "raw_text_len": len(text)
    }

# ---------- Excel I/O ----------
def append_to_excel(path: str, sheet: str, row: Dict):
    try:
        df = pd.read_excel(path, sheet_name=sheet)
    except Exception:
        df = pd.DataFrame()
    df_new = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    with pd.ExcelWriter(path, engine="openpyxl", mode="w") as w:
        df_new.to_excel(w, sheet_name=sheet, index=False)

# ---------- Main ----------
def process_file(fp: str) -> Dict:
    b = pathlib.Path(fp).read_bytes()
    digest = sha256_bytes(b)
    kind, text = get_text(fp)
    rec = extract_fields(text)
    rec.update({
        "source_file": pathlib.Path(fp).name,
        "sha256": digest,
        "processed_at": datetime.utcnow().isoformat() + "Z"
    })

    # basic validation
    errs = []
    if not rec["total"]:
        errs.append("Missing total")
    if not rec["date"]:
        errs.append("Missing date")
    if rec["subtotal"] and rec["tax"] and rec["total"]:
        if abs((rec["subtotal"] + rec["tax"]) - rec["total"]) > 0.05:
            errs.append("Subtotal + tax != total")

    rec["status"] = "OK" if not errs else "NEEDS_REVIEW"
    rec["errors"] = "; ".join(errs)
    rec["RawJSON"] = json.dumps(rec, ensure_ascii=False)
    return rec

def main():
    in_dir = pathlib.Path(IN_DIR)
    in_dir.mkdir(exist_ok=True)
    records = []
    
    # Filter for valid receipt files and skip system files
    valid_extensions = {'.pdf', '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp'}
    skip_files = {'.DS_Store', 'Thumbs.db', '.gitkeep'}
    
    for p in sorted(in_dir.glob("*")):
        if p.is_file() and p.suffix.lower() in valid_extensions and p.name not in skip_files:
            print(f"Processing: {p.name}")
            try:
                rec = process_file(str(p))
                records.append({
                    "ReceiptID": rec["sha256"][:12],
                    "Vendor": rec["vendor"],
                    "Date": rec["date"],
                    "Currency": rec["currency"],
                    "Subtotal": rec["subtotal"],
                    "GST_HST": rec["gst_hst"],
                    "QST_PST": rec["qst_pst"],
                    "Tax": rec["tax"],
                    "Tip": rec["tip"],
                    "Total": rec["total"],
                    "OCRConfidence": rec["ocr_confidence"],
                    "SourceFile": rec["source_file"],
                    "Status": rec["status"],
                    "Errors": rec["errors"],
                    "RawJSON": rec["RawJSON"]
                })
                print(f"✓ Successfully processed {p.name}")
            except Exception as e:
                print(f"✗ Error processing {p.name}: {str(e)}")
                records.append({
                    "ReceiptID": "",
                    "Vendor": "",
                    "Date": "",
                    "Currency": "",
                    "Subtotal": None,
                    "GST_HST": None,
                    "QST_PST": None,
                    "Tax": None,
                    "Tip": None,
                    "Total": None,
                    "OCRConfidence": 0,
                    "SourceFile": p.name,
                    "Status": "ERROR",
                    "Errors": str(e),
                    "RawJSON": "{}"
                })

    df = pd.DataFrame(records)
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl", mode="w") as w:
        df.to_excel(w, sheet_name=SHEET, index=False)
    print(f"Wrote {len(records)} rows to {OUT_XLSX}:{SHEET}")

if __name__ == "__main__":
    main()
