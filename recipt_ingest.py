import re, json, hashlib, pathlib, io
from datetime import datetime
import pandas as pd
from PIL import Image
import pytesseract
import pdfplumber
from price_parser import Price
import dateparser
import cv2
import numpy as np
from PIL import Image


# ----------------------------
# CONFIGURATION
# ----------------------------
INPUT_DIR = "receipts_in"           # Folder where receipts (PDF/JPG/PNG) are dropped
OUTPUT_XLSX = "audit_data.xlsx"       # Excel template (must have a sheet "Entries")
RUN_LOG = "RunLog.csv"              # CSV log for audit trail of every run

# ----------------------------
# HELPER FUNCTIONS
# ----------------------------

def file_bytes(fp):
    """Read raw bytes from a file path."""
    return pathlib.Path(fp).read_bytes()

def sha256(b):
    """Generate a SHA256 hash of file contents for duplicate detection and traceability."""
    return hashlib.sha256(b).hexdigest()

# Regex patterns for money and dates commonly found on receipts
money_re = re.compile(r'(?<!\w)(?:Total|Subtotal|Tax|Tip)[:\s]*([$€£]?\s?\d[\d,]*\.?\d{0,2})', re.I)
date_re  = re.compile(r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|[A-Za-z]{3,9}\s+\d{1,2},\s*\d{2,4})')

def ocr_image(img: Image.Image) -> str:
    """Run OCR on an image using Tesseract with preprocessing for better accuracy."""
    
    # Convert PIL image → OpenCV format (numpy array, BGR)
    cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # --- Preprocessing pipeline ---
    # 1. Convert to grayscale
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

    # 2. Denoise (helps remove scanner/camera noise)
    gray = cv2.fastNlMeansDenoising(gray, h=30)

    # 3. Thresholding (binarization → improves text clarity)
    # Adaptive works better for receipts with uneven lighting
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 
        31, 2
    )

    # 4. Deskew (optional: straighten tilted receipts)
    coords = np.column_stack(np.where(thresh > 0))
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = thresh.shape
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    deskewed = cv2.warpAffine(thresh, M, (w, h),
                              flags=cv2.INTER_CUBIC, 
                              borderMode=cv2.BORDER_REPLICATE)

    # Convert back to PIL for pytesseract
    preprocessed_img = Image.fromarray(deskewed)

    # Run OCR
    text = pytesseract.image_to_string(preprocessed_img, config="--psm 6")

    return text

def ocr_pdf(path):
    """Extract text from a PDF using pdfplumber (works for text-based PDFs). 
    Note: Scanned PDFs may need image+OCR fallback."""
    text = []
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                text.append(t)
    except Exception:
        text = []
    return "\n".join(text)

def extract_fields(text: str):
    """Parse raw OCR text to extract structured receipt fields."""
    
    # Vendor: take the first non-empty line (usually store name)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    vendor = lines[0][:60] if lines else ""

    # Date: use regex + dateparser for flexible formats
    m = date_re.search(text)
    date = None
    if m:
        dt = dateparser.parse(m.group(1), settings={"PREFER_DAY_OF_MONTH": "first"})
        date = dt.date().isoformat() if dt else None

    # Currency: guess based on symbol presence
    currency = "CAD" if "$" in text else None

    # Amounts: search for subtotal, tax, tip, total near keywords
    amounts = {}
    for label, pat in [("total","total"),("subtotal","subtotal"),("tax","tax"),("tip","tip")]:
        m = re.search(rf'(?i){pat}[:\s]*([$€£]?\s?\d[\d,]*\.?\d{{0,2}})', text)
        if m:
            amounts[label] = Price.fromstring(m.group(1)).amount_float

    # Fallback: if no explicit "total", take the largest number in the text
    if "total" not in amounts:
        values = [Price.fromstring(x).amount_float for x in re.findall(r'[$€£]?\s?\d[\d,]*\.?\d{1,2}', text)]
        if values:
            amounts["total"] = max(values)

    # Confidence proxy: counts how many key fields were found
    conf = sum(v is not None for v in [vendor, date, amounts.get("total")]) / 3

    return {
        "vendor": vendor or "",
        "date": date,
        "currency": currency,
        "subtotal": amounts.get("subtotal"),
        "tax": amounts.get("tax"),
        "tip": amounts.get("tip"),
        "total": amounts.get("total"),
        "ocr_confidence": round(conf, 2)
    }

def validate(rec):
    """Apply business rules to check if extracted fields make sense."""
    errors = []
    if not rec["date"]: errors.append("Missing date")
    if not rec["total"]: errors.append("Missing total")

    # Validate that subtotal + tax + tip ≈ total
    st = rec.get("subtotal") or 0
    tx = rec.get("tax") or 0
    tp = rec.get("tip") or 0
    tot = rec.get("total") or 0
    if tot and (abs((st + tx + tp) - tot) > 0.02) and st:
        errors.append("Subtotal+tax+tip != total")
    return errors

def append_to_excel(row):
    """Append a new validated row into the Excel 'Entries' sheet."""
    try:
        df = pd.read_excel(OUTPUT_XLSX, sheet_name="Entries")
    except Exception:
        df = pd.DataFrame()
    df_new = pd.concat([df, pd.DataFrame([row])], ignore_index=True)

    # Overwrite file with new data
    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl", mode="w") as xlw:
        df_new.to_excel(xlw, sheet_name="Entries", index=False)

def log_run(entry):
    """Log every processed receipt (success or failure) into a CSV audit log."""
    try:
        log = pd.read_csv(RUN_LOG)
    except Exception:
        log = pd.DataFrame()
    log = pd.concat([log, pd.DataFrame([entry])], ignore_index=True)
    log.to_csv(RUN_LOG, index=False)

# ----------------------------
# MAIN RECEIPT PROCESSING
# ----------------------------

def process_file(path):
    """Ingest a single receipt: OCR, parse, validate, write results/logs."""
    b = file_bytes(path)
    digest = sha256(b)  # file hash for uniqueness
    text = ""
    p = pathlib.Path(path)

    try:
        # Choose method based on file type
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"]:
            text = ocr_image(Image.open(io.BytesIO(b)))
        elif p.suffix.lower() == ".pdf":
            text = ocr_pdf(path)  # (scanned PDFs may need image-based OCR fallback)
        else:
            raise ValueError("Unsupported file type")
    except Exception as e:
        # Log error and exit
        log_run({"file": path, "status": "ERROR", "error": str(e), "sha256": digest, "ts": datetime.utcnow().isoformat()})
        return

    # Extract fields and enrich with metadata
    rec = extract_fields(text)
    rec["source_file"] = str(p.name)
    rec["sha256"] = digest

    # Validate fields
    errs = validate(rec)
    status = "OK" if not errs else "NEEDS_REVIEW"
    rec["status"] = status
    rec["errors"] = "; ".join(errs)

    # If good, append to Excel
    if status == "OK":
        row = {
            "ReceiptID": digest[:12],                  # shortened hash ID
            "Vendor": rec["vendor"],
            "Date": rec["date"],
            "Currency": rec["currency"],
            "Subtotal": rec["subtotal"],
            "Tax": rec["tax"],
            "Tip": rec["tip"],
            "Total": rec["total"],
            "SourceFile": rec["source_file"],
            "OCRConfidence": rec["ocr_confidence"],
            "RawJSON": json.dumps(rec, ensure_ascii=False)  # keep full extraction in JSON
        }
        append_to_excel(row)

    # Always log run, even if needs review
    log_run({"file": path, "status": status, "errors": rec["errors"], "sha256": digest, "ts": datetime.utcnow().isoformat()})

# ----------------------------
# ENTRY POINT
# ----------------------------
if __name__ == "__main__":
    # Ensure input folder exists
    pathlib.Path(INPUT_DIR).mkdir(exist_ok=True)

    # Process every file in the receipts folder
    for f in sorted(pathlib.Path(INPUT_DIR).glob("*")):
        process_file(str(f))
    print("Done.")
