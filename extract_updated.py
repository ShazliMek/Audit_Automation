import re, os, sys, pathlib
import pandas as pd
import pytesseract
import pdfplumber
import cv2
import numpy as np
from datetime import datetime
from price_parser import Price
import dateparser
from PIL import Image

# ---------------- Config ----------------
IN_DIR = sys.argv[1] if len(sys.argv) > 1 else "receipts_in"
OUT_XLSX = sys.argv[2] if len(sys.argv) > 2 else "output.xlsx"
SHEET = "Receipts"

# Regex patterns for receipt parsing
PATTERNS = {
    "total": [
        r"total\s+due", r"balance\s+due", r"amount\s+due",
        r"\btotal\b", r"grand\s+total", r"net\s+total",
        r"amount\s+paid", r"total\s+amount", r"final\s+total"
    ],
    "subtotal": [r"\bsubtotal\b", r"sub\s*total"],
    "tax": [r"\btax\b", r"vat", r"tva", r"hst", r"gst"],
    "date": [r"\bdate[:\s]*([\d/\-\.]+)", r"(\d{2}/\d{2}/\d{4})", r"(\d{4}-\d{2}-\d{2})"],
    "merchant": [r"^(.*?)\s+(receipt|invoice|facture)", r"^([A-Za-z0-9\s,&\.\-]+)$"]
}

# -------------- Helpers -----------------
def preprocess_image(image_path):
    """Preprocess receipt image for OCR"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.threshold(img, 150, 255, cv2.THRESH_BINARY)[1]
    return img

def ocr_extract(path):
    """Extract text from image/pdf"""
    text = ""
    if path.lower().endswith(".pdf"):
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
    else:
        img = preprocess_image(path)
        text = pytesseract.image_to_string(img)
    return text.lower()

def find_field(patterns, text):
    """Find first matching field value using regex"""
    for pat in patterns:
        match = re.search(pat, text, re.IGNORECASE)
        if match:
            return match.group(0)
    return None

def parse_receipt(path):
    """Parse a single receipt"""
    raw_text = ocr_extract(path)
    data = {
        "file": pathlib.Path(path).name,
        "merchant": None,
        "date": None,
        "subtotal": None,
        "tax": None,
        "total": None,
    }

    # Merchant name (first line often merchant)
    lines = raw_text.splitlines()
    if lines: 
        data["merchant"] = lines[0][:50]

    # Extract fields
    for field, patterns in PATTERNS.items():
        val = find_field(patterns, raw_text)
        if val:
            if field in ["subtotal", "tax", "total"]:
                parsed = Price.fromstring(val)
                data[field] = parsed.amount if parsed else None
            elif field == "date":
                data["date"] = dateparser.parse(val).date() if val else None
            else:
                data[field] = val

    return data

# -------------- Main -------------------
def main():
    receipts = []
    for f in pathlib.Path(IN_DIR).glob("*.*"):
        try:
            parsed = parse_receipt(str(f))
            receipts.append(parsed)
        except Exception as e:
            print(f"Error processing {f}: {e}")

    df = pd.DataFrame(receipts)
    df.to_excel(OUT_XLSX, sheet_name=SHEET, index=False)
    print(f"✅ Exported {len(df)} receipts to {OUT_XLSX}")

if __name__ == "__main__":
    main()
