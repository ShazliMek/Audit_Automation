#This is a demo script for appending data to an Excel file

import pandas as pd
from openpyxl import load_workbook

# Path to your Excel file
EXCEL_FILE = "audit_data.xlsx"
SHEET_NAME = "Entries"

# Example data to add (could come from OCR, user input, etc.)
new_row = {
    "ReceiptID": "D1234231",
    "Vendor": "Tism",
    "Date": "2015-21-03",
    "Currency": "CAD",
    "Subtotal": 15.50,
    "Tax": 1.30,
    "Total": 16.80
}

def append_to_excel(file, sheet, row_dict):
    """Append a dictionary as a new row in an existing Excel sheet."""
    try:
        # Load existing data
        df = pd.read_excel(file, sheet_name=sheet)
    except FileNotFoundError:
        # If the file doesn't exist, start a new DataFrame
        df = pd.DataFrame()

    # Append new row
    df_new = pd.concat([df, pd.DataFrame([row_dict])], ignore_index=True)

    # Save back to Excel
    with pd.ExcelWriter(file, engine="openpyxl", mode="w") as writer:
        df_new.to_excel(writer, sheet_name=sheet, index=False)

# Run once to append the example row
append_to_excel(EXCEL_FILE, SHEET_NAME, new_row)
print("Row added successfully!")
