
import json
import re
from pathlib import Path

import fitz


BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "data" / "annual_reports"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def extract_pdf(uploaded_file, company, financial_year):
    """
    Save uploaded PDF and extract text page by page.
    Preserve the original PDF page number.
    """

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Create a safe filename
    safe_company = re.sub(r"[^a-zA-Z0-9_-]", "_", company)
    safe_year = re.sub(r"[^a-zA-Z0-9_-]", "_", financial_year)
    safe_name = re.sub(
        r"[^a-zA-Z0-9_.-]",
        "_",
        Path(uploaded_file.name).name
    )

    pdf_path = REPORT_DIR / f"{safe_company}_{safe_year}_{safe_name}"

    # Save uploaded PDF
    pdf_bytes = uploaded_file.getvalue()
    pdf_path.write_bytes(pdf_bytes)

    # Open PDF
    document = fitz.open(stream=pdf_bytes, filetype="pdf")

    extracted_pages = []

    for page_index, page in enumerate(document):

        text = page.get_text("text").strip()

        if not text:
            continue

        extracted_pages.append({
            "company": company,
            "financial_year": financial_year,
            "report_name": f"{company} Integrated Annual Report 2025-26",
            "page_number": page_index + 1,
            "text": text
        })

    document.close()

    # Save extracted pages as JSONL
    output_path = (
        PROCESSED_DIR /
        f"{safe_company}_{safe_year}_pages.jsonl"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        for page_data in extracted_pages:
            file.write(
                json.dumps(page_data, ensure_ascii=False) + "\n"
            )

    return {
        "total_pdf_pages": page_index + 1 if 'page_index' in locals() else 0,
        "extracted_pages": len(extracted_pages),
        "pdf_path": str(pdf_path),
        "output_path": str(output_path)
    }
