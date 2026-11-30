import json
import os
import re
from pathlib import Path

import faiss
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

VECTOR_DIR = BASE_DIR / "vector_store"

INDEX_PATH = VECTOR_DIR / "index.faiss"
METADATA_PATH = VECTOR_DIR / "metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Load environment variables from .env
load_dotenv(BASE_DIR / ".env")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)


def load_groq_client():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Check your .env file or Streamlit secrets."
        )

    return Groq(api_key=api_key)


def load_vector_database():

    if not INDEX_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "FAISS database files not found. Build the index first."
        )

    index = faiss.read_index(str(INDEX_PATH))

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    model = SentenceTransformer(MODEL_NAME)

    return index, metadata, model


COMPANY_ALIASES = {
    "TCS": ["tcs", "tata consultancy"],
    "Infosys": ["infosys"],
    "HCLTech": ["hcltech", "hcl tech", "hcl"],
}


def detect_companies(question):
    low = question.lower()
    return [
        company
        for company, aliases in COMPANY_ALIASES.items()
        if any(re.search(rf"\b{re.escape(alias)}\b", low) for alias in aliases)
    ]


def search_reports(question, index, metadata, model, top_k=5):
    """
    Semantic search that is company-aware:
    - If the question names companies, only those companies are searched.
    - Otherwise results are balanced across all companies so one report
      cannot crowd out the others (e.g. "headcount of each company").
    """

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Flat index: scoring every chunk is cheap and avoids missing a company.
    scores, indices = index.search(
        query_embedding.astype("float32"),
        index.ntotal
    )

    ranked = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        result = metadata[idx].copy()
        result["similarity_score"] = float(score)
        ranked.append(result)

    mentioned = detect_companies(question)
    available = sorted({item.get("company", "Unknown") for item in ranked})
    targets = [c for c in mentioned if c in available] or available

    per_company = top_k if len(targets) == 1 else max(2, top_k // len(targets) + 1)

    results = []
    for company in targets:
        company_hits = [r for r in ranked if r.get("company") == company]
        results.extend(company_hits[:per_company])

    results.sort(key=lambda r: r["similarity_score"], reverse=True)
    return results


def generate_answer(question, results, client):

    if not results:
        return "Not found in the provided annual reports."

    context = ""
    source_map = {}

    for i, result in enumerate(results, start=1):

        source_id = f"S{i}"
        source_map[source_id] = result

        context += f"""
SOURCE [{source_id}]
Company: {result.get("company", "Unknown")}
Report: {result.get("report_name", "Unknown")}
Financial Year: {result.get("financial_year", "Unknown")}
PDF Page: {result.get("page_number", "Unknown")}

Extracted Text:
{result.get("text", "")[:2500]}

-----------------------------------
"""

    prompt = f"""
You are ITLens AI, an annual report analysis assistant.

Your job is to answer questions using ONLY the supplied sources.

IMPORTANT INSTRUCTIONS:

1. Read ALL supplied sources before answering.

2. If the answer is available in ANY source,
   you MUST answer. Do not refuse unnecessarily.

3. NOT_FOUND should ONLY be used when the requested
   information is genuinely absent from all sources.

4. Financial year mentioned in the question refers
   to the data year, not necessarily the report year.

5. A FY2025-26 annual report may contain both FY2026
   and FY2025 comparative figures.

6. Always distinguish Standalone and Consolidated figures.

7. If the user does not specify the basis, provide
   both figures when available.

8. For financial tables:
   - Read the column headings first.
   - Map each value to its exact column.
   - Never guess the mapping.
   - Preserve units.

9. Example mapping:

   Columns:
   Standalone FY2026 | Standalone FY2025 |
   Consolidated FY2026 | Consolidated FY2025

   Values:
   220938 | 214853 | 267021 | 255324

   Correct interpretation:
   Standalone FY2026 = 220938 crore
   Standalone FY2025 = 214853 crore
   Consolidated FY2026 = 267021 crore
   Consolidated FY2025 = 255324 crore

10. Cite every factual answer using source IDs,
    for example [S1] or [S3].

11. Never invent facts, values, report names or pages.

12. If the answer is genuinely unavailable, respond:
    NOT_FOUND

USER QUESTION:
{question}

ANNUAL REPORT SOURCES:
{context}

Now provide a clear, accurate answer with citations.
"""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a reliable financial analyst. "
                    "Use evidence carefully. "
                    "Answer when evidence exists. "
                    "Never fabricate information."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    answer = response.choices[0].message.content.strip()

    # Only treat as "not found" when the model's answer IS the marker.
    if answer.upper().replace("`", "").strip().startswith("NOT_FOUND"):
        return "Not found in the provided annual reports."

    def citation_for(source):
        return (
            f"{source.get('company', 'Unknown')}, "
            f"{source.get('report_name', 'Annual Report')}, "
            f"PDF p.{source.get('page_number', 'Unknown')}"
        )

    # Handles [S1], [S1, S3], [S1][S2] and 【S1】 forms.
    group_pattern = re.compile(
        r"[\[【]\s*(S\d+(?:\s*[,;/&]\s*S\d+)*)\s*[\]】]"
    )

    found_valid = False

    def replace_group(match):
        nonlocal found_valid
        ids = re.findall(r"S\d+", match.group(1))
        parts = [citation_for(source_map[i]) for i in ids if i in source_map]
        if not parts:
            return ""
        found_valid = True
        return
