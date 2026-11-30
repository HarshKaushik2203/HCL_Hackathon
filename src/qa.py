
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
            "GROQ_API_KEY not found. Check your .env file."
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


def search_reports(question, index, metadata, model, top_k=5):

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores, indices = index.search(
        query_embedding.astype("float32"),
        min(top_k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        result = metadata[idx].copy()
        result["similarity_score"] = float(score)

        results.append(result)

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
    print("\nRAW GROQ ANSWER:", repr(answer))

    if "NOT_FOUND" in answer.upper():
        return "Not found in the provided annual reports."

   # Support both [S3] and 【S3】 citation formats
    used_sources = re.findall(
        r"(?:\[|【)(S\d+)(?:\]|】)",
        answer
)

    valid_sources = set(source_map.keys())

    if not used_sources:
        return "Answer generated without valid citations. Please retry."

    if any(source not in valid_sources for source in used_sources):
        return "Invalid source citation. Please retry."

    for source_id in set(used_sources):

        source = source_map[source_id]

        citation = (
            f"[{source.get('company', 'Unknown')}, "
            f"{source.get('report_name', 'Annual Report')}, "
            f"PDF p.{source.get('page_number', 'Unknown')}]"
        )

        answer = answer.replace(
            f"[{source_id}]",
            citation
        )
        answer = answer.replace(
            f"[{source_id}]",
            citation
)

    return answer


def ask_question(question, index, metadata, embedding_model, client):

    results = search_reports(
        question,
        index,
        metadata,
        embedding_model,
        top_k=5
    )

    answer = generate_answer(
        question,
        results,
        client
    )

    return answer, results


# Terminal testing

# Terminal testing
if __name__ == "__main__":

    print("Loading FAISS database...")

    index, metadata, embedding_model = load_vector_database()

    print("Connecting to Groq...")

    client = load_groq_client()

    print("\nITLens AI Report Assistant is Ready!")

    while True:

        question = input("\nEnter your question (or exit): ")

        if question.lower().strip() == "exit":
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        try:

            answer, results = ask_question(
                question,
                index,
                metadata,
                embedding_model,
                client
            )

            print("\nRETRIEVED SOURCES:\n")

            for i, result in enumerate(results, start=1):

                print(f"\nSource {i}")
                print("Company:", result.get("company"))
                print("Report:", result.get("report_name"))
                print("FY:", result.get("financial_year"))
                print("Page:", result.get("page_number"))
                print(
                    "Similarity:",
                    round(result.get("similarity_score", 0), 4)
                )
                print("Text:", result.get("text", "")[:1000])
                print("-" * 60)

            print("\nAI ANSWER:\n")
            print(answer)

        except Exception as error:

            print("\nError:", error)
