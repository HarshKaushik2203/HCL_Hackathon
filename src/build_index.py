
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
VECTOR_DIR = BASE_DIR / "vector_store"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
BATCH_SIZE = 32


def create_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split page text into overlapping character chunks."""

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def build_index():

    VECTOR_DIR.mkdir(parents=True, exist_ok=True)

    # Find all extracted company reports
    input_files = [
    PROCESSED_DIR / "TCS_FY2026_pages.jsonl",
    PROCESSED_DIR / "Infosys_FY2026_pages.jsonl",
    PROCESSED_DIR / "HCLTech_FY2026_pages.jsonl"
]
    for file_path in input_files:
     if not file_path.exists():
        raise FileNotFoundError(
            f"Missing report: {file_path}"
        )

    if not input_files:
        raise FileNotFoundError(
            f"No JSONL files found in: {PROCESSED_DIR}"
        )

    print("Found report files:")

    for file_path in input_files:
        print(f"- {file_path.name}")

    # Read all reports and create chunks
    all_chunks = []

    for input_file in input_files:

        print(f"\nProcessing: {input_file.name}")

        with open(input_file, "r", encoding="utf-8") as file:

            for line in file:

                if not line.strip():
                    continue

                page = json.loads(line)

                page_chunks = create_chunks(page["text"])

                for chunk_number, chunk_text in enumerate(page_chunks):

                    all_chunks.append({
                        "company": page["company"],
                        "financial_year": page["financial_year"],
                        "report_name": page["report_name"],
                        "page_number": page["page_number"],
                        "chunk_number": chunk_number,
                        "text": chunk_text
                    })

    if not all_chunks:
        raise ValueError("No text chunks were generated.")

    print(f"\nTotal chunks created: {len(all_chunks)}")

    # Load embedding model
    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    # Generate embeddings
    texts = [item["text"] for item in all_chunks]

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype="float32")

    # Build FAISS index
    print("\nBuilding FAISS index...")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    # Save FAISS index
    index_path = VECTOR_DIR / "index.faiss"

    faiss.write_index(index, str(index_path))

    # Save metadata
    metadata_path = VECTOR_DIR / "metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(
            all_chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\nIndex created successfully!")
    print(f"Total reports processed: {len(input_files)}")
    print(f"Total vectors: {index.ntotal}")
    print(f"Vector dimension: {dimension}")
    print(f"FAISS index: {index_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    build_index()
