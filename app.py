import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.extract_reports import extract_pdf
from src.build_index import build_index
from src.qa import (
    ask_question,
    load_groq_client,
    load_vector_database,
)


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ITLens AI | Annual Report Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. STYLING
# ============================================================

st.markdown(
    """
    <style>
    .stApp { background: #f5f7fb; }
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .hero {
        padding: 28px 32px;
        border-radius: 18px;
        background: linear-gradient(115deg, #102a43 0%, #176b87 65%, #2496a8 100%);
        color: white;
        margin-bottom: 22px;
    }
    .hero h1 { color: white; font-size: 2.25rem; margin: 0 0 5px 0; }
    .hero p { color: #e1f3f7; margin: 4px 0 0 0; }
    .section-heading {
        color: #17324d; font-size: 1.35rem; font-weight: 700;
        margin: 8px 0 12px 0;
    }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e6edf5;
        padding: 14px; border-radius: 12px;
        box-shadow: 0 2px 8px rgba(20, 40, 70, .04);
    }
    .muted { color: #64748b; font-size: .88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. PATHS AND SESSION STATE
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
VECTOR_DIR = BASE_DIR / "vector_store"

SUPPORTED_COMPANIES = ["TCS", "Infosys", "HCLTech"]
EXPECTED_REPORTS = [
    "TCS_FY2026_pages.jsonl",
    "Infosys_FY2026_pages.jsonl",
    "HCLTech_FY2026_pages.jsonl",
]

for key, default in {
    "extraction_history": [],
    "chat_messages": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ============================================================
# 4. SECRETS
# ============================================================

# qa.py reads GROQ_API_KEY from the environment (and .env).
# This also supports Streamlit Community Cloud secrets.
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
    if "GROQ_MODEL" in st.secrets:
        os.environ["GROQ_MODEL"] = st.secrets["GROQ_MODEL"]
except Exception:
    # Local .env configuration remains supported by src/qa.py.
    pass


# ============================================================
# 5. CACHED BACKEND LOADERS
# ============================================================

@st.cache_resource(show_spinner=False)
def get_rag_resources():
    """Load the FAISS index, metadata, embedding model and Groq client."""
    index, metadata, embedding_model = load_vector_database()
    client = load_groq_client()
    return index, metadata, embedding_model, client


def rag_files_ready():
    return (
        (VECTOR_DIR / "index.faiss").exists()
        and (VECTOR_DIR / "metadata.json").exists()
    )


def expected_report_status():
    return {
        name: (PROCESSED_DIR / name).exists()
        for name in EXPECTED_REPORTS
    }


# ============================================================
# 6. SIDEBAR AND HEADER
# ============================================================

with st.sidebar:
    st.title("📊 ITLens AI")
    st.caption("Annual Report Intelligence Platform")
    st.divider()
    st.markdown("**Companies in scope**")
    for company_name in SUPPORTED_COMPANIES:
        st.write(f"• {company_name}")
    st.divider()
    st.caption("HCL Hackathon 2026")

st.markdown(
    """
    <div class="hero">
        <h1>📊 ITLens AI</h1>
        <p><b>Annual Report Intelligence & Comparison Platform</b></p>
        <p>Compare company performance and ask questions grounded in annual-report evidence.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 7. TABS
# ============================================================

overview_tab, comparison_tab, assistant_tab, library_tab = st.tabs(
    ["🏠 Overview", "📈 Company Comparison", "🤖 AI Assistant", "📂 Report Library"]
)


# ============================================================
# 8. OVERVIEW
# ============================================================

with overview_tab:
    st.markdown(
        '<div class="section-heading">Platform Overview</div>',
        unsafe_allow_html=True,
    )

    status = expected_report_status()
    processed_count = sum(status.values())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Target Companies", "3")
    c2.metric("Reports Extracted", processed_count)
    c3.metric("RAG Index", "Ready" if rag_files_ready() else "Not built")
    c4.metric("Reports Uploaded This Session", len(st.session_state.extraction_history))

    st.markdown("#### Current report-processing status")
    status_rows = []
    for filename, exists in status.items():
        status_rows.append(
            {
                "Expected JSONL file": filename,
                "Status": "Extracted" if exists else "Not found",
            }
        )
    st.dataframe(
        pd.DataFrame(status_rows),
        use_container_width=True,
        hide_index=True,
    )

    st.info(
        "The chatbot uses extracted report text and page-level metadata. "
        "The financial dashboard uses structured CSV records; PDF text extraction "
        "does not itself calculate or verify financial metrics."
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown("### 📄 Report ingestion")
        st.write("Upload annual reports and extract searchable text page by page.")
    with f2:
        st.markdown("### 📊 Financial comparison")
        st.write("Compare supplied financial metrics with units, years and page references.")
    with f3:
        st.markdown("### 🤖 Evidence-based Q&A")
        st.write("Retrieve relevant passages and generate answers with report/page citations.")


# ============================================================
# 9. FINANCIAL COMPARISON
# ============================================================

with comparison_tab:
    st.markdown(
        '<div class="section-heading">Financial Performance Comparison</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Upload a structured CSV. The app will not infer financial values from raw PDF text."
    )

    with st.expander("Required CSV structure and example"):
        st.code(
            "company,financial_year,metric,value,unit,page\n"
            "TCS,FY2026,Revenue,....,INR crore,....\n"
            "Infosys,FY2026,Revenue,....,INR crore,....\n"
            "HCLTech,FY2026,Revenue,....,INR crore,....",
            language="text",
        )
        st.write(
            "Required columns: company, financial_year, metric, value, unit, page. "
            "Use verified figures and the PDF page number for every record."
        )

    financial_csv = st.file_uploader(
        "Upload financial data CSV",
        type=["csv"],
        key="financial_data_csv",
    )

    financial_data = None
    if financial_csv is not None:
        try:
            candidate = pd.read_csv(financial_csv)
            required = {
                "company", "financial_year", "metric", "value", "unit", "page"
            }
            missing = required - set(candidate.columns)
            if missing:
                st.error("CSV is missing columns: " + ", ".join(sorted(missing)))
            else:
                candidate["value"] = pd.to_numeric(candidate["value"], errors="coerce")
                candidate["page"] = pd.to_numeric(candidate["page"], errors="coerce")
                candidate = candidate.dropna(
                    subset=["company", "financial_year", "metric", "value", "page"]
                )
                candidate["company"] = candidate["company"].astype(str).str.strip()
                candidate["financial_year"] = candidate["financial_year"].astype(str).str.strip()
                candidate["metric"] = candidate["metric"].astype(str).str.strip()
                candidate["unit"] = candidate["unit"].astype(str).str.strip()
                financial_data = candidate
                st.success(f"Loaded {len(financial_data)} valid financial records.")
        except Exception as exc:
            st.error(f"Could not read the CSV: {exc}")

    if financial_data is not None and not financial_data.empty:
        k1, k2, k3 = st.columns(3)
        k1.metric("Companies", financial_data["company"].nunique())
        k2.metric("Metrics", financial_data["metric"].nunique())
        k3.metric("Financial years", financial_data["financial_year"].nunique())

        metric_options = sorted(financial_data["metric"].unique().tolist())
        year_options = sorted(financial_data["financial_year"].unique().tolist())
        company_options = sorted(financial_data["company"].unique().tolist())

        a, b, c = st.columns(3)
        with a:
            selected_metric = st.selectbox("Financial metric", metric_options)
        with b:
            selected_year = st.selectbox("Financial year", year_options)
        with c:
            selected_companies = st.multiselect(
                "Companies",
                company_options,
                default=company_options,
            )

        chart_data = financial_data[
            (financial_data["metric"] == selected_metric)
            & (financial_data["financial_year"] == selected_year)
            & (financial_data["company"].isin(selected_companies))
        ].copy()

        if chart_data.empty:
            st.warning("No records match the selected filters.")
        elif chart_data["unit"].nunique() != 1:
            st.error(
                "The selected records have different units. Normalize them before comparison."
            )
        else:
            unit = chart_data["unit"].iloc[0]
            if chart_data["company"].duplicated().any():
                st.warning(
                    "There are multiple rows for at least one company. "
                    "Check whether these are different reporting bases or duplicate records."
                )

            fig = px.bar(
                chart_data,
                x="company",
                y="value",
                color="company",
                text="value",
                title=f"{selected_metric} by company — {selected_year}",
                labels={"company": "Company", "value": f"Value ({unit})"},
                hover_data=["page", "unit"],
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(
                template="plotly_white",
                showlegend=False,
                height=420,
                margin=dict(l=20, r=20, t=60, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("#### Source data")
            st.dataframe(
                chart_data[
                    ["company", "financial_year", "metric", "value", "unit", "page"]
                ],
                use_container_width=True,
                hide_index=True,
            )

            trend_data = financial_data[
                (financial_data["metric"] == selected_metric)
                & (financial_data["company"].isin(selected_companies))
            ].copy()

            if trend_data["financial_year"].nunique() > 1:
                if trend_data["unit"].nunique() == 1:
                    trend_fig = px.line(
                        trend_data,
                        x="financial_year",
                        y="value",
                        color="company",
                        markers=True,
                        title=f"{selected_metric} trend across financial years",
                        labels={
                            "financial_year": "Financial year",
                            "value": f"Value ({unit})",
                        },
                        hover_data=["page", "unit"],
                    )
                    trend_fig.update_layout(template="plotly_white", height=420)
                    st.plotly_chart(trend_fig, use_container_width=True)
                else:
                    st.warning(
                        "Trend chart hidden because the selected records contain mixed units."
                    )

            st.download_button(
                "⬇️ Download filtered comparison CSV",
                data=chart_data.to_csv(index=False),
                file_name="itlens_comparison.csv",
                mime="text/csv",
            )
    else:
        st.info(
            "No financial dataset is loaded. Upload a verified CSV to generate comparison charts."
        )


# ============================================================
# 10. AI REPORT ASSISTANT — CONNECTED TO src/qa.py
# ============================================================

with assistant_tab:
    st.markdown(
        '<div class="section-heading">🤖 AI Annual Report Assistant</div>',
        unsafe_allow_html=True,
    )
    st.write(
        "Ask questions about the annual reports. Answers are generated from retrieved "
        "report passages, and citations identify the company, report and PDF page."
    )

    if rag_files_ready():
        st.success("FAISS report index found.")
    else:
        st.warning(
            "The FAISS index has not been built yet. Upload and extract all three "
            "FY2026 reports in the Report Library tab, then click Build / Refresh RAG Index."
        )

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask a question about TCS, Infosys or HCLTech annual reports...",
        disabled=not rag_files_ready(),
    )

    if question:
        st.session_state.chat_messages.append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching annual reports and generating an answer..."):
                try:
                    index, metadata, embedding_model, client = get_rag_resources()
                    answer, retrieved_results = ask_question(
                        question,
                        index,
                        metadata,
                        embedding_model,
                        client,
                    )
                    st.markdown(answer)

                    with st.expander("View retrieved report evidence"):
                        if retrieved_results:
                            for number, item in enumerate(retrieved_results, start=1):
                                st.markdown(
                                    f"**{number}. {item.get('company', 'Unknown')} — "
                                    f"{item.get('report_name', 'Annual Report')}**"
                                )
                                st.caption(
                                    f"FY: {item.get('financial_year', 'Unknown')} | "
                                    f"PDF page: {item.get('page_number', 'Unknown')} | "
                                    f"Similarity: {item.get('similarity_score', 0):.3f}"
                                )
                                st.write(item.get("text", "")[:1800])
                                st.divider()
                        else:
                            st.write("No report passages were retrieved.")

                    st.session_state.chat_messages.append(
                        {"role": "assistant", "content": answer}
                    )
                except Exception as exc:
                    error_message = (
                        f"Unable to answer this question: {exc}\n\n"
                        "Check that the FAISS index exists and GROQ_API_KEY is configured."
                    )
                    st.error(error_message)
                    st.session_state.chat_messages.append(
                        {"role": "assistant", "content": error_message}
                    )

    if st.button("Clear chat history"):
        st.session_state.chat_messages = []
        st.rerun()


# ============================================================
# 11. REPORT LIBRARY — PDF EXTRACTION AND INDEX BUILD
# ============================================================

with library_tab:
    st.markdown(
        '<div class="section-heading">📂 Annual Report Library</div>',
        unsafe_allow_html=True,
    )

    st.info(
        "The current build_index.py expects FY2026 files for all three companies: "
        "TCS, Infosys and HCLTech."
    )

    company = st.selectbox(
        "Select company",
        SUPPORTED_COMPANIES,
        key="pdf_company",
    )
    financial_year = st.text_input(
        "Financial year",
        value="FY2026",
        key="pdf_financial_year",
        help="For the current build_index.py, use FY2026 for all three companies.",
    )
    uploaded_file = st.file_uploader(
        "Upload annual report PDF",
        type=["pdf"],
        key="annual_report_upload",
    )

    if uploaded_file is not None:
        st.caption(
            f"{uploaded_file.name} · {uploaded_file.size / (1024 * 1024):.2f} MB"
        )

        if st.button("⚙️ Extract PDF text", type="primary"):
            if not financial_year.strip():
                st.error("Enter the financial year.")
            else:
                try:
                    with st.spinner("Extracting PDF pages..."):
                        result = extract_pdf(
                            uploaded_file,
                            company,
                            financial_year.strip(),
                        )

                    st.success("PDF extraction completed.")
                    m1, m2 = st.columns(2)
                    m1.metric("Total PDF pages", result["total_pdf_pages"])
                    m2.metric("Pages with text", result["extracted_pages"])
                    st.write("Saved extracted pages:")
                    st.code(result["output_path"])

                    st.session_state.extraction_history.append(
                        {
                            "Company": company,
                            "Financial year": financial_year.strip(),
                            "PDF": uploaded_file.name,
                            "Total pages": result["total_pdf_pages"],
                            "Pages with text": result["extracted_pages"],
                        }
                    )
                except Exception as exc:
                    st.error(f"PDF extraction failed: {exc}")

    st.divider()
    st.markdown("#### Required reports for the current index builder")

    current_status = expected_report_status()
    for filename, exists in current_status.items():
        st.write(
            f"{'✅' if exists else '⬜'} `{filename}` — "
            f"{'available' if exists else 'not extracted yet'}"
        )

    all_reports_present = all(current_status.values())

    if st.button(
        "🧠 Build / Refresh RAG Index",
        type="primary",
        use_container_width=True,
        disabled=not all_reports_present,
    ):
        try:
            with st.spinner(
                "Building embeddings and FAISS index. First run may take several minutes..."
            ):
                build_index()
            st.cache_resource.clear()
            st.success(
                "RAG index built successfully. Open the AI Assistant tab and ask a question."
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Index building failed: {exc}")

    if st.session_state.extraction_history:
        st.markdown("#### Reports processed in this session")
        st.dataframe(
            pd.DataFrame(st.session_state.extraction_history),
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# 12. FOOTER
# ============================================================

st.divider()
st.markdown(
    """
    <div style="text-align:center; color:#64748b; padding:10px;">
        <b>ITLens AI</b> | Annual Report Intelligence & Comparison Platform<br>
        <small>HCL Hackathon 2026</small>
    </div>
    """,
    unsafe_allow_html=True,
)
