import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.extract_reports import extract_pdf
from src.build_index import build_index
from src.qa import ask_question, load_groq_client, load_vector_database


# ============================================================
# ITLENS AI — INTERACTIVE STREAMLIT FRONTEND
# Existing backend functions preserved:
#   extract_pdf(uploaded_file, company, financial_year)
#   build_index()
#   load_vector_database()
#   load_groq_client()
#   ask_question(question, index, metadata, embedding_model, client)
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
VECTOR_DIR = BASE_DIR / "vector_store"

COMPANIES = ["TCS", "Infosys", "HCLTech"]
EXPECTED_REPORTS = [
    "TCS_FY2026_pages.jsonl",
    "Infosys_FY2026_pages.jsonl",
    "HCLTech_FY2026_pages.jsonl",
]
REQUIRED_CSV_COLUMNS = [
    "company", "financial_year", "metric", "value", "unit", "page"
]


# -------------------- PAGE CONFIG --------------------

st.set_page_config(
    page_title="ITLens AI | Annual Report Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -------------------- SECRETS --------------------

# load_groq_client() reads GROQ_API_KEY from the environment.
# qa.py also loads the local .env file.
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass


# -------------------- SESSION STATE --------------------

defaults = {
    "extraction_history": [],
    "chat_messages": [],
    "financial_df": None,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# -------------------- CUSTOM CSS --------------------

st.markdown(
    """
    <style>
    .stApp {
        background: #f4f7fb;
    }
    .block-container {
        max-width: 1500px;
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
    }
    .hero {
        background: linear-gradient(115deg, #102a43 0%, #155e75 58%, #1596a5 100%);
        padding: 30px 34px;
        border-radius: 20px;
        margin-bottom: 22px;
        box-shadow: 0 8px 24px rgba(15, 45, 70, .12);
    }
    .hero h1 {
        color: #ffffff;
        font-size: 2.35rem;
        font-weight: 800;
        margin: 0 0 5px 0;
    }
    .hero p {
        color: #e0f2fe;
        margin: 4px 0;
        font-size: 1rem;
    }
    .section-title {
        color: #12304a;
        font-size: 1.45rem;
        font-weight: 750;
        margin: 4px 0 5px 0;
    }
    .section-subtitle {
        color: #64748b;
        font-size: .92rem;
        margin-bottom: 16px;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e5edf5;
        border-radius: 14px;
        padding: 15px 17px;
        box-shadow: 0 3px 12px rgba(15, 40, 70, .045);
    }
    div[data-testid="stMetricLabel"] {
        color: #64748b;
    }
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 10px;
        font-weight: 650;
        min-height: 2.6rem;
    }
    div[data-testid="stTabs"] button {
        font-weight: 650;
    }
    .mini-card {
        background: #ffffff;
        border: 1px solid #e5edf5;
        border-radius: 14px;
        padding: 17px;
        min-height: 125px;
    }
    .mini-card h4 {
        color: #12304a;
        margin: 0 0 8px 0;
    }
    .mini-card p {
        color: #64748b;
        margin: 0;
        font-size: .9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------- HELPERS --------------------

def report_status():
    return {
        filename: (PROCESSED_DIR / filename).exists()
        for filename in EXPECTED_REPORTS
    }


def rag_index_ready():
    return (
        (VECTOR_DIR / "index.faiss").exists()
        and (VECTOR_DIR / "metadata.json").exists()
    )


@st.cache_resource(show_spinner=False)
def get_rag_resources():
    index, metadata, embedding_model = load_vector_database()
    client = load_groq_client()
    return index, metadata, embedding_model, client


def load_financial_csv(uploaded_file):
    """Validate and normalize the user's source CSV."""
    df = pd.read_csv(uploaded_file)
    missing = set(REQUIRED_CSV_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(sorted(missing))
        )

    df = df[REQUIRED_CSV_COLUMNS].copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["page"] = pd.to_numeric(df["page"], errors="coerce")
    df = df.dropna(
        subset=["company", "financial_year", "metric", "value", "page"]
    )

    for col in ["company", "financial_year", "metric", "unit"]:
        df[col] = df[col].astype(str).str.strip()

    df = df[df["company"].isin(COMPANIES)]
    df = df[
        (df["metric"] != "")
        & (df["unit"] != "")
        & (df["financial_year"] != "")
    ]

    if df.empty:
        raise ValueError(
            "No valid rows found. Check company names, values and required columns."
        )

    return df


def make_chart_data(df, metric, year, selected_companies):
    subset = df[
        (df["metric"] == metric)
        & (df["financial_year"] == year)
        & (df["company"].isin(selected_companies))
    ].copy()
    return subset


def chart_theme(fig, height=430):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=25, r=25, t=65, b=25),
        hoverlabel=dict(font_size=13),
        legend_title_text="Company",
        title_x=0.02,
    )
    return fig


def render_source_table(df):
    display = df[
        ["company", "financial_year", "metric", "value", "unit", "page"]
    ].copy()
    display = display.rename(
        columns={
            "company": "Company",
            "financial_year": "Financial year",
            "metric": "Metric",
            "value": "Value",
            "unit": "Unit",
            "page": "PDF page",
        }
    )
    st.dataframe(display, use_container_width=True, hide_index=True)


# -------------------- SIDEBAR --------------------

with st.sidebar:
    st.markdown("## 📊 ITLens AI")
    st.caption("Annual Report Intelligence")
    st.divider()

    st.markdown("**Companies under analysis**")
    for company_name in COMPANIES:
        st.markdown(f"• {company_name}")

    st.divider()
    st.markdown("**System status**")
    statuses = report_status()
    count_ready = sum(statuses.values())
    st.progress(count_ready / 3, text=f"{count_ready}/3 reports extracted")

    if rag_index_ready():
        st.success("RAG index available")
    else:
        st.warning("RAG index not built")

    st.divider()
    st.caption("HCL Hackathon 2026")


# -------------------- HERO --------------------

st.markdown(
    """
    <div class="hero">
        <h1>📊 ITLens AI</h1>
        <p><b>Annual Report Intelligence & Comparison Platform</b></p>
        <p>Explore financial performance, compare companies and ask questions
        using evidence from annual reports.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# -------------------- TOP LEVEL TABS --------------------

overview_tab, comparison_tab, assistant_tab, library_tab = st.tabs(
    [
        "🏠 Overview",
        "📈 Interactive Dashboard",
        "🤖 AI Report Assistant",
        "📂 Report Library",
    ]
)


# ============================================================
# OVERVIEW
# ============================================================

with overview_tab:
    st.markdown(
        '<div class="section-title">Your annual report workspace</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">A single place to explore company data, '
        'trace report evidence and query annual reports.</div>',
        unsafe_allow_html=True,
    )

    statuses = report_status()
    report_count = sum(statuses.values())
    financial_df = st.session_state.financial_df

    metric_count = (
        financial_df["metric"].nunique()
        if isinstance(financial_df, pd.DataFrame)
        else 0
    )
    record_count = (
        len(financial_df)
        if isinstance(financial_df, pd.DataFrame)
        else 0
    )
    year_count = (
        financial_df["financial_year"].nunique()
        if isinstance(financial_df, pd.DataFrame)
        else 0
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Companies in scope", "3", "TCS · Infosys · HCLTech")
    m2.metric("Reports extracted", f"{report_count}/3")
    m3.metric("Financial metrics loaded", metric_count)
    m4.metric("Financial data records", record_count)

    st.markdown("### Platform modules")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="mini-card"><h4>📄 Report ingestion</h4>'
            '<p>Upload PDF reports and extract page-wise text with source metadata.</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="mini-card"><h4>📈 Interactive analytics</h4>'
            '<p>Compare verified financial figures using filters and interactive charts.</p></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="mini-card"><h4>🤖 Evidence-based Q&A</h4>'
            '<p>Retrieve report passages and generate answers with company and page citations.</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Data readiness")
    report_rows = [
        {
            "Company report": filename,
            "Extraction status": "Ready" if exists else "Not extracted",
        }
        for filename, exists in statuses.items()
    ]
    st.dataframe(
        pd.DataFrame(report_rows),
        use_container_width=True,
        hide_index=True,
    )

    if not isinstance(financial_df, pd.DataFrame):
        st.info(
            "To populate the financial charts, open Interactive Dashboard and upload "
            "a CSV containing verified report figures. No sample or fabricated values "
            "are displayed as company results."
        )
    else:
        st.success(
            f"Financial dataset is loaded with {record_count} records across "
            f"{year_count} financial year(s)."
        )


# ============================================================
# INTERACTIVE FINANCIAL DASHBOARD
# ============================================================

with comparison_tab:
    st.markdown(
        '<div class="section-title">Financial comparison dashboard</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">Filter the data, switch chart types, '
        'compare companies and trace every displayed figure to its report page.</div>',
        unsafe_allow_html=True,
    )

    with st.expander("📥 Upload financial data / download CSV template", expanded=True):
        st.write(
            "Upload verified figures extracted from annual reports. "
            "Each row should represent one company's metric for one financial year."
        )

        template_df = pd.DataFrame(
            {
                "company": ["TCS", "Infosys", "HCLTech"],
                "financial_year": ["FY2026", "FY2026", "FY2026"],
                "metric": ["Revenue", "Revenue", "Revenue"],
                "value": ["replace_with_verified_value"] * 3,
                "unit": ["INR crore"] * 3,
                "page": ["replace_with_pdf_page"] * 3,
            }
        )
        st.download_button(
            "⬇️ Download CSV template",
            data=template_df.to_csv(index=False),
            file_name="itlens_financial_data_template.csv",
            mime="text/csv",
        )
        st.caption(
            "Replace the example text with actual numeric values and page numbers "
            "before uploading. Template rows are not real company data."
        )

        csv_upload = st.file_uploader(
            "Choose financial data CSV",
            type=["csv"],
            key="financial_data_upload",
        )

        if csv_upload is not None:
            try:
                new_df = load_financial_csv(csv_upload)
                st.session_state.financial_df = new_df
                st.success(
                    f"Successfully loaded {len(new_df)} valid financial records."
                )
            except Exception as exc:
                st.error(f"CSV validation failed: {exc}")

        if isinstance(st.session_state.financial_df, pd.DataFrame):
            if st.button("Clear loaded financial dataset"):
                st.session_state.financial_df = None
                st.rerun()

    financial_data = st.session_state.financial_df

    if not isinstance(financial_data, pd.DataFrame) or financial_data.empty:
        st.markdown("### Dashboard preview")
        st.info(
            "Your chart workspace is ready. Upload a verified CSV above to render "
            "the actual company comparison charts. The app intentionally does not "
            "invent revenue, profit or margin figures."
        )

        empty_a, empty_b, empty_c = st.columns(3)
        empty_a.metric("Bar comparison", "Awaiting data")
        empty_b.metric("Yearly trend", "Awaiting data")
        empty_c.metric("Source traceability", "PDF page column required")

        st.markdown("**CSV columns required**")
        st.code(
            "company, financial_year, metric, value, unit, page",
            language="text",
        )

    else:
        # Filters
        all_metrics = sorted(financial_data["metric"].unique().tolist())
        all_years = sorted(financial_data["financial_year"].unique().tolist())
        all_companies = sorted(financial_data["company"].unique().tolist())

        f1, f2, f3 = st.columns([1.2, 1, 1.4])
        with f1:
            selected_metric = st.selectbox(
                "Select financial metric",
                all_metrics,
                key="dashboard_metric",
            )
        with f2:
            selected_year = st.selectbox(
                "Select financial year",
                all_years,
                key="dashboard_year",
            )
        with f3:
            selected_companies = st.multiselect(
                "Compare companies",
                all_companies,
                default=all_companies,
                key="dashboard_companies",
            )

        filtered = make_chart_data(
            financial_data,
            selected_metric,
            selected_year,
            selected_companies,
        )

        if filtered.empty:
            st.warning("No records match these filters. Try another metric or year.")
        else:
            unique_units = filtered["unit"].dropna().unique().tolist()
            duplicate_company = filtered["company"].duplicated().any()

            # KPI metrics
            st.markdown("### At-a-glance comparison")
            kpi_cols = st.columns(max(1, min(3, len(filtered))))
            for i, (_, row) in enumerate(filtered.head(3).iterrows()):
                with kpi_cols[i]:
                    st.metric(
                        label=row["company"],
                        value=f"{row['value']:,.2f}",
                        help=f"{selected_metric} · {selected_year} · {row['unit']}",
                    )

            if len(unique_units) != 1:
                st.error(
                    "The selected records contain different units. "
                    "Normalize the units before comparing them in one chart."
                )
            elif duplicate_company:
                st.warning(
                    "There are multiple rows for at least one company for this metric/year. "
                    "Check whether the rows use different reporting bases or are duplicates. "
                    "The chart is suppressed to avoid misleading aggregation."
                )
            else:
                unit = unique_units[0]
                st.markdown("### 📊 Visual comparison")

                chart_col, type_col = st.columns([2, 1])
                with chart_col:
                    chart_type = st.selectbox(
                        "Choose visualization",
                        [
                            "Bar chart",
                            "Horizontal bar chart",
                            "Donut chart",
                            "Treemap",
                        ],
                        key="financial_chart_type",
                    )
                with type_col:
                    show_values = st.toggle(
                        "Show values on chart",
                        value=True,
                        key="show_chart_values",
                    )

                if chart_type == "Bar chart":
                    fig = px.bar(
                        filtered,
                        x="company",
                        y="value",
                        color="company",
                        text="value" if show_values else None,
                        title=f"{selected_metric} comparison · {selected_year}",
                        labels={"value": f"Value ({unit})", "company": "Company"},
                        hover_data=["page", "unit"],
                    )
                    if show_values:
                        fig.update_traces(texttemplate="%{text:,.2f}", textposition="outside")
                elif chart_type == "Horizontal bar chart":
                    fig = px.bar(
                        filtered,
                        x="value",
                        y="company",
                        color="company",
                        orientation="h",
                        text="value" if show_values else None,
                        title=f"{selected_metric} comparison · {selected_year}",
                        labels={"value": f"Value ({unit})", "company": "Company"},
                        hover_data=["page", "unit"],
                    )
                    if show_values:
                        fig.update_traces(texttemplate="%{text:,.2f}", textposition="outside")
                elif chart_type == "Donut chart":
                    fig = px.pie(
                        filtered,
                        names="company",
                        values="value",
                        hole=0.48,
                        title=f"{selected_metric} share · {selected_year}",
                        hover_data=["page", "unit"],
                    )
                    if show_values:
                        fig.update_traces(textinfo="label+percent+value")
                else:
                    fig = px.treemap(
                        filtered,
                        path=["company"],
                        values="value",
                        title=f"{selected_metric} distribution · {selected_year}",
                        hover_data=["page", "unit"],
                    )

                fig = chart_theme(fig, 460)
                st.plotly_chart(fig, use_container_width=True)

                # Year trend
                trend = financial_data[
                    (financial_data["metric"] == selected_metric)
                    & (financial_data["company"].isin(selected_companies))
                ].copy()

                if trend["financial_year"].nunique() > 1:
                    st.markdown("### 📈 Financial trend across years")
                    trend_units = trend["unit"].dropna().unique().tolist()
                    if len(trend_units) == 1 and not trend.duplicated(
                        subset=["company", "financial_year"]
                    ).any():
                        trend_fig = px.line(
                            trend,
                            x="financial_year",
                            y="value",
                            color="company",
                            markers=True,
                            title=f"{selected_metric} trend by company",
                            labels={
                                "financial_year": "Financial year",
                                "value": f"Value ({trend_units[0]})",
                            },
                            hover_data=["page", "unit"],
                        )
                        trend_fig = chart_theme(trend_fig, 420)
                        st.plotly_chart(trend_fig, use_container_width=True)
                    else:
                        st.warning(
                            "Trend chart requires one common unit and one record "
                            "per company per financial year."
                        )

                # Source traceability
                with st.expander("🔎 View source pages and underlying values", expanded=True):
                    render_source_table(filtered)
                    st.caption(
                        "PDF page numbers are taken from your CSV. Verify that each "
                        "page reference points to the original annual report."
                    )

                # Download filtered rows
                st.download_button(
                    "⬇️ Download filtered comparison",
                    data=filtered.to_csv(index=False),
                    file_name="itlens_filtered_comparison.csv",
                    mime="text/csv",
                )

        # Optional data explorer
        with st.expander("🧾 Explore all uploaded financial records"):
            render_source_table(financial_data)


# ============================================================
# AI REPORT ASSISTANT
# ============================================================

with assistant_tab:
    st.markdown(
        '<div class="section-title">AI annual report assistant</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">Ask questions grounded in the indexed '
        'annual reports. Retrieved evidence is available below each answer.</div>',
        unsafe_allow_html=True,
    )

    if rag_index_ready():
        st.success("Annual report search index is ready.")
    else:
        st.warning(
            "The report index is not available yet. Extract the three FY2026 reports "
            "in Report Library and build the index."
        )

    sample_questions = [
        "What was the consolidated revenue for FY2026?",
        "What are the key business segments mentioned in the reports?",
        "What is the employee headcount reported by each company?",
    ]
    with st.expander("💡 Example questions"):
        for sample in sample_questions:
            st.markdown(f"• {sample}")

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask about TCS, Infosys or HCLTech annual reports...",
        disabled=not rag_index_ready(),
    )

    if question:
        st.session_state.chat_messages.append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching report passages and preparing cited answer..."):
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

                    with st.expander("📚 Retrieved report evidence", expanded=True):
                        if retrieved_results:
                            for idx, item in enumerate(retrieved_results, start=1):
                                st.markdown(
                                    f"**{idx}. {item.get('company', 'Unknown')}** "
                                    f"— {item.get('report_name', 'Annual Report')}"
                                )
                                st.caption(
                                    f"Financial year: {item.get('financial_year', 'Unknown')} "
                                    f"| PDF page: {item.get('page_number', 'Unknown')} "
                                    f"| Retrieval score: "
                                    f"{item.get('similarity_score', 0):.3f}"
                                )
                                st.write(item.get("text", ""))
                                st.divider()
                        else:
                            st.write("No report passages were retrieved.")

                    st.session_state.chat_messages.append(
                        {"role": "assistant", "content": answer}
                    )
                except Exception as exc:
                    error_text = (
                        f"Unable to generate an answer: {exc}\n\n"
                        "Check the FAISS index files and GROQ_API_KEY configuration."
                    )
                    st.error(error_text)
                    st.session_state.chat_messages.append(
                        {"role": "assistant", "content": error_text}
                    )

    if st.button("🧹 Clear conversation"):
        st.session_state.chat_messages = []
        st.rerun()


# ============================================================
# REPORT LIBRARY — EXISTING PDF EXTRACTION + INDEX BUILDER
# ============================================================

with library_tab:
    st.markdown(
        '<div class="section-title">Annual report library</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">Upload PDFs, extract page-wise text and '
        'build the searchable report index.</div>',
        unsafe_allow_html=True,
    )

    st.info(
        "Your current src/build_index.py is configured for these exact files: "
        "TCS_FY2026_pages.jsonl, Infosys_FY2026_pages.jsonl and "
        "HCLTech_FY2026_pages.jsonl. Use FY2026 for each report."
    )

    with st.container():
        left, right = st.columns(2)
        with left:
            selected_company = st.selectbox(
                "Company",
                COMPANIES,
                key="upload_company",
            )
        with right:
            selected_year = st.text_input(
                "Financial year",
                value="FY2026",
                key="upload_financial_year",
            )

        pdf_file = st.file_uploader(
            "Upload annual report PDF",
            type=["pdf"],
            key="upload_report_pdf",
        )

        if pdf_file is not None:
            st.caption(
                f"{pdf_file.name} · {pdf_file.size / (1024 * 1024):.2f} MB"
            )

        if st.button(
            "⚙️ Extract report text",
            type="primary",
            use_container_width=True,
            disabled=pdf_file is None,
        ):
            if not selected_year.strip():
                st.error("Please enter the financial year.")
            else:
                try:
                    with st.spinner("Extracting report pages..."):
                        extraction_result = extract_pdf(
                            pdf_file,
                            selected_company,
                            selected_year.strip(),
                        )

                    st.success("PDF extraction completed.")
                    r1, r2 = st.columns(2)
                    r1.metric(
                        "Total PDF pages",
                        extraction_result["total_pdf_pages"],
                    )
                    r2.metric(
                        "Pages with extracted text",
                        extraction_result["extracted_pages"],
                    )
                    st.code(extraction_result["output_path"])

                    st.session_state.extraction_history.append(
                        {
                            "Company": selected_company,
                            "Financial year": selected_year.strip(),
                            "PDF file": pdf_file.name,
                            "Total pages": extraction_result["total_pdf_pages"],
                            "Text pages": extraction_result["extracted_pages"],
                        }
                    )
                except Exception as exc:
                    st.error(f"PDF extraction failed: {exc}")

    st.markdown("### Required reports")
    current_status = report_status()
    for filename, exists in current_status.items():
        st.write(
            f"{'🟢' if exists else '⚪'} `{filename}` — "
            f"{'Extracted' if exists else 'Waiting for extraction'}"
        )

    all_reports_ready = all(current_status.values())
    if st.button(
        "🧠 Build / refresh RAG index",
        type="primary",
        use_container_width=True,
        disabled=not all_reports_ready,
    ):
        try:
            with st.spinner(
                "Creating embeddings and building the FAISS index. "
                "The first run may take several minutes..."
            ):
                build_index()
            st.cache_resource.clear()
            st.success("RAG index built. Open AI Report Assistant to ask questions.")
            st.rerun()
        except Exception as exc:
            st.error(f"Index building failed: {exc}")

    if st.session_state.extraction_history:
        st.markdown("### Recent extraction activity")
        st.dataframe(
            pd.DataFrame(st.session_state.extraction_history),
            use_container_width=True,
            hide_index=True,
        )


# -------------------- FOOTER --------------------

st.divider()
st.markdown(
    """
    <div style="text-align:center; color:#64748b; padding:10px;">
        <b>ITLens AI</b> · Annual Report Intelligence & Comparison Platform<br>
        <small>HCL Hackathon 2026</small>
    </div>
    """,
    unsafe_allow_html=True,
)
