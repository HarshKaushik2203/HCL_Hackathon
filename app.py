import streamlit as st
import pandas as pd
import plotly.express as px
from src.extract_reports import extract_pdf


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ITLens AI | Annual Report Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# 2. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #f6f8fc;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    .hero {
        padding: 25px 30px;
        border-radius: 16px;
        background: linear-gradient(110deg, #102a43, #176b87);
        color: white;
        margin-bottom: 22px;
    }

    .hero h1 {
        color: white;
        font-size: 34px;
        margin-bottom: 5px;
    }

    .hero p {
        color: #d9edf5;
        font-size: 15px;
        margin-bottom: 0;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #e7edf4;
        padding: 16px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(20, 40, 70, 0.04);
    }

    .section-heading {
        color: #17324d;
        font-size: 22px;
        font-weight: 700;
        margin-top: 12px;
        margin-bottom: 10px;
    }

    .small-note {
        color: #64748b;
        font-size: 13px;
    }

    div.stButton > button {
        border-radius: 9px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. SESSION STATE
# --------------------------------------------------

if "extraction_history" not in st.session_state:
    st.session_state.extraction_history = []

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []


# --------------------------------------------------
# 4. SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.title("📊 ITLens AI")
    st.caption("Annual Report Intelligence Platform")
    st.divider()

    st.markdown("### Navigation")
    st.markdown("""
    - 📌 Overview
    - 📈 Company Comparison
    - 🤖 AI Report Assistant
    - 📂 Report Library
    """)

    st.divider()

    st.markdown("### Companies")
    st.write("• TCS")
    st.write("• Infosys")
    st.write("• HCLTech")

    st.divider()
    st.caption("HCL Hackathon Project | 2026")


# --------------------------------------------------
# 5. HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>📊 ITLens AI</h1>
    <p>Annual Report Intelligence & Comparison Platform</p>
    <p>Explore financial performance and ask questions using
    evidence from company annual reports.</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 6. LOAD FINANCIAL DATA
# --------------------------------------------------

st.markdown("### 📥 Financial Data")

st.caption(
    "Upload a structured CSV containing financial figures extracted "
    "from the annual reports. Charts will use only the uploaded data."
)

with st.expander("View required CSV format"):
    st.write(
        "Your CSV should contain these columns: "
        "company, financial_year, metric, value, unit, page"
    )

    template = pd.DataFrame({
        "company": ["TCS", "Infosys", "HCLTech"],
        "financial_year": ["FY2026", "FY2026", "FY2026"],
        "metric": ["Revenue", "Revenue", "Revenue"],
        "value": [0, 0, 0],
        "unit": ["INR crore", "INR crore", "INR crore"],
        "page": [0, 0, 0]
    })

    st.dataframe(template, use_container_width=True, hide_index=True)

    st.download_button(
        "⬇️ Download CSV Template",
        data=template.to_csv(index=False),
        file_name="itlens_financial_data_template.csv",
        mime="text/csv"
    )

financial_csv = st.file_uploader(
    "Upload extracted financial data (CSV)",
    type=["csv"],
    key="financial_csv"
)

financial_data = None

if financial_csv is not None:
    try:
        financial_data = pd.read_csv(financial_csv)

        required_columns = {
            "company", "financial_year", "metric",
            "value", "unit", "page"
        }

        if not required_columns.issubset(financial_data.columns):
            st.error(
                "CSV format is incorrect. Please use the required "
                "columns shown above."
            )
            financial_data = None
        else:
            financial_data["value"] = pd.to_numeric(
                financial_data["value"], errors="coerce"
            )
            financial_data["page"] = pd.to_numeric(
                financial_data["page"], errors="coerce"
            )

            financial_data = financial_data.dropna(
                subset=["company", "financial_year", "metric", "value"]
            )

            st.success(
                f"Loaded {len(financial_data)} financial records."
            )

    except Exception as error:
        st.error(f"Unable to read CSV: {error}")


# --------------------------------------------------
# 7. MAIN TABS
# --------------------------------------------------

overview_tab, comparison_tab, assistant_tab, library_tab = st.tabs([
    "🏠 Overview",
    "📈 Company Comparison",
    "🤖 AI Assistant",
    "📂 Report Library"
])


# --------------------------------------------------
# 8. OVERVIEW TAB
# --------------------------------------------------

with overview_tab:

    st.markdown('<div class="section-heading">Platform Overview</div>',
                unsafe_allow_html=True)

    if financial_data is not None and not financial_data.empty:

        companies_count = financial_data["company"].nunique()
        metrics_count = financial_data["metric"].nunique()
        years_count = financial_data["financial_year"].nunique()
        records_count = len(financial_data)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Companies", companies_count)
        c2.metric("Financial Metrics", metrics_count)
        c3.metric("Financial Years", years_count)
        c4.metric("Data Records", records_count)

        st.markdown("#### 📊 Available Financial Data")

        st.dataframe(
            financial_data,
            use_container_width=True,
            hide_index=True
        )

    else:
        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Target Companies", "3")
        c2.metric("Financial Metrics", "—")
        c3.metric("Reports Processed", len(
            st.session_state.extraction_history
        ))
        c4.metric("Data Records", "—")

        st.info(
            "Upload your extracted financial data CSV above to populate "
            "the dashboard with real financial figures and charts."
        )

    st.markdown("#### 🚀 What you can do with ITLens AI")

    feature1, feature2, feature3 = st.columns(3)

    with feature1:
        st.markdown("### 📈")
        st.markdown("**Financial Analysis**")
        st.write(
            "Compare revenue, profit, margins and other financial "
            "indicators across companies."
        )

    with feature2:
        st.markdown("### 📊")
        st.markdown("**Interactive Visualizations**")
        st.write(
            "Explore financial trends using interactive charts "
            "and graphs."
        )

    with feature3:
        st.markdown("### 🤖")
        st.markdown("**AI Report Assistant**")
        st.write(
            "Ask questions about annual reports and get "
            "evidence-backed answers."
        )


# --------------------------------------------------
# 9. COMPANY COMPARISON TAB
# --------------------------------------------------

with comparison_tab:

    st.markdown(
        '<div class="section-heading">Financial Performance Comparison</div>',
        unsafe_allow_html=True
    )

    if financial_data is None or financial_data.empty:
        st.warning(
            "Upload a valid financial data CSV above to generate "
            "company comparison charts."
        )

    else:
        available_companies = sorted(
            financial_data["company"].dropna().unique().tolist()
        )

        available_metrics = sorted(
            financial_data["metric"].dropna().unique().tolist()
        )

        available_years = sorted(
            financial_data["financial_year"].dropna().unique().tolist()
        )

        f1, f2, f3 = st.columns(3)

        with f1:
            selected_metric = st.selectbox(
                "Select Financial Metric",
                available_metrics
            )

        with f2:
            selected_year = st.selectbox(
                "Select Financial Year",
                available_years
            )

        with f3:
            selected_companies = st.multiselect(
                "Select Companies",
                available_companies,
                default=available_companies
            )

        chart_data = financial_data[
            (financial_data["metric"] == selected_metric)
            & (financial_data["financial_year"] == selected_year)
            & (financial_data["company"].isin(selected_companies))
        ].copy()

        if chart_data.empty:
            st.warning("No matching financial records were found.")

        else:
            units = chart_data["unit"].dropna().unique()

            if len(units) > 1:
                st.warning(
                    "The selected records use different units. "
                    "Do not compare them until the units are normalized."
                )

            else:
                unit_label = units[0] if len(units) else ""

                st.markdown("#### Company-wise Comparison")

                fig = px.bar(
                    chart_data,
                    x="company",
                    y="value",
                    color="company",
                    text="value",
                    title=f"{selected_metric} Comparison — {selected_year}",
                    labels={
                        "company": "Company",
                        "value": f"Value ({unit_label})"
                    },
                    hover_data=["page", "unit"]
                )

                fig.update_traces(textposition="outside")
                fig.update_layout(
                    template="plotly_white",
                    showlegend=False,
                    height=430,
                    margin=dict(l=20, r=20, t=65, b=20)
                )

                st.plotly_chart(fig, use_container_width=True)

                st.markdown("#### 📉 Financial Data Table")

                st.dataframe(
                    chart_data[
                        ["company", "financial_year", "metric",
                         "value", "unit", "page"]
                    ],
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Use the page column to trace each figure back "
                    "to its annual report."
                )

                # Trend chart when multiple years are available
                trend_data = financial_data[
                    (financial_data["metric"] == selected_metric)
                    & (financial_data["company"].isin(selected_companies))
                ].copy()

                if trend_data["financial_year"].nunique() > 1:
                    st.markdown("#### 📈 Year-wise Financial Trend")

                    trend_fig = px.line(
                        trend_data,
                        x="financial_year",
                        y="value",
                        color="company",
                        markers=True,
                        title=f"{selected_metric} Trend Across Financial Years",
                        labels={
                            "financial_year": "Financial Year",
                            "value": f"Value ({unit_label})"
                        },
                        hover_data=["page", "unit"]
                    )

                    trend_fig.update_layout(
                        template="plotly_white",
                        height=430
                    )

                    st.plotly_chart(
                        trend_fig,
                        use_container_width=True
                    )

                csv_data = chart_data.to_csv(index=False)

                st.download_button(
                    "⬇️ Download Comparison Data",
                    data=csv_data,
                    file_name="itlens_comparison.csv",
                    mime="text/csv"
                )


# --------------------------------------------------
# 10. AI ASSISTANT TAB
# --------------------------------------------------

with assistant_tab:

    st.markdown(
        '<div class="section-heading">🤖 AI Annual Report Assistant</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Ask questions about TCS, Infosys and HCLTech annual reports."
    )

    st.info(
        "The chatbot interface is ready, but the RAG/LLM backend "
        "still needs to be connected."
    )

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask something about the annual reports..."
    )

    if question:
        st.session_state.chat_messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            st.markdown(
                "The report assistant backend is not connected yet. "
                "Once integrated, this section will answer using "
                "annual report evidence and page citations."
            )

        st.session_state.chat_messages.append({
            "role": "assistant",
            "content": (
                "The report assistant backend is not connected yet. "
                "Once integrated, this section will answer using "
                "annual report evidence and page citations."
            )
        })


# --------------------------------------------------
# 11. REPORT LIBRARY TAB
# --------------------------------------------------

with library_tab:

    st.markdown(
        '<div class="section-heading">📂 Annual Report Library</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a company's annual report PDF and extract its pages."
    )

    company = st.selectbox(
        "Select Company",
        ["TCS", "Infosys", "HCLTech"],
        key="pdf_company"
    )

    financial_year = st.text_input(
        "Financial Year",
        placeholder="Example: FY2026",
        key="pdf_year"
    )

    uploaded_file = st.file_uploader(
        "Upload Annual Report PDF",
        type=["pdf"],
        key="annual_report_pdf"
    )

    if uploaded_file is not None:

        st.success(f"Selected file: {uploaded_file.name}")

        st.caption(
            f"File size: {uploaded_file.size / (1024 * 1024):.2f} MB"
        )

        if st.button("⚙️ Extract PDF Text", use_container_width=True):

            if not financial_year.strip():
                st.warning("Please enter the financial year.")

            else:
                with st.spinner("Extracting annual report pages..."):

                    try:
                        result = extract_pdf(
                            uploaded_file,
                            company,
                            financial_year.strip()
                        )

                        st.success("PDF extraction completed successfully!")

                        m1, m2 = st.columns(2)

                        m1.metric(
                            "Total PDF Pages",
                            result["total_pdf_pages"]
                        )

                        m2.metric(
                            "Pages With Extracted Text",
                            result["extracted_pages"]
                        )

                        st.markdown("#### Extraction Details")

                        st.write("Company:", company)
                        st.write("Financial Year:", financial_year)
                        st.write("File:", uploaded_file.name)
                        st.write("Output location:")

                        st.code(result["output_path"])

                        st.session_state.extraction_history.append({
                            "Company": company,
                            "Financial Year": financial_year,
                            "File Name": uploaded_file.name,
                            "Total Pages": result["total_pdf_pages"],
                            "Extracted Pages": result["extracted_pages"],
                            "Output Path": result["output_path"]
                        })

                    except Exception as error:
                        st.error(f"PDF extraction failed: {error}")

    st.divider()

    st.markdown("#### Previously Processed Reports")

    if st.session_state.extraction_history:

        history_df = pd.DataFrame(
            st.session_state.extraction_history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.caption("No reports have been processed in this session yet.")


# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748b; padding:10px;">
        <b>ITLens AI</b> | Annual Report Intelligence & Comparison Platform
        <br>
        <small>HCL Hackathon 2026</small>
    </div>
    """,
    unsafe_allow_html=True
)
