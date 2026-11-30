import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.extract_reports import extract_pdf
from src.build_index import build_index
from src.qa import ask_question, load_groq_client, load_vector_database


# ============================================================
# ITLENS AI — INTERACTIVE STREAMLIT FRONTEND
# Backend functions preserved:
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
COMPANY_COLORS = {"TCS": "#1d4ed8", "Infosys": "#0d9488", "HCLTech": "#f59e0b"}
EXPECTED_REPORTS = [
    "TCS_FY2026_pages.jsonl",
    "Infosys_FY2026_pages.jsonl",
    "HCLTech_FY2026_pages.jsonl",
]
REQUIRED_CSV_COLUMNS = ["company", "financial_year", "metric", "value", "unit", "page"]

# Built-in reference figures so charts always render (rounded, from publicly
# reported annual results). Upload your own CSV to replace them with figures
# verified against the PDFs (including page numbers).
REFERENCE_ROWS = [
    # company, year, metric, value, unit
    ("TCS", "FY2024", "Revenue", 240893, "INR crore"),
    ("TCS", "FY2025", "Revenue", 255324, "INR crore"),
    ("Infosys", "FY2024", "Revenue", 153670, "INR crore"),
    ("Infosys", "FY2025", "Revenue", 162990, "INR crore"),
    ("HCLTech", "FY2024", "Revenue", 109913, "INR crore"),
    ("HCLTech", "FY2025", "Revenue", 117055, "INR crore"),
    ("TCS", "FY2024", "Net profit", 45908, "INR crore"),
    ("TCS", "FY2025", "Net profit", 48797, "INR crore"),
    ("Infosys", "FY2024", "Net profit", 26233, "INR crore"),
    ("Infosys", "FY2025", "Net profit", 26750, "INR crore"),
    ("HCLTech", "FY2024", "Net profit", 15702, "INR crore"),
    ("HCLTech", "FY2025", "Net profit", 17390, "INR crore"),
    ("TCS", "FY2024", "Operating margin", 24.6, "%"),
    ("TCS", "FY2025", "Operating margin", 24.3, "%"),
    ("Infosys", "FY2024", "Operating margin", 20.7, "%"),
    ("Infosys", "FY2025", "Operating margin", 21.1, "%"),
    ("HCLTech", "FY2024", "Operating margin", 18.2, "%"),
    ("HCLTech", "FY2025", "Operating margin", 18.3, "%"),
    ("TCS", "FY2024", "Employees", 601546, "headcount"),
    ("TCS", "FY2025", "Employees", 607979, "headcount"),
    ("Infosys", "FY2024", "Employees", 317240, "headcount"),
    ("Infosys", "FY2025", "Employees", 323578, "headcount"),
    ("HCLTech", "FY2024", "Employees", 227481, "headcount"),
    ("HCLTech", "FY2025", "Employees", 223420, "headcount"),
]


def reference_df():
    df = pd.DataFrame(
        REFERENCE_ROWS, columns=["company", "financial_year", "metric", "value", "unit"]
    )
    df["page"] = pd.NA
    return df


# -------------------- PAGE CONFIG --------------------

st.set_page_config(
    page_title="ITLens AI | Annual Report Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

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
    "use_reference": True,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# -------------------- CSS (works with light theme; forced below) --------------------

st.markdown(
    """
    <style>
    .stApp { background: #f3f6fa; color: #0f2a43; }
    .block-container { max-width: 1500px; padding-top: 1.2rem; padding-bottom: 2.5rem; }
    h1, h2, h3, h4, p, span, label, li { color: #0f2a43; }

    section[data-testid="stSidebar"] { background: #0b1f33; }
    section[data-testid="stSidebar"] * { color: #dbe7f3 !important; }

    .hero {
        background: linear-gradient(120deg, #0b1f33 0%, #0f4c5c 55%, #0d9488 100%);
        padding: 32px 38px; border-radius: 22px; margin-bottom: 22px;
        box-shadow: 0 10px 28px rgba(11, 31, 51, .18);
    }
    .hero h1 { color: #fff !important; font-size: 2.4rem; font-weight: 800; margin: 0 0 6px 0; }
    .hero p { color: #d5f5f1 !important; margin: 3px 0; font-size: 1.02rem; }
    .pill {
        display: inline-block; padding: 3px 12px; border-radius: 99px; margin: 10px 8px 0 0;
        background: rgba(255,255,255,.14); color: #fff !important; font-size: .8rem; font-weight: 600;
    }

    .section-title { color: #0f2a43; font-size: 1.45rem; font-weight: 750; margin: 6px 0 4px 0; }
    .section-subtitle { color: #5b6b7c; font-size: .93rem; margin-bottom: 16px; }

    .kpi {
        background: #fff; border: 1px solid #e3ebf3; border-radius: 16px;
        padding: 16px 18px; box-shadow: 0 3px 14px rgba(15, 40, 70, .06);
        border-left: 6px solid var(--c, #0d9488);
    }
    .kpi .lbl { color: #5b6b7c !important; font-size: .82rem; font-weight: 600; }
    .kpi .val { color: #0f2a43 !important; font-size: 1.7rem; font-weight: 800; line-height: 1.2; }
    .kpi .sub { color: #0d9488 !important; font-size: .82rem; font-weight: 600; }

    div[data-testid="stMetric"] {
        background: #fff; border: 1px solid #e3ebf3; border-radius: 14px;
        padding: 14px 16px; box-shadow: 0 3px 12px rgba(15, 40, 70, .05);
    }
    div[data-testid="stMetricLabel"] p { color: #5b6b7c !important; }
    div[data-testid="stMetricValue"] { color: #0f2a43 !important; }

    div.stButton > button, div.stDownloadButton > button {
        border-radius: 10px; font-weight: 650; min-height: 2.6rem;
    }
    div[data-testid="stTabs"] button { font-weight: 650; font-size: 1rem; }
    div[data-testid="stPlotlyChart"] {
        background: #fff; border: 1px solid #e3ebf3; border-radius: 16px;
        padding: 8px; box-shadow: 0 3px 14px rgba(15, 40, 70, .05);
    }
    .mini-card {
        background: #fff; border: 1px solid #e3ebf3; border-radius: 14px;
        padding: 17px; min-height: 120px;
    }
    .mini-card h4 { color: #0f2a43; margin: 0 0 8px 0; }
    .mini-card p { color: #5b6b7c; margin: 0; font-size: .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------- HELPERS --------------------

def report_status():
    return {f: (PROCESSED_DIR / f).exists() for f in EXPECTED_REPORTS}


def rag_index_ready():
    return (VECTOR_DIR / "index.faiss").exists() and (VECTOR_DIR / "metadata.json").exists()


@st.cache_resource(show_spinner=False)
def get_rag_resources():
    index, metadata, embedding_model = load_vector_database()
    client = load_groq_client()
    return index, metadata, embedding_model, client


def load_financial_csv(uploaded_file):
    df = pd.read_csv(uploaded_file)
    missing = set(REQUIRED_CSV_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))

    df = df[REQUIRED_CSV_COLUMNS].copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["page"] = pd.to_numeric(df["page"], errors="coerce")
    df = df.dropna(subset=["company", "financial_year", "metric", "value", "page"])
    for col in ["company", "financial_year", "metric", "unit"]:
        df[col] = df[col].astype(str).str.strip()
    df = df[df["company"].isin(COMPANIES)]
    df = df[(df["metric"] != "") & (df["unit"] != "") & (df["financial_year"] != "")]
    if df.empty:
        raise ValueError("No valid rows found. Check company names, values and required columns.")
    return df


def get_active_df():
    """Uploaded CSV wins; otherwise built-in reference data (if enabled)."""
    uploaded = st.session_state.financial_df
    if isinstance(uploaded, pd.DataFrame) and not uploaded.empty:
        return uploaded, "Your uploaded CSV"
    if st.session_state.use_reference:
        return reference_df(), "Built-in reference figures"
    return None, None


def fmt(value, unit):
    if unit == "%":
        return f"{value:.1f}%"
    if unit == "headcount":
        return f"{value:,.0f}"
    return f"₹{value:,.0f} Cr"


def style_fig(fig, height=420, title=None):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=60, b=20),
        font=dict(family="Inter, Segoe UI, sans-serif", color="#0f2a43"),
        title=dict(text=title, x=0.02, font=dict(size=17)) if title else None,
        legend_title_text="Company",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(font_size=13),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#e8eef5")
    return fig


def bar_fig(df, metric, year, companies, show_values=True, horizontal=False, height=400):
    sub = df[
        (df["metric"] == metric) & (df["financial_year"] == year) & (df["company"].isin(companies))
    ].copy()
    if sub.empty:
        return None
    unit = sub["unit"].iloc[0]
    sub["label"] = sub["value"].apply(lambda v: fmt(v, unit))
    kwargs = dict(
        color="company",
        color_discrete_map=COMPANY_COLORS,
        text="label" if show_values else None,
        category_orders={"company": COMPANIES},
    )
    if horizontal:
        fig = px.bar(sub, x="value", y="company", orientation="h", **kwargs)
    else:
        fig = px.bar(sub, x="company", y="value", **kwargs)
    fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
    fig.update_layout(showlegend=False, bargap=0.35)
    if horizontal:
        fig.update_xaxes(title=unit)
    else:
        fig.update_yaxes(title=unit)
    return style_fig(fig, height, f"{metric} · {year}")


def year_sort(values):
    return sorted(values)


def source_table(df):
    d = df[REQUIRED_CSV_COLUMNS].copy()
    d["page"] = d["page"].apply(lambda p: "—" if pd.isna(p) else str(int(p)))
    d = d.rename(columns={
        "company": "Company", "financial_year": "Financial year", "metric": "Metric",
        "value": "Value", "unit": "Unit", "page": "PDF page",
    })
    st.dataframe(d, use_container_width=True, hide_index=True)


# -------------------- KEYWORD-SEARCH FALLBACK (no FAISS needed) --------------------

GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
STOPWORDS = {
    "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "are", "was", "were",
    "what", "which", "who", "how", "by", "with", "as", "at", "from", "that", "this", "it",
    "its", "be", "has", "have", "had", "do", "does", "did", "each", "their", "about", "me",
    "tell", "give", "show", "please", "can", "you", "all", "any",
}


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and len(t) > 1]


def pages_signature():
    if not PROCESSED_DIR.exists():
        return tuple()
    files = sorted(PROCESSED_DIR.glob("*_pages.jsonl"))
    return tuple((f.name, f.stat().st_mtime) for f in files)


def pages_available():
    return len(pages_signature()) > 0


@st.cache_resource(show_spinner=False)
def build_keyword_index(signature):
    docs = []
    for name, _ in signature:
        parts = name.replace(".jsonl", "").split("_")
        file_company = parts[0]
        file_year = parts[1] if len(parts) > 1 else "Unknown"
        with open(PROCESSED_DIR / name, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = str(rec.get("text") or rec.get("page_text") or rec.get("content") or "")
                if not text.strip():
                    continue
                toks = tokenize(text)
                docs.append({
                    "company": rec.get("company") or file_company,
                    "financial_year": rec.get("financial_year") or file_year,
                    "report_name": rec.get("report_name") or name.replace("_pages.jsonl", " Annual Report"),
                    "page_number": rec.get("page_number") or rec.get("page") or "Unknown",
                    "text": text,
                    "tf": Counter(toks),
                    "len": max(1, len(toks)),
                })
    doc_freq = Counter()
    for d in docs:
        doc_freq.update(d["tf"].keys())
    avg_len = sum(d["len"] for d in docs) / max(1, len(docs))
    return {"docs": docs, "df": doc_freq, "avg": avg_len}


def keyword_search(question, per_company=3):
    idx = build_keyword_index(pages_signature())
    docs, n = idx["docs"], len(idx["docs"])
    q_tokens = tokenize(question)
    if not q_tokens or n == 0:
        return []

    low = question.lower()
    mentioned = [c for c in COMPANIES if c.lower() in low or (c == "HCLTech" and "hcl" in low)]
    available = sorted({d["company"] for d in docs})
    targets = [c for c in (mentioned or available) if c in available] or available

    scored = []
    for d in docs:
        if d["company"] not in targets:
            continue
        score = 0.0
        for t in q_tokens:
            f = d["tf"].get(t, 0)
            if not f:
                continue
            dfv = idx["df"][t]
            idf = math.log(1 + (n - dfv + 0.5) / (dfv + 0.5))
            score += idf * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * d["len"] / idx["avg"]))
        if score > 0:
            scored.append((score, d))

    results = []
    for comp in targets:
        top = sorted([x for x in scored if x[1]["company"] == comp], key=lambda x: -x[0])[:per_company]
        for s, d in top:
            results.append({
                "company": d["company"],
                "report_name": d["report_name"],
                "financial_year": d["financial_year"],
                "page_number": d["page_number"],
                "similarity_score": s,
                "text": d["text"],
            })
    return results


def answer_with_keyword_search(question):
    results = keyword_search(question)
    if not results:
        return "I couldn't find relevant passages in the extracted reports. Try rephrasing with specific terms (e.g. 'revenue', 'headcount', 'attrition').", []

    try:
        client = load_groq_client()
    except Exception as exc:
        return f"Groq is not configured ({exc}). Showing the most relevant report passages instead.", results

    context = "\n\n".join(
        f"[{r['company']} | {r['financial_year']} | PDF page {r['page_number']}]\n{r['text'][:1800]}"
        for r in results
    )
    system = (
        "You answer questions about company annual reports using ONLY the provided passages. "
        "Cite every fact as (Company, page N). If the passages do not contain the answer, say so. "
        "Never invent numbers."
    )
    try:
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            temperature=0.1,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"},
            ],
        )
        return resp.choices[0].message.content, results
    except Exception as exc:
        return f"AI summarization failed ({exc}). Showing the most relevant report passages instead.", results


# -------------------- SIDEBAR --------------------

with st.sidebar:
    st.markdown("## 📊 ITLens AI")
    st.caption("Annual Report Intelligence")
    st.divider()
    st.markdown("**Companies under analysis**")
    for c in COMPANIES:
        st.markdown(f"• {c}")
    st.divider()
    st.markdown("**Chart data**")
    st.session_state.use_reference = st.toggle(
        "Use built-in reference figures",
        value=st.session_state.use_reference,
        help="Shows charts immediately. An uploaded CSV always takes priority.",
        key="sidebar_use_reference",
    )
    st.divider()
    st.markdown("**System status**")
    statuses = report_status()
    ready = sum(statuses.values())
    st.progress(ready / 3, text=f"{ready}/3 reports extracted")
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
        <p>Compare TCS, Infosys and HCLTech with interactive charts, then ask questions
        answered from the annual reports with page citations.</p>
        <span class="pill">Interactive charts</span>
        <span class="pill">Cited AI answers</span>
        <span class="pill">Source traceability</span>
    </div>
    """,
    unsafe_allow_html=True,
)

data, data_source = get_active_df()

overview_tab, comparison_tab, assistant_tab, library_tab = st.tabs(
    ["🏠 Overview", "📈 Interactive Dashboard", "🤖 AI Report Assistant", "📂 Report Library"]
)


# ============================================================
# OVERVIEW — KPI cards + 4 charts
# ============================================================

with overview_tab:
    st.markdown('<div class="section-title">Company snapshot</div>', unsafe_allow_html=True)

    if data is None:
        st.info("Turn on built-in reference figures in the sidebar or upload a CSV in the Interactive Dashboard tab to see charts.")
    else:
        st.markdown(
            f'<div class="section-subtitle">Data source: <b>{data_source}</b>. '
            "Pick a year to update every chart.</div>",
            unsafe_allow_html=True,
        )
        years = year_sort(data["financial_year"].unique().tolist())
        ov_year = st.select_slider("Financial year", options=years, value=years[-1], key="ov_year")

        # KPI cards: leader per metric
        metrics_order = [m for m in ["Revenue", "Net profit", "Operating margin", "Employees"]
                         if m in data["metric"].unique()]
        kcols = st.columns(max(1, len(metrics_order)))
        for col, m in zip(kcols, metrics_order):
            s = data[(data["metric"] == m) & (data["financial_year"] == ov_year)]
            if s.empty:
                continue
            top = s.loc[s["value"].idxmax()]
            col.markdown(
                f'<div class="kpi" style="--c:{COMPANY_COLORS.get(top["company"], "#0d9488")}">'
                f'<div class="lbl">Highest {m.lower()}</div>'
                f'<div class="val">{fmt(top["value"], top["unit"])}</div>'
                f'<div class="sub">{top["company"]} · {ov_year}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("&nbsp;")
        grid = [m for m in ["Revenue", "Net profit", "Operating margin", "Employees"]
                if m in data["metric"].unique()]
        for i in range(0, len(grid), 2):
            cols = st.columns(2)
            for col, m in zip(cols, grid[i:i + 2]):
                fig = bar_fig(data, m, ov_year, COMPANIES)
                if fig is not None:
                    col.plotly_chart(fig, use_container_width=True, key=f"ov_{m}")
                else:
                    col.info(f"No {m} data for {ov_year}.")

        if len(years) > 1 and "Revenue" in data["metric"].unique():
            rev = data[data["metric"] == "Revenue"]
            fig = px.line(
                rev, x="financial_year", y="value", color="company", markers=True,
                color_discrete_map=COMPANY_COLORS, category_orders={"financial_year": years},
            )
            fig.update_traces(line=dict(width=4), marker=dict(size=10))
            fig.update_yaxes(title=rev["unit"].iloc[0])
            st.plotly_chart(style_fig(fig, 380, "Revenue trend"), use_container_width=True, key="ov_trend")

    st.markdown("### Platform modules")
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="mini-card"><h4>📄 Report ingestion</h4><p>Upload PDF reports and extract page-wise text with source metadata.</p></div>', unsafe_allow_html=True)
    c2.markdown('<div class="mini-card"><h4>📈 Interactive analytics</h4><p>Compare financial figures with filters, bar charts, donuts, treemaps and radar.</p></div>', unsafe_allow_html=True)
    c3.markdown('<div class="mini-card"><h4>🤖 Evidence-based Q&A</h4><p>Retrieve report passages and generate answers with company and page citations.</p></div>', unsafe_allow_html=True)

    st.markdown("### Data readiness")
    st.dataframe(
        pd.DataFrame([
            {"Company report": f, "Extraction status": "Ready" if ok else "Not extracted"}
            for f, ok in report_status().items()
        ]),
        use_container_width=True, hide_index=True,
    )


# ============================================================
# INTERACTIVE DASHBOARD
# ============================================================

with comparison_tab:
    st.markdown('<div class="section-title">Financial comparison dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Filter, switch chart types and compare companies. '
        'Upload a CSV to replace the built-in figures with values verified against the reports.</div>',
        unsafe_allow_html=True,
    )

    with st.expander("📥 Upload financial data / download CSV template", expanded=False):
        template_df = pd.DataFrame({
            "company": ["TCS", "Infosys", "HCLTech"],
            "financial_year": ["FY2026"] * 3,
            "metric": ["Revenue"] * 3,
            "value": ["replace_with_verified_value"] * 3,
            "unit": ["INR crore"] * 3,
            "page": ["replace_with_pdf_page"] * 3,
        })
        st.download_button(
            "⬇️ Download CSV template",
            data=template_df.to_csv(index=False),
            file_name="itlens_financial_data_template.csv",
            mime="text/csv",
            key="dl_template",
        )
        csv_upload = st.file_uploader("Choose financial data CSV", type=["csv"], key="financial_data_upload")
        if csv_upload is not None:
            try:
                new_df = load_financial_csv(csv_upload)
                st.session_state.financial_df = new_df
                st.success(f"Loaded {len(new_df)} valid records. Charts now use your CSV.")
            except Exception as exc:
                st.error(f"CSV validation failed: {exc}")
        if isinstance(st.session_state.financial_df, pd.DataFrame):
            if st.button("Clear uploaded dataset", key="btn_clear_dataset"):
                st.session_state.financial_df = None
                st.rerun()

    data, data_source = get_active_df()

    if data is None:
        st.info("No data yet. Enable built-in reference figures in the sidebar or upload a CSV.")
    else:
        st.caption(f"Data source: **{data_source}**")
        all_metrics = sorted(data["metric"].unique().tolist())
        all_years = year_sort(data["financial_year"].unique().tolist())
        all_companies = [c for c in COMPANIES if c in data["company"].unique()]

        f1, f2, f3 = st.columns([1.2, 1, 1.4])
        sel_metric = f1.selectbox("Financial metric", all_metrics, key="dash_metric")
        sel_year = f2.selectbox("Financial year", all_years, index=len(all_years) - 1, key="dash_year")
        sel_companies = f3.multiselect("Compare companies", all_companies, default=all_companies, key="dash_companies")

        filtered = data[
            (data["metric"] == sel_metric)
            & (data["financial_year"] == sel_year)
            & (data["company"].isin(sel_companies))
        ].copy()

        if filtered.empty:
            st.warning("No records match these filters.")
        else:
            units = filtered["unit"].unique().tolist()
            if len(units) != 1:
                st.error("Selected records have different units. Normalize them before charting.")
            elif filtered["company"].duplicated().any():
                st.warning("Multiple rows exist for one company/metric/year. Chart suppressed to avoid misleading output.")
            else:
                unit = units[0]
                st.markdown("### At-a-glance")
                kc = st.columns(len(filtered))
                for col, (_, r) in zip(kc, filtered.iterrows()):
                    col.markdown(
                        f'<div class="kpi" style="--c:{COMPANY_COLORS.get(r["company"], "#0d9488")}">'
                        f'<div class="lbl">{r["company"]} · {sel_metric}</div>'
                        f'<div class="val">{fmt(r["value"], unit)}</div>'
                        f'<div class="sub">{sel_year}</div></div>',
                        unsafe_allow_html=True,
                    )

                st.markdown("### 📊 Visual comparison")
                o1, o2 = st.columns([2, 1])
                chart_type = o1.selectbox(
                    "Choose visualization",
                    ["Bar chart", "Horizontal bar chart", "Donut chart", "Treemap"],
                    key="chart_type",
                )
                show_vals = o2.toggle("Show values on chart", value=True, key="show_vals")

                if chart_type == "Bar chart":
                    fig = bar_fig(data, sel_metric, sel_year, sel_companies, show_vals, False, 460)
                elif chart_type == "Horizontal bar chart":
                    fig = bar_fig(data, sel_metric, sel_year, sel_companies, show_vals, True, 460)
                elif chart_type == "Donut chart":
                    fig = px.pie(
                        filtered, names="company", values="value", hole=0.5,
                        color="company", color_discrete_map=COMPANY_COLORS,
                    )
                    fig.update_traces(textinfo="label+percent" if show_vals else "none")
                    fig = style_fig(fig, 460, f"{sel_metric} share · {sel_year}")
                else:
                    fig = px.treemap(
                        filtered, path=["company"], values="value",
                        color="company", color_discrete_map=COMPANY_COLORS,
                    )
                    fig = style_fig(fig, 460, f"{sel_metric} distribution · {sel_year}")
                st.plotly_chart(fig, use_container_width=True, key="main_chart")

                # Grouped bar across years
                if len(all_years) > 1:
                    t = data[(data["metric"] == sel_metric) & (data["company"].isin(sel_companies))]
                    if t["unit"].nunique() == 1 and not t.duplicated(subset=["company", "financial_year"]).any():
                        st.markdown("### 📈 Year-over-year view")
                        g1, g2 = st.columns(2)
                        gb = px.bar(
                            t, x="financial_year", y="value", color="company", barmode="group",
                            color_discrete_map=COMPANY_COLORS, category_orders={"financial_year": all_years},
                        )
                        gb.update_yaxes(title=unit)
                        g1.plotly_chart(style_fig(gb, 420, f"{sel_metric}: grouped by year"),
                                        use_container_width=True, key="grouped")
                        ln = px.line(
                            t, x="financial_year", y="value", color="company", markers=True,
                            color_discrete_map=COMPANY_COLORS, category_orders={"financial_year": all_years},
                        )
                        ln.update_traces(line=dict(width=4), marker=dict(size=10))
                        ln.update_yaxes(title=unit)
                        g2.plotly_chart(style_fig(ln, 420, f"{sel_metric}: trend"),
                                        use_container_width=True, key="trend")

                # Radar: relative strength across all metrics
                yr = data[(data["financial_year"] == sel_year) & (data["company"].isin(sel_companies))]
                if yr["metric"].nunique() >= 3:
                    st.markdown("### 🕸️ Overall strength (indexed to best performer = 100)")
                    metrics_r = sorted(yr["metric"].unique().tolist())
                    radar = go.Figure()
                    for comp in sel_companies:
                        vals = []
                        for m in metrics_r:
                            sm = yr[yr["metric"] == m]
                            mx = sm["value"].max()
                            row = sm[sm["company"] == comp]
                            vals.append(float(row["value"].iloc[0]) / mx * 100 if (not row.empty and mx) else 0)
                        radar.add_trace(go.Scatterpolar(
                            r=vals + vals[:1], theta=metrics_r + metrics_r[:1], name=comp,
                            fill="toself", opacity=0.55,
                            line=dict(color=COMPANY_COLORS.get(comp)),
                        ))
                    radar.update_layout(polar=dict(radialaxis=dict(range=[0, 100], gridcolor="#e8eef5")))
                    st.plotly_chart(style_fig(radar, 480, f"Relative performance · {sel_year}"),
                                    use_container_width=True, key="radar")

                with st.expander("🔎 View source pages and underlying values", expanded=False):
                    source_table(filtered)
                    st.caption("Built-in figures have no PDF page. Upload a CSV with page numbers for full traceability.")

                st.download_button(
                    "⬇️ Download filtered comparison",
                    data=filtered.to_csv(index=False),
                    file_name="itlens_filtered_comparison.csv",
                    mime="text/csv",
                    key="dl_filtered",
                )

        with st.expander("🧾 Explore all financial records"):
            source_table(data)


# ============================================================
# AI REPORT ASSISTANT
# ============================================================

with assistant_tab:
    st.markdown('<div class="section-title">AI annual report assistant</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Ask questions grounded in the annual report PDFs. '
        'Retrieved evidence is shown below each answer.</div>',
        unsafe_allow_html=True,
    )

    index_ok = rag_index_ready()
    pages_ok = pages_available()
    can_chat = index_ok or pages_ok

    if index_ok:
        st.success("Full semantic search index is ready.")
    elif pages_ok:
        names = ", ".join(n.replace("_pages.jsonl", "") for n, _ in pages_signature())
        st.info(
            f"Quick-search mode: using extracted pages for {names}. "
            "Build the RAG index in Report Library for better semantic search."
        )
        if all(report_status().values()):
            if st.button("🧠 Build semantic index now", key="btn_build_index_assistant"):
                try:
                    with st.spinner("Building FAISS index. This can take several minutes..."):
                        build_index()
                    st.cache_resource.clear()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Index building failed: {exc}")
    else:
        st.warning(
            "No report data found on this server. Go to **Report Library**, upload a report PDF and click "
            "**Extract report text**. The assistant works as soon as one report is extracted."
        )
        st.caption(
            "Streamlit Cloud forgets uploaded files when the app restarts. To keep them permanently, commit "
            "`data/processed/*_pages.jsonl` and the `vector_store/` folder to your GitHub repo."
        )

    with st.expander("💡 Example questions"):
        for s in [
            "What was the consolidated revenue for FY2026?",
            "What are the key business segments mentioned in the reports?",
            "What is the employee headcount reported by each company?",
        ]:
            st.markdown(f"• {s}")

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask about TCS, Infosys or HCLTech annual reports...",
        disabled=not can_chat,
        key="assistant_chat_input",
    )

    if question:
        st.session_state.chat_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching report passages and preparing cited answer..."):
                try:
                    answer, retrieved_results = None, []
                    if index_ok:
                        try:
                            index, metadata, embedding_model, client = get_rag_resources()
                            answer, retrieved_results = ask_question(
                                question, index, metadata, embedding_model, client
                            )
                        except Exception as rag_exc:
                            if not pages_ok:
                                raise rag_exc
                            st.caption(f"Semantic search unavailable ({rag_exc}); using quick search.")
                    if answer is None:
                        answer, retrieved_results = answer_with_keyword_search(question)

                    st.markdown(answer)

                    with st.expander("📚 Retrieved report evidence", expanded=True):
                        if retrieved_results:
                            for idx_no, item in enumerate(retrieved_results, start=1):
                                st.markdown(
                                    f"**{idx_no}. {item.get('company', 'Unknown')}** "
                                    f"— {item.get('report_name', 'Annual Report')}"
                                )
                                st.caption(
                                    f"Financial year: {item.get('financial_year', 'Unknown')} "
                                    f"| PDF page: {item.get('page_number', 'Unknown')} "
                                    f"| Retrieval score: {item.get('similarity_score', 0):.3f}"
                                )
                                st.write(item.get("text", "")[:1500])
                                st.divider()
                        else:
                            st.write("No report passages were retrieved.")

                    st.session_state.chat_messages.append({"role": "assistant", "content": answer})
                except Exception as exc:
                    error_text = (
                        f"Unable to generate an answer: {exc}\n\n"
                        "Check the report files and GROQ_API_KEY in Streamlit secrets."
                    )
                    st.error(error_text)
                    st.session_state.chat_messages.append({"role": "assistant", "content": error_text})

    if st.button("🧹 Clear conversation", key="btn_clear_chat"):
        st.session_state.chat_messages = []
        st.rerun()


# ============================================================
# REPORT LIBRARY
# ============================================================

with library_tab:
    st.markdown('<div class="section-title">Annual report library</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Upload PDFs, extract page-wise text and build the searchable report index.</div>',
        unsafe_allow_html=True,
    )
    st.info(
        "src/build_index.py expects: TCS_FY2026_pages.jsonl, Infosys_FY2026_pages.jsonl "
        "and HCLTech_FY2026_pages.jsonl. Use FY2026 for each report."
    )

    left, right = st.columns(2)
    upload_company = left.selectbox("Company", COMPANIES, key="upload_company")
    upload_year = right.text_input("Financial year", value="FY2026", key="upload_financial_year")

    pdf_file = st.file_uploader("Upload annual report PDF", type=["pdf"], key="upload_report_pdf")
    if pdf_file is not None:
        st.caption(f"{pdf_file.name} · {pdf_file.size / (1024 * 1024):.2f} MB")

    if st.button("⚙️ Extract report text", type="primary", use_container_width=True, disabled=pdf_file is None, key="btn_extract"):
        if not upload_year.strip():
            st.error("Please enter the financial year.")
        else:
            try:
                with st.spinner("Extracting report pages..."):
                    result = extract_pdf(pdf_file, upload_company, upload_year.strip())
                st.success("PDF extraction completed.")
                r1, r2 = st.columns(2)
                r1.metric("Total PDF pages", result["total_pdf_pages"])
                r2.metric("Pages with extracted text", result["extracted_pages"])
                st.code(result["output_path"])
                st.session_state.extraction_history.append({
                    "Company": upload_company,
                    "Financial year": upload_year.strip(),
                    "PDF file": pdf_file.name,
                    "Total pages": result["total_pdf_pages"],
                    "Text pages": result["extracted_pages"],
                })
            except Exception as exc:
                st.error(f"PDF extraction failed: {exc}")

    st.markdown("### Required reports")
    current_status = report_status()
    for filename, exists in current_status.items():
        st.write(f"{'🟢' if exists else '⚪'} `{filename}` — {'Extracted' if exists else 'Waiting for extraction'}")

    if st.button(
        "🧠 Build / refresh RAG index",
        type="primary",
        use_container_width=True,
        disabled=not all(current_status.values()),
        key="btn_build_index",
    ):
        try:
            with st.spinner("Creating embeddings and building the FAISS index. The first run may take several minutes..."):
                build_index()
            st.cache_resource.clear()
            st.success("RAG index built. Open AI Report Assistant to ask questions.")
            st.rerun()
        except Exception as exc:
            st.error(f"Index building failed: {exc}")

    if st.session_state.extraction_history:
        st.markdown("### Recent extraction activity")
        st.dataframe(pd.DataFrame(st.session_state.extraction_history), use_container_width=True, hide_index=True)


# -------------------- FOOTER --------------------

st.divider()
st.markdown(
    """
    <div style="text-align:center; color:#5b6b7c; padding:10px;">
        <b>ITLens AI</b> · Annual Report Intelligence & Comparison Platform<br>
        <small>HCL Hackathon 2026</small>
    </div>
    """,
    unsafe_allow_html=True,
)
