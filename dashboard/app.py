"""SOC Copilot dashboard. Read-only: run `python main.py` first.

    streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import charts
import data as dl
import explain as expl
from soc_copilot import config
from soc_copilot.severity import assign_severity

SEVERITY_COLORS = {"CRITICAL": "#ff3b5c", "HIGH": "#ff9f1c", "MEDIUM": "#ffd23f",
                   "LOW": "#4dd4ac", "NONE": "#8a94a6"}
SEVERITY_EMOJI = {"CRITICAL": "\U0001F534", "HIGH": "\U0001F7E0", "MEDIUM": "\U0001F7E1",
                  "LOW": "\U0001F7E2", "NONE": "\u26AA"}
PRIORITY = {"CRITICAL": 1, "HIGH": 2, "MEDIUM": 3, "LOW": 4, "NONE": 5}
STATUS = {"CRITICAL": "Needs Investigation", "HIGH": "Needs Investigation",
          "MEDIUM": "Monitor", "LOW": "Monitor", "NONE": "No Action Needed"}


def badge(text: str, color: str) -> str:
    return (f'<span style="background-color:{color}22;color:{color};border:1px solid {color};'
            f'padding:2px 10px;border-radius:12px;font-weight:700;font-size:0.78rem;">{text}</span>')


st.set_page_config(
    page_title="SOC Copilot",
    page_icon=":shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css() -> None:
    css_path = Path(__file__).resolve().parent / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)


load_css()

PAGES = ["SOC Overview", "Alerts", "Alert Investigation", "Analytics", "Model & System Evidence"]
if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = PAGES[0]
if "selected_block" not in st.session_state:
    st.session_state["selected_block"] = None


def missing_file_banner(message: str) -> None:
    st.markdown(f'<div class="warning-banner">{message}</div>', unsafe_allow_html=True)


def get_selection_rows(dataframe_event) -> list:
    """Defensive access to st.dataframe's selection state across Streamlit versions."""
    if dataframe_event is None:
        return []
    selection = getattr(dataframe_event, "selection", None)
    if selection is None and isinstance(dataframe_event, dict):
        selection = dataframe_event.get("selection")
    if selection is None:
        return []
    if isinstance(selection, dict):
        return selection.get("rows", [])
    return getattr(selection, "rows", [])


# ---------------------------------------------------------------------------
# Sidebar -- navigation + filters
# ---------------------------------------------------------------------------

st.sidebar.markdown('<div class="soc-title">SOC COPILOT</div>', unsafe_allow_html=True)
st.sidebar.markdown(
    '<div class="soc-subtitle">HDFS Anomaly Detection &mdash; Phase 1</div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")
st.sidebar.radio("Navigation", PAGES, key="nav_page", label_visibility="collapsed")
page = st.session_state["nav_page"]

st.sidebar.markdown("---")
st.sidebar.markdown("**Filters**")

master_df = dl.master_table()

if master_df is not None:
    is_alert = master_df["fusion_prediction"] == "Anomaly"
    master_df["severity"] = "NONE"
    master_df.loc[is_alert, "severity"] = assign_severity(
        master_df.loc[is_alert, "fusion_score"], master_df.loc[is_alert, "BlockId"])

    severity_filter = st.sidebar.multiselect(
        "Severity",
        ["CRITICAL", "HIGH", "MEDIUM", "LOW", "NONE"],
        default=["CRITICAL", "HIGH", "MEDIUM", "LOW", "NONE"],
    )
    decision_filter = st.sidebar.multiselect(
        "ML Decision", ["Anomaly", "Normal"], default=["Anomaly", "Normal"]
    )
    score_range = st.sidebar.slider("Fusion score range", 0.0, 1.0, (0.0, 1.0), step=0.01)
    block_search = st.sidebar.text_input("Block ID search", placeholder="blk_-...").strip()
    max_alerts = st.sidebar.slider("Max alerts displayed", 10, 2000, 200, step=10)

    filtered_df = master_df[
        master_df["severity"].isin(severity_filter)
        & master_df["fusion_prediction"].isin(decision_filter)
        & master_df["fusion_score"].between(score_range[0], score_range[1])
    ]
    if block_search:
        filtered_df = filtered_df[filtered_df["BlockId"].str.contains(block_search, na=False)]
else:
    filtered_df = None
    severity_filter = decision_filter = []
    score_range = (0.0, 1.0)
    block_search = ""
    max_alerts = 200

st.sidebar.markdown("---")


# ---------------------------------------------------------------------------
# PAGE 1 -- SOC Overview
# ---------------------------------------------------------------------------

def page_soc_overview() -> None:
    st.markdown('<div class="section-header">SOC Overview</div>', unsafe_allow_html=True)

    if master_df is None:
        missing_file_banner(
            "Required prediction output not found "
            f"(<code>{config.PREDICTIONS.name}</code>). Run <code>python main.py</code> first."
        )
        return

    # Counts come from the model's predictions, not from the ground-truth labels.
    total = len(master_df)
    normal = int((master_df["fusion_prediction"] == "Normal").sum())
    anomaly = int((master_df["fusion_prediction"] == "Anomaly").sum())
    anomaly_rate = (anomaly / total * 100) if total else None

    critical_count = int((master_df["severity"] == "CRITICAL").sum())
    high_count = int((master_df["severity"] == "HIGH").sum())
    needs_investigation = critical_count + high_count

    st.markdown(
        '<div class="evidence-box"><b>SYSTEM STATUS</b> &nbsp;&nbsp; '
        '<span style="color:#4dd4ac;font-size:1.1rem;">&#9679;</span> Operational &mdash; '
        f"pipeline outputs loaded, {total:,} blocks scored.</div>",
        unsafe_allow_html=True,
    )

    kpi_cols = st.columns(6)
    kpi_defs = [
        ("Total Blocks", f"{total:,}" if total else "N/A", ""),
        ("Normal Blocks", f"{normal:,}" if normal is not None else "N/A", "good"),
        ("Anomalous Blocks", f"{anomaly:,}" if anomaly is not None else "N/A", "critical"),
        ("Critical Alerts", f"{critical_count:,}", "critical"),
        ("High Alerts", f"{high_count:,}", "warn"),
        ("Needs Investigation", f"{needs_investigation:,}", "critical"),
    ]
    for col, (label, value, cls) in zip(kpi_cols, kpi_defs):
        col.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value {cls}">{value}</div></div>',
            unsafe_allow_html=True,
        )
    if anomaly_rate is not None:
        st.caption(f"Anomaly rate: **{anomaly_rate:.2f}%** of all scored blocks.")

    st.markdown('<div class="section-header">Severity &amp; Trend</div>', unsafe_allow_html=True)
    st.caption(
        "Severity is a triage rank among alerts, not a probability: the top 1% of fusion scores are "
        "Critical, the next 4% High, the next 15% Medium and the rest Low."
    )
    trend_cols = st.columns(2)
    trend_cols[0].plotly_chart(charts.severity_distribution_bar(master_df), use_container_width=True)

    merged = master_df[["fusion_prediction", "first_seen"]].dropna().copy()
    if not merged.empty:
        merged["bucket"] = merged["first_seen"].dt.floor("h")
        trend = merged.groupby(["bucket", "fusion_prediction"]).size().unstack(fill_value=0).reset_index()
        trend_cols[1].plotly_chart(charts.anomaly_trend_line(trend), use_container_width=True)

    st.markdown('<div class="section-header">Alert Distribution</div>', unsafe_allow_html=True)
    dist_cols = st.columns(2)
    dist_cols[0].plotly_chart(charts.normal_vs_anomaly_pie(master_df), use_container_width=True)
    dist_cols[1].plotly_chart(
        charts.score_histogram(master_df, "fusion_score", "Fusion Score Distribution", "#4dd4ac"),
        use_container_width=True,
    )

    score_cols = st.columns(2)
    if "ae_score" in master_df.columns:
        score_cols[0].plotly_chart(
            charts.score_histogram(master_df, "ae_score", "AE Score Distribution", "#5aa9ff"),
            use_container_width=True,
        )
    if "if_score" in master_df.columns:
        score_cols[1].plotly_chart(
            charts.score_histogram(master_df, "if_score", "Isolation Forest Score Distribution", "#ff9f1c"),
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# PAGE 2 -- Alerts
# ---------------------------------------------------------------------------

def page_alerts() -> None:
    st.markdown('<div class="section-header">Alerts</div>', unsafe_allow_html=True)

    if filtered_df is None or filtered_df.empty:
        missing_file_banner("No alerts available with the current filters, or predictions are missing.")
        return

    working_df = filtered_df

    with st.expander("Advanced filters (Event ID, first-seen time range)"):
        template_map = dl.template_map()
        event_options = sorted(template_map, key=lambda e: int(e[1:]))
        event_filter = st.multiselect("Block contains Event ID", event_options)
        if event_filter:
            columns = [f"tmpl_{e}_count" for e in event_filter if f"tmpl_{e}_count" in working_df.columns]
            working_df = working_df[(working_df[columns] > 0).any(axis=1)]

        valid_dates = working_df["first_seen"].dropna()
        if not valid_dates.empty:
            min_d, max_d = valid_dates.min().to_pydatetime(), valid_dates.max().to_pydatetime()
            if min_d < max_d:
                date_range = st.slider(
                    "First-seen time range", min_value=min_d, max_value=max_d, value=(min_d, max_d)
                )
                working_df = working_df[
                    working_df["first_seen"].isna()
                    | working_df["first_seen"].between(date_range[0], date_range[1])
                ]

    working_df = working_df.copy()
    working_df["Priority"] = working_df["severity"].map(PRIORITY)
    working_df["Status"] = working_df["severity"].map(STATUS)
    working_df["SeverityDisplay"] = working_df["severity"].map(lambda v: f"{SEVERITY_EMOJI[v]} {v}")
    working_df = working_df.sort_values(["Priority", "fusion_score"], ascending=[True, False])

    rename_map = {
        "BlockId": "Block ID",
        "SeverityDisplay": "Severity",
        "fusion_prediction": "Decision",
        "fusion_score": "Fusion Score",
        "first_seen": "Timestamp",
    }
    base_cols = [c for c in ["Priority", "BlockId", "SeverityDisplay", "fusion_prediction", "fusion_score", "first_seen", "Status"] if c in working_df.columns]
    table = working_df.head(max_alerts)[base_cols].rename(columns=rename_map)

    st.caption(
        f"Showing top {len(table):,} of {len(working_df):,} matching alerts, "
        "sorted by priority (Critical -> High -> Medium -> Low), then highest fusion score."
    )

    column_config = {}
    if "Fusion Score" in table.columns:
        column_config["Fusion Score"] = st.column_config.NumberColumn(format="%.6f")
    if "Timestamp" in table.columns:
        column_config["Timestamp"] = st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm:ss")

    event = st.dataframe(
        table,
        use_container_width=True,
        height=420,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config=column_config,
    )

    selected_rows = get_selection_rows(event)
    if selected_rows:
        picked_block = table.iloc[selected_rows[0]]["Block ID"]
        st.success(f"Selected alert: `{picked_block}`")
        if st.button(f"Investigate {picked_block} \u2192", type="primary"):
            st.session_state["selected_block"] = picked_block
            st.session_state["nav_page"] = "Alert Investigation"
            st.rerun()
    else:
        st.caption("Select a row in the table above, then click Investigate to open Alert Investigation.")


# ---------------------------------------------------------------------------
# PAGE 3 -- Alert Investigation
# ---------------------------------------------------------------------------

def page_alert_investigation() -> None:
    st.markdown('<div class="section-header">Alert Investigation</div>', unsafe_allow_html=True)

    if master_df is None:
        missing_file_banner("Predictions not found. Run <code>python main.py</code> first.")
        return

    selected_block = st.session_state.get("selected_block")
    with st.expander("Change Block ID", expanded=not selected_block):
        manual = st.text_input("Block ID", value=selected_block or "", placeholder="blk_-...").strip()
        if manual:
            selected_block = manual
            st.session_state["selected_block"] = manual

    if not selected_block:
        st.info("Select an alert on the Alerts page, or enter a Block ID above, to begin an investigation.")
        return

    row_match = master_df[master_df["BlockId"] == selected_block]
    if row_match.empty:
        missing_file_banner("Selected Block ID was not found in the prediction output.")
        return
    row = row_match.iloc[0]

    ae_score = row.get("ae_score", 0)
    if_score = row.get("if_score", 0)
    fusion_score = row.get("fusion_score", 0)
    fusion_prediction = row.get("fusion_prediction")
    severity = row.get("severity")
    production_threshold = dl.results().get("fusion", {}).get("threshold")
    template_map = dl.template_map()

    block_logs = dl.block_logs(selected_block)
    first_seen_display = row["first_seen"]

    # -- A. Alert Summary ---------------------------------------------------
    st.markdown('<div class="section-header">A. Alert Summary</div>', unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)
    s1.markdown(f"**Block ID**  \n`{selected_block}`")
    decision_color = "#ff3b5c" if fusion_prediction == "Anomaly" else "#4dd4ac"
    s1.markdown(f"**ML Decision:** {badge(str(fusion_prediction).upper(), decision_color)}", unsafe_allow_html=True)
    s2.markdown(f"**SOC Severity:** {badge(severity, SEVERITY_COLORS[severity])}", unsafe_allow_html=True)
    if first_seen_display is not None:
        s2.markdown(f"**Timestamp (first seen):**  \n{first_seen_display}")
    s3.metric("Fusion Score", f"{fusion_score:.6f}")
    s4.metric(
        "Production Threshold",
        f"{production_threshold:.6f}" if production_threshold is not None else "N/A",
    )

    # -- B. Why Was This Block Flagged? --------------------------------------
    ae_explanation = expl.autoencoder(selected_block)
    iforest_explanation = expl.isolation_forest(selected_block)
    top_ae_feature = expl.top_contributor(ae_explanation, template_map)
    top_iforest_feature = expl.top_contributor(iforest_explanation, template_map)

    st.markdown('<div class="section-header">B. Why Was This Block Flagged?</div>', unsafe_allow_html=True)
    if production_threshold is not None:
        relation = "at or above" if fusion_score >= production_threshold else "below"
        threshold_sentence = (
            f"Its fusion score of <b>{fusion_score:.4f}</b> is {relation} the production "
            f"threshold of <b>{production_threshold:.6f}</b>."
        )
    else:
        threshold_sentence = (
            f"Its fusion score is <b>{fusion_score:.4f}</b>; the frozen production "
            "threshold is unavailable, so the decision cannot be re-derived in the dashboard."
        )
    narrative = [
        f"Block <b>{selected_block}</b> was classified as <b>{fusion_prediction}</b> "
        f"(SOC severity <b>{severity}</b>). {threshold_sentence}",
        f"The Autoencoder identified deviation from learned normal behaviour (score {ae_score:.4f}), "
        f"while Isolation Forest identified statistical isolation in its selected feature space "
        f"(score {if_score:.4f}).",
    ]
    if top_ae_feature:
        narrative.append(f"The Autoencoder's strongest evidence came from <b>{top_ae_feature}</b>.")
    if top_iforest_feature:
        narrative.append(f"Isolation Forest's strongest evidence came from <b>{top_iforest_feature}</b>.")
    st.markdown(f'<div class="evidence-box">{" ".join(narrative)}</div>', unsafe_allow_html=True)
    st.caption(
        "Model explanations describe feature contribution to anomaly evidence; they do not prove root cause."
    )

    # -- C. Model Evidence ---------------------------------------------------
    st.markdown('<div class="section-header">C. Model Evidence</div>', unsafe_allow_html=True)
    ev_cols = st.columns(3)
    ev_cols[0].metric("Autoencoder Score", f"{ae_score:.6g}")
    ev_cols[1].metric("Isolation Forest Score", f"{if_score:.6f}")
    ev_cols[2].metric("Fusion Score", f"{fusion_score:.6f}")

    # -- D. SHAP Explainability -----------------------------------------------
    st.markdown('<div class="section-header">D. SHAP Explainability</div>', unsafe_allow_html=True)
    st.caption(
        "SHAP shows how much each input feature pushed this block's anomaly score up (red, stronger "
        "anomaly evidence) or down (green, weaker anomaly evidence) relative to a typical block."
    )

    def _shap_feature_table(explanation) -> pd.DataFrame:
        labels = [dl.feature_label(f, template_map) for f in explanation["feature_names"]]
        df = pd.DataFrame(
            {
                "Feature": labels,
                "Feature Value": explanation["feature_values"],
                "SHAP Contribution": explanation["shap_values"],
            }
        )
        return df.reindex(df["SHAP Contribution"].abs().sort_values(ascending=False).index).head(10).reset_index(drop=True)

    shap_tabs = st.tabs(["Autoencoder", "Isolation Forest"])
    with shap_tabs[0]:
        if ae_explanation is not None:
            ae_labels = [dl.feature_label(f, template_map) for f in ae_explanation["feature_names"]]
            c1, c2 = st.columns(2)
            c1.plotly_chart(
                charts.shap_contribution_bar(ae_labels, ae_explanation["shap_values"], "Autoencoder -- Top Contributors"),
                use_container_width=True,
            )
            c2.plotly_chart(
                charts.shap_waterfall(
                    ae_labels, ae_explanation["shap_values"], ae_explanation["base_value"],
                    ae_explanation["predicted_value"], "Autoencoder -- Waterfall",
                ),
                use_container_width=True,
            )
            st.dataframe(_shap_feature_table(ae_explanation), use_container_width=True, hide_index=True)
        else:
            st.info("Autoencoder SHAP explanation unavailable (model, metadata, or feature file not found).")

    with shap_tabs[1]:
        if iforest_explanation is not None:
            iforest_labels = [dl.feature_label(f, template_map) for f in iforest_explanation["feature_names"]]
            c1, c2 = st.columns(2)
            c1.plotly_chart(
                charts.shap_contribution_bar(iforest_labels, iforest_explanation["shap_values"], "Isolation Forest -- Top Contributors"),
                use_container_width=True,
            )
            c2.plotly_chart(
                charts.shap_waterfall(
                    iforest_labels, iforest_explanation["shap_values"], iforest_explanation["base_value"],
                    iforest_explanation["predicted_value"], "Isolation Forest -- Waterfall",
                ),
                use_container_width=True,
            )
            st.dataframe(_shap_feature_table(iforest_explanation), use_container_width=True, hide_index=True)
        else:
            st.info("Isolation Forest SHAP explanation unavailable (model bundle or feature scaler not found).")

    # -- E. Behavioural Features -----------------------------------------------
    st.markdown('<div class="section-header">E. Behavioural Features</div>', unsafe_allow_html=True)
    feature_cols = [c for c in dl.features().columns if c != "BlockId"]

    if feature_cols:
        feat_cols = st.columns(4)
        for i, col_name in enumerate(feature_cols):
            value = row[col_name]
            display = f"{value:,.2f}" if isinstance(value, float) else str(value)
            feat_cols[i % 4].markdown(
                f'<div class="kpi-card"><div class="kpi-label">{dl.feature_label(col_name, template_map)}</div>'
                f'<div class="kpi-value">{display}</div></div>',
                unsafe_allow_html=True,
            )
    else:
        st.info("No behavioural feature values are available for this block.")

    with st.expander("View all features as a table"):
        all_df = pd.DataFrame(
            {
                "Feature": [dl.feature_label(c, template_map) for c in feature_cols],
                "Value": [float(row[c]) if c in row and pd.notna(row[c]) else None for c in feature_cols],
            }
        )
        st.dataframe(all_df, use_container_width=True, hide_index=True, height=320)

    # -- E. Block Event-Template Analysis ---------------------------------------
    st.markdown('<div class="section-header">F. Block Event-Template Analysis</div>', unsafe_allow_html=True)
    if block_logs is None or block_logs.empty:
        missing_file_banner("No parsed log records could be mapped to this Block ID.")
    else:
        freq = block_logs["EventId"].value_counts().reset_index()
        freq.columns = ["Event ID", "Occurrence Count"]
        total_events = freq["Occurrence Count"].sum()
        freq["EventTemplate"] = freq["Event ID"].map(template_map).fillna("(template text unavailable)")
        freq["Percentage of Block Events"] = (freq["Occurrence Count"] / total_events * 100).round(2)
        freq = freq.sort_values("Occurrence Count", ascending=False)

        chart_freq = freq.rename(columns={"Occurrence Count": "count"}).copy()
        chart_freq["label"] = chart_freq.apply(lambda r: f"{r['Event ID']}: {r['EventTemplate'][:60]}", axis=1)
        st.plotly_chart(charts.block_template_frequency_bar(chart_freq), use_container_width=True)
        st.dataframe(
            freq[["Event ID", "EventTemplate", "Occurrence Count", "Percentage of Block Events"]],
            use_container_width=True,
            hide_index=True,
        )

    # -- F. Block Activity Timeline ------------------------------------------
    st.markdown('<div class="section-header">G. Block Activity Timeline</div>', unsafe_allow_html=True)
    if block_logs is None or block_logs.empty:
        missing_file_banner("No parsed log records available to build a timeline for this Block ID.")
    else:
        st.plotly_chart(charts.block_activity_timeline(block_logs), use_container_width=True)

    # -- G. Supporting Log Evidence -------------------------------------------
    st.markdown('<div class="section-header">H. Supporting Log Evidence</div>', unsafe_allow_html=True)
    if not config.PARSED_LOGS.exists():
        missing_file_banner("Parsed logs not found. Run <code>python main.py</code>.")
    elif block_logs is None or block_logs.empty:
        st.info("No parsed log records could be mapped to this Block ID.")
    else:
        with st.expander(f"Show all {len(block_logs):,} parsed log events for this block", expanded=False):
            st.dataframe(
                block_logs[["Timestamp", "Component", "EventId", "EventTemplate", "Content"]],
                use_container_width=True,
                height=320,
            )


# ---------------------------------------------------------------------------
# PAGE 4 -- Analytics
# ---------------------------------------------------------------------------

def page_analytics() -> None:
    st.markdown('<div class="section-header">Analytics</div>', unsafe_allow_html=True)

    if master_df is None:
        missing_file_banner("Predictions not found. Run <code>python main.py</code> first.")
        return

    view = st.radio("Filter", ["All", "Normal", "Anomaly"], horizontal=True)
    view_df = master_df if view == "All" else master_df[master_df["fusion_prediction"] == view]

    c1, c2 = st.columns(2)
    c1.plotly_chart(charts.top_suspicious_bar(master_df, n=15), use_container_width=True)
    if {"ae_score", "if_score"}.issubset(view_df.columns):
        c2.plotly_chart(charts.scatter_if_vs_ae(view_df.sample(min(len(view_df), 20000))), use_container_width=True)

    st.markdown('<div class="section-header">Behavioural Analysis</div>', unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)
    if "warn_count" in view_df.columns:
        b1.plotly_chart(
            charts.score_histogram(view_df, "warn_count", "Warning-Event Count", "#ff9f1c"),
            use_container_width=True,
        )
    if "event_density" in view_df.columns:
        b2.plotly_chart(
            charts.score_histogram(view_df, "event_density", "Event Density", "#5aa9ff"),
            use_container_width=True,
        )
    if "time_duration_seconds" in view_df.columns:
        b3.plotly_chart(
            charts.score_histogram(view_df, "time_duration_seconds", "Block Duration (s)", "#4dd4ac"),
            use_container_width=True,
        )

    template_cols = [c for c in view_df.columns if c.startswith("tmpl_")]
    if template_cols:
        st.markdown('<div class="section-header">Event-Template Analytics (selected view)</div>', unsafe_allow_html=True)
        totals = view_df[template_cols].sum().sort_values(ascending=False).head(15)
        st.bar_chart(totals)

    st.caption(
        "A single dataset-wide timeline isn't meaningful here since every block has its own "
        "independent time range; open a block in Alert Investigation for its exact "
        "chronological Block Activity Timeline."
    )
    st.caption(
        "Top Suspicious Users / IPs are not shown: the HDFS block-level feature set produced by "
        "this pipeline contains no user or IP identity fields, and this dashboard never invents data."
    )


# ---------------------------------------------------------------------------
# PAGE 5 -- Model & System Evidence
# ---------------------------------------------------------------------------

def page_model_system_evidence() -> None:
    st.markdown('<div class="section-header">Model &amp; System Evidence</div>', unsafe_allow_html=True)
    report = dl.results()
    if not report:
        missing_file_banner("No results yet. Run <code>python main.py</code> first.")
        return

    st.markdown('<div class="section-header">Performance on the test split</div>', unsafe_allow_html=True)
    names = {"isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder",
             "fusion": "Fusion (final decision)", "rule_without_ml": "Rule without ML (baseline)"}
    keys = ["accuracy", "precision", "recall", "f1", "false_positive_rate", "roc_auc", "pr_auc"]
    st.dataframe(pd.DataFrame(
        [{"Method": label, **{k: report["test"][name].get(k) for k in keys}} for name, label in names.items()]
    ), use_container_width=True, hide_index=True)
    st.caption("The baseline flags any mix of event templates never seen in normal training blocks. "
               "It scores close to the models: HDFS anomalies are easy to separate.")

    st.markdown('<div class="section-header">Confusion matrices (test split)</div>', unsafe_allow_html=True)
    for col, name in zip(st.columns(3), ["isolation_forest", "autoencoder", "fusion"]):
        col.plotly_chart(charts.confusion_matrix_heatmap(report["test"][name]["confusion_matrix"],
                                                         title=names[name]), use_container_width=True)

    st.markdown('<div class="section-header">Data and configuration</div>', unsafe_allow_html=True)
    info = report["data"]
    cards = [("HDFS log lines", f"{info['log_lines']:,}"), ("Templates", info["templates"]),
             ("Features", info["features"]),
             ("Train / Test blocks", f"{sum(info['split']['train'].values()):,} / {sum(info['split']['test'].values()):,}")]
    for col, (label, value) in zip(st.columns(4), cards):
        col.markdown(f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
                     f'<div class="kpi-value">{value}</div></div>', unsafe_allow_html=True)
    weight = report["fusion"]["if_weight"]
    st.write(f"Fusion weights: Isolation Forest {weight:.2f}, Autoencoder {1 - weight:.2f}. "
             f"Threshold {report['fusion']['threshold']:.3f}.")


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

PAGE_FUNCTIONS = {
    "SOC Overview": page_soc_overview,
    "Alerts": page_alerts,
    "Alert Investigation": page_alert_investigation,
    "Analytics": page_analytics,
    "Model & System Evidence": page_model_system_evidence,
}

PAGE_FUNCTIONS[page]()
