"""ProjectSim - Streamlit dashboard. Run:  streamlit run app.py"""
from collections import Counter

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from projectsim import db, evaluate as ev
from projectsim.config import DEFAULTS, LABELS, MODEL_NAME, PAIRS_CSV
from projectsim.engine import SimilarityEngine
from projectsim.preprocess import GENERIC_TERMS

st.set_page_config(page_title="ProjectSim", page_icon="🔎", layout="wide")

VERDICT_UI = {
    "Not Similar": ("success", "✅", "Accept", "The topic looks new."),
    "Needs Review": ("warning", "⚠️", "Modify", "Related work exists. The guide should review the scope."),
    "Similar": ("error", "⛔", "Reject", "Likely a repeat of an earlier project."),
}
COLORS = {"Not Similar": "#2e7d32", "Needs Review": "#f9a825", "Similar": "#c62828"}


@st.cache_resource(show_spinner="Loading Sentence-BERT and building the index (first run downloads ~90 MB)…")
def get_engine() -> SimilarityEngine:
    db.init_db()
    return SimilarityEngine()


engine = get_engine()


# ------------------------------------------------------------------ settings (sidebar)
cfg = db.get_settings()
for k in ("alpha", "review", "similar"):
    st.session_state.setdefault(k, float(cfg[k]))


def apply_settings(a, r, s, persist=True):
    st.session_state.alpha, st.session_state.review, st.session_state.similar = float(a), float(r), float(s)
    if persist:
        db.set_settings(a, r, s)


st.sidebar.title("🔎 ProjectSim")
page = st.sidebar.radio("Page", ["Check Similarity", "Add Project", "Analytics"], label_visibility="collapsed")

if engine.mode == "hybrid":
    st.sidebar.success(f"Hybrid mode · {MODEL_NAME}")
else:
    st.sidebar.warning("Lexical-only mode (TF-IDF). SBERT could not be loaded.")
    if engine.semantic.error:
        st.sidebar.caption(engine.semantic.error[:300])
st.sidebar.caption(f"{len(engine.df)} past projects indexed")

with st.sidebar.expander("Scoring settings", expanded=False):
    st.caption("S = α · S_sem + (1 − α) · S_lex")
    st.slider("α (semantic weight)", 0.0, 1.0, step=0.05, key="alpha", disabled=engine.mode != "hybrid")
    st.slider("Needs Review from S ≥", 0.0, 1.0, step=0.01, key="review")
    st.slider("Similar from S ≥", 0.0, 1.0, step=0.01, key="similar")
    bands_ok = st.session_state.review < st.session_state.similar
    if not bands_ok:
        st.error("'Needs Review' must be lower than 'Similar'.")
    st.button("Save as default", disabled=not bands_ok, on_click=apply_settings,
              args=(st.session_state.alpha, st.session_state.review, st.session_state.similar))
    st.button("Reset to synopsis values", on_click=apply_settings,
              args=(DEFAULTS["alpha"], DEFAULTS["review"], DEFAULTS["similar"]))

A, RV, SM = st.session_state.alpha, st.session_state.review, st.session_state.similar


# ------------------------------------------------------------------ shared UI helpers
def matches_frame(res) -> pd.DataFrame:
    return pd.DataFrame([{
        "#": m.rank, "Past project": m.title, "Year": m.year, "Hybrid S": m.s_hybrid,
        "Semantic": m.s_sem, "Lexical": m.s_lex, "Verdict": m.verdict,
        "Shared terms": ", ".join(m.shared) if m.shared else "—"} for m in res.matches])


def show_matches(res):
    df = matches_frame(res)
    bar = lambda lbl: st.column_config.ProgressColumn(lbl, min_value=0.0, max_value=1.0, format="%.2f")
    st.dataframe(df, hide_index=True, column_config={
        "Hybrid S": bar("Hybrid S"), "Semantic": bar("Semantic"), "Lexical": bar("Lexical")})


def show_verdict(res):
    kind, icon, decision, msg = VERDICT_UI[res.verdict]
    getattr(st, kind)(f"{icon} **{res.verdict}** → suggested decision: **{decision}**. {msg}")


def show_result(res):
    show_verdict(res)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best hybrid score S", f"{res.best_score:.2f}")
    c2.metric("Verdict", res.verdict)
    c3.metric("Mode", res.mode)
    c4.metric("α used", f"{res.alpha:.2f}" if res.mode == "hybrid" else "n/a")
    if res.mode == "lexical-only":
        st.info("SBERT is not loaded, so S equals the TF-IDF score only. Reworded repeats may be missed.")
    if not res.matches:
        st.info("The database is empty, so there is nothing to compare with.")
        return
    st.subheader("Top matches")
    show_matches(res)

    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        labels = [f"{m.rank}. {m.title[:38]}…" if len(m.title) > 38 else f"{m.rank}. {m.title}" for m in res.matches]
        if res.mode == "hybrid":
            fig.add_bar(name="Semantic", x=labels, y=[m.s_sem for m in res.matches], marker_color="#1f77b4")
        fig.add_bar(name="Lexical", x=labels, y=[m.s_lex for m in res.matches], marker_color="#ff7f0e")
        fig.add_scatter(name="Hybrid S", x=labels, y=[m.s_hybrid for m in res.matches], mode="lines+markers",
                        line=dict(color="#222", width=2))
        fig.add_hline(y=res.review, line_dash="dot", line_color=COLORS["Needs Review"])
        fig.add_hline(y=res.similar, line_dash="dot", line_color=COLORS["Similar"])
        fig.update_layout(barmode="group", height=340, margin=dict(l=10, r=10, t=30, b=10),
                          yaxis=dict(range=[0, 1], title="score"), legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig)
    with right:
        b = res.matches[0]
        st.markdown("**Why the best match scored this way**")
        st.markdown(f"_{b.title}_ ({b.year})")
        if res.mode == "hybrid":
            st.code(f"S = {res.alpha:.2f} × {b.s_sem:.2f} + {1 - res.alpha:.2f} × {b.s_lex:.2f} = {b.s_hybrid:.2f}")
        else:
            st.code(f"S = S_lex = {b.s_lex:.2f}")
        if b.shared:
            st.markdown("Shared terms: " + " ".join(f"`{t}`" for t in b.shared))
        else:
            msg = "No informative words are shared."
            if b.s_sem is not None and b.s_sem >= 0.5:
                msg += " The match comes from meaning (semantic score), not wording."
            st.markdown(msg)
        if b.shared_generic:
            st.caption("Generic words shared (down-weighted): " + ", ".join(b.shared_generic))


# ------------------------------------------------------------------ page 1: Check Similarity
def page_check():
    st.header("Check a project title")
    st.caption("Compare a proposed title (and optional abstract) with all past BIT ISE projects.")
    title = st.text_input("Project title", key="q_title", placeholder="e.g. Face-based marking of class presence")
    abstract = st.text_area("Short abstract (optional)", key="q_abs", height=100)
    if st.button("Check similarity", type="primary"):
        if not title.strip():
            st.error("Please enter a project title.")
        elif not bands_ok:
            st.error("Fix the verdict bands in the sidebar first.")
        else:
            with st.spinner("Scoring…"):
                res = engine.check(title, abstract, alpha=A, review=RV, similar=SM)
            st.session_state["last"] = res
    res = st.session_state.get("last")
    if not res:
        return
    st.divider()
    show_result(res)

    st.subheader("Guide's decision")
    default = ["Accept", "Modify", "Reject"].index(res.suggested_decision)
    with st.form("decision_form"):
        dec = st.radio("Decision", ["Accept", "Modify", "Reject"], index=default, horizontal=True)
        note = st.text_input("Note (optional)")
        year = st.text_input("Academic year (used only if you add the title)", value="2026-27")
        add = st.checkbox("Accepted: also add this title to the database")
        if st.form_submit_button("Save decision"):
            db.update_decision(res.submission_id, dec, note)
            if add and dec == "Accept":
                db.add_project(res.title, res.abstract, year, source="submission")
                engine.refresh()
                st.success("Decision saved and the project was added to the database.")
            elif add:
                st.warning("Decision saved. The title was not added because only accepted titles are added.")
            else:
                st.success("Decision saved to the submission log.")


# ------------------------------------------------------------------ page 2: Add Project
def page_add():
    st.header("Add projects to the database")
    t1, t2, t3 = st.tabs(["Add one", "Bulk import (CSV)", "Browse / delete"])

    with t1:
        title = st.text_input("Title", key="add_title")
        abstract = st.text_area("Abstract (optional)", key="add_abs", height=90)
        year = st.text_input("Academic year", value="2026-27", key="add_year")
        force = st.checkbox("Add even if the title is flagged Similar", key="add_force")
        if st.button("Add project", type="primary"):
            if not title.strip():
                st.error("Please enter a title.")
            else:
                res = engine.check(title, abstract, alpha=A, review=RV, similar=SM, log=False)
                if res.verdict == "Similar" and not force:
                    st.warning("Not added: this looks like a repeat of an existing project. "
                               "Tick the box above to add it anyway.")
                    show_matches(res)
                else:
                    db.add_project(title, abstract, year, source="manual")
                    engine.refresh()
                    st.success(f"Added “{title.strip()}”. The database now has {len(engine.df)} projects.")

    with t2:
        st.caption("CSV columns: `title` (required), `academic_year`, `abstract`. Exact duplicates are skipped.")
        up = st.file_uploader("CSV file", type="csv", key="bulk")
        if up is not None:
            try:
                new = pd.read_csv(up)
                new.columns = [c.strip().lower() for c in new.columns]
                if "title" not in new.columns:
                    st.error("The file needs a `title` column.")
                else:
                    have = {t.strip().lower() for t in engine.df.title}
                    keep = new[~new.title.astype(str).str.strip().str.lower().isin(have)].drop_duplicates("title")
                    st.write(f"{len(new)} rows read, {len(keep)} new.")
                    st.dataframe(keep.head(20), hide_index=True)
                    if st.button(f"Import {len(keep)} projects", disabled=len(keep) == 0):
                        n = db.add_projects(keep, source="import")
                        engine.refresh()
                        st.success(f"Imported {n} projects.")
            except Exception as e:
                st.error(f"Could not read the file: {e}")

    with t3:
        q = st.text_input("Search titles", key="browse_q")
        df = engine.df.copy()
        if q:
            df = df[df.title.str.contains(q, case=False, regex=False)]
        st.dataframe(df[["id", "title", "academic_year", "source"]], hide_index=True)
        st.download_button("Download corpus as CSV", engine.df.to_csv(index=False).encode("utf-8"),
                           "projects.csv", "text/csv")
        if len(engine.df):
            opts = {f"{r.id} · {r.title[:70]}": int(r.id) for r in engine.df.itertuples()}
            pick = st.selectbox("Delete a project", list(opts), index=None, placeholder="Select a project")
            if pick and st.button("Delete selected project"):
                db.delete_project(opts[pick])
                engine.refresh()
                st.success("Deleted.")
                st.rerun()


# ------------------------------------------------------------------ page 3: Analytics
def page_analytics():
    st.header("Analytics")
    tab_c, tab_l, tab_e = st.tabs(["Corpus", "Submission log", "Evaluation"])

    with tab_c:
        df = engine.df
        c1, c2 = st.columns(2)
        c1.metric("Projects in database", len(df))
        c2.metric("Academic years", df.academic_year.replace("", pd.NA).nunique())
        per_year = df.academic_year.replace("", "unknown").value_counts().sort_index().reset_index()
        per_year.columns = ["Academic year", "Projects"]
        st.plotly_chart(px.bar(per_year, x="Academic year", y="Projects", title="Projects per year"))
        cnt = Counter(t for toks in engine.tokens for t in set(toks) if t not in GENERIC_TERMS)
        top = pd.DataFrame(cnt.most_common(15), columns=["Term", "Projects containing it"])
        st.plotly_chart(px.bar(top.iloc[::-1], x="Projects containing it", y="Term", orientation="h",
                               title="Most common topic words (generic words excluded)"))

    with tab_l:
        log = db.list_submissions()
        if log.empty:
            st.info("No checks have been logged yet.")
        else:
            c1, c2 = st.columns([2, 1])
            c1.dataframe(log[["id", "ts", "title", "best_score", "verdict", "best_match_title", "decision", "note"]],
                         hide_index=True)
            vc = log.verdict.value_counts().reset_index()
            vc.columns = ["Verdict", "Checks"]
            c2.plotly_chart(px.pie(vc, names="Verdict", values="Checks", color="Verdict", color_discrete_map=COLORS))
            st.download_button("Download log as CSV", log.to_csv(index=False).encode("utf-8"), "submission_log.csv", "text/csv")

    with tab_e:
        st.markdown("Compare **TF-IDF only**, **SBERT only** and the **hybrid** score against labelled title pairs, "
                    "and tune α and the verdict bands.")
        src = st.radio("Labelled pairs", ["Bundled draft file", "Upload my own CSV"], horizontal=True)
        path = PAIRS_CSV if src == "Bundled draft file" else st.file_uploader(
            "CSV with columns title_a, title_b, label (Similar / Needs Review / Not Similar)", type="csv", key="pairs_up")
        if path is None:
            return
        try:
            pairs = ev.load_pairs(path)
        except Exception as e:
            st.error(str(e))
            return
        if "label_source" in pairs.columns and pairs.label_source.astype(str).str.contains("DRAFT").any():
            st.warning("These labels were drafted by the assistant and are **not** faculty-validated. "
                       "Treat the numbers as a smoke test; have faculty relabel the pairs before reporting results.")
        st.caption(f"{len(pairs)} pairs · " + " · ".join(f"{k}: {v}" for k, v in pairs.label.value_counts().items()))
        if st.button("Run evaluation", type="primary"):
            with st.spinner("Scoring pairs…"):
                st.session_state["scored"] = ev.score_pairs(engine, pairs)
        scored = st.session_state.get("scored")
        if scored is None:
            return
        if scored.s_sem.isna().any():
            st.info("SBERT is not available, so only the TF-IDF row is evaluated.")

        st.subheader("Method comparison")
        ab = ev.ablation(scored, A, RV, SM)
        st.dataframe(ab.style.format({c: "{:.3f}" for c in ab.columns if c != "Method"}), hide_index=True)
        st.caption("Macro = averaged over the three verdicts. Flag = Similar or Needs Review counted as 'flagged' "
                   "versus Not Similar.")

        if scored.s_sem.notna().all():
            sw = ev.alpha_sweep(scored, RV, SM)
            ba = ev.best_alpha(sw)
            fig = px.line(sw, x="alpha", y=["Macro F1", "Accuracy"], markers=True, title="Effect of α")
            fig.add_vline(x=A, line_dash="dot", annotation_text="current α")
            st.plotly_chart(fig)
            rv, sm, f1 = ev.tune_bands(scored, ba)
            st.success(f"Suggested α = **{ba:.2f}**, bands: Needs Review ≥ **{rv:.2f}**, Similar ≥ **{sm:.2f}** "
                       f"(macro F1 {f1:.3f} on these pairs).")
            st.button("Apply suggested settings and save", on_click=apply_settings, args=(ba, rv, sm))

        pred = ev.predict(scored, A, RV, SM)
        cm = ev.confusion(scored.label, pred)
        st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                                  title="Confusion matrix at the current settings"))
        wrong = scored.assign(predicted=pred)
        wrong = wrong[wrong.label != wrong.predicted][["title_a", "title_b", "label", "predicted", "s_lex", "s_sem"]]
        with st.expander(f"Misclassified pairs ({len(wrong)})"):
            st.dataframe(wrong, hide_index=True)


{"Check Similarity": page_check, "Add Project": page_add, "Analytics": page_analytics}[page]()
