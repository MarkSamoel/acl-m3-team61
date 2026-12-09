"""
Pit Wall - Formula 1 Graph-RAG assistant (CSEN903 Milestone 3, Team 61).

    .venv\\Scripts\\streamlit run app\\streamlit_app.py

Chat view:       grounded Q&A over the Milestone 2 knowledge graph, two models side by side,
                 retrieval trace (intent, entities, Cypher, subgraph, raw rows), entity cache.
Prediction view: the Milestone 1 podium model on one feature row (pre-filled from chat or typed),
                 live SHAP plot beside a language-model explanation.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from f1rag.config import LOG_DIR, env  # noqa: E402
from f1rag.contracts import API_ERROR, DriverRef, FEATURE_COLUMNS, RaceRef  # noqa: E402
from f1rag.llm.providers import available_models, label  # noqa: E402
from f1rag.pipeline import Session, handle  # noqa: E402

st.set_page_config(page_title="Pit Wall · F1 Graph-RAG", page_icon="🏁", layout="wide")

LABEL_COLORS = {"Driver": "#7aa2f7", "Constructor": "#e0af68", "Race": "#9ece6a", "Circuit": "#bb9af7",
                "Result": "#f7768e", "Qualifying": "#ff9e64", "PitStop": "#2ac3de", "Status": "#a9b1d6",
                "Season": "#73daca"}


# ------------------------------------------------------------------ state
def _init():
    ss = st.session_state
    ss.setdefault("sess", Session())
    ss.setdefault("history", [])           # [{"role": "user"|"assistant", "text"|"turn"}]
    ss.setdefault("view", "Chat")
    ss.setdefault("prefill", None)         # (FeatureRow, info) from the chat
    ss.setdefault("pred", None)


_init()
ss = st.session_state


@st.cache_data(ttl=60, show_spinner=False)
def graph_ok() -> bool:
    from f1rag.retrieval.db import ping
    return ping()


@st.cache_resource(show_spinner=False)
def model_ok() -> str:
    try:
        from f1rag.prediction.model import artefacts
        a = artefacts()
        return f"loaded (threshold {a['threshold']:.2f})"
    except Exception as e:
        return f"missing: {e}"


# ------------------------------------------------------------------ sidebar
models = available_models()
ids = [m.id for m in models]
with st.sidebar:
    st.title("🏁 Pit Wall")
    st.caption("F1 Graph-RAG assistant · KG facts in, sentences out")
    ss.view = st.radio("View", ["Chat", "Prediction"], index=["Chat", "Prediction"].index(ss.view),
                       horizontal=True)
    st.subheader("Models compared")
    if not ids:
        st.warning("No LLM available: answers fall back to the retrieved facts.")
    ma = st.selectbox("Model A", ids, index=0 if ids else None, format_func=label, key="ma")
    mb = st.selectbox("Model B", ids, index=min(1, len(ids) - 1) if ids else None, format_func=label, key="mb")
    few = st.toggle("Few-shot prompt", value=True, help="Off = zero-shot (no worked examples in the prompt).")
    st.subheader("Entity cache")
    st.caption("Last identified entities. A follow-up replaces only the slot it names.")
    cache = {k: v for k, v in ss.sess.cache_view().items() if v not in (None, [], "")}
    st.json(cache or {"(empty)": True}, expanded=True)
    if ss.sess.pending:
        st.info(f"Waiting for an answer to: *{ss.sess.pending.clar.question}*")
    st.subheader("Status")
    st.markdown(f"Knowledge graph: {'🟢 connected' if graph_ok() else '🔴 unreachable'}  \n"
                f"Podium model: {model_ok()}  \n"
                f"OpenRouter key: {'set' if env('OPENROUTER_API_KEY') else 'missing'} · "
                f"Groq key: {'set' if env('GROQ_API_KEY') else 'missing'}")
    if st.button("New conversation", width="stretch"):
        ss.sess, ss.history, ss.pred, ss.prefill = Session(), [], None, None
        st.rerun()


# ------------------------------------------------------------------ chat rendering
def _dot(nodes, edges) -> str:
    lines = ['digraph G { rankdir=LR; bgcolor="transparent"; node [style=filled, fontname=Helvetica, '
             'fontsize=10, shape=box, color="#444444"]; edge [fontname=Helvetica, fontsize=9, color="#888888", '
             'fontcolor="#888888"];']
    for n in nodes:
        cap = n.caption.replace('"', "'")[:40]
        lines.append(f'"{n.id}" [label="{n.label}\\n{cap}", fillcolor="{LABEL_COLORS.get(n.label, "#cccccc")}"];')
    for e in edges:
        lines.append(f'"{e.source}" -> "{e.target}" [label="{e.type}"];')
    return "\n".join(lines + ["}"])


def render_trace(t):
    r = t.retrieval
    with st.expander("🔎 Retrieval trace", expanded=False):
        ir = t.intent
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Intent:** `{ir.label}` · **metric:** `{t.metric}`  \n"
                        f"**Classifier:** {ir.method} (score {ir.score:.2f}; runner-up `{ir.second_label}`"
                        f" {ir.second_score:.2f}){' · follow-up' if ir.is_followup else ''}")
            if t.evidence:
                st.caption("Evidence: " + "; ".join(map(str, t.evidence)))
        with c2:
            e = t.entities
            ent = {"drivers": [f"{d.name} (driverId {d.driverId})" for d in e.drivers],
                   "constructor": f"{e.constructor.name} ({e.constructor.constructorId})" if e.constructor else None,
                   "circuit": f"{e.circuit.name} ({e.circuit.circuitId})" if e.circuit else None,
                   "race": f"{e.race.year} {e.race.name} (raceId {e.race.raceId})" if e.race else None,
                   "season": e.season, "year_from": e.year_from, "year_to": e.year_to, "before_year": e.before_year}
            st.markdown("**Extracted entities**")
            st.json({k: v for k, v in ent.items() if v not in (None, [])})
        for n in t.notes:
            st.caption(f"ℹ️ {n}")
        if t.resolved_from:
            st.caption(f"Clarified question: *{t.resolved_from}*")
        if r is None:
            return
        st.markdown(f"**Template:** `{r.template_id}`")
        st.code(r.cypher, language="cypher")
        st.markdown("**Parameters**")
        st.json(r.params)
        if r.is_graph and r.nodes:
            st.markdown("**Subgraph**")
            st.graphviz_chart(_dot(r.nodes, r.edges), width="stretch")
            labels = {n.id: n.label for n in r.nodes}
            g1, g2 = st.columns(2)
            g1.markdown("Nodes")
            g1.dataframe(pd.DataFrame([{"id": n.id, "label": n.label, "caption": n.caption} for n in r.nodes]),
                         hide_index=True, width="stretch")
            g2.markdown("Edges")
            g2.dataframe(pd.DataFrame([{"source": e.source, "type": e.type, "target": e.target} for e in r.edges]),
                         hide_index=True, width="stretch")
            st.markdown("**Relationship statements**")
            st.code("\n".join(sorted({e.statement(labels) + f"   # {e.source} -> {e.target}" for e in r.edges})))
        elif r.rows:
            st.markdown("**Result value**")
            vis = [{k: v for k, v in row.items() if not k.endswith("Id")} for row in r.rows]
            st.dataframe(pd.DataFrame(vis), hide_index=True, width="stretch")
        st.caption(f"Scope: {r.scope_note}")
        st.markdown("**Raw results**")
        st.json(r.rows, expanded=False)
        if t.answers:
            st.markdown("**Prompt sent to the models**")
            st.code(t.answers[0].prompt, language="markdown")


def render_turn(t):
    if t.route == "qa":
        if t.answers:
            cols = st.columns(len(t.answers))
            for col, a in zip(cols, t.answers):
                with col:
                    st.markdown(f"**{a.model_id}**")
                    if a.ok:
                        st.markdown(a.text)
                        st.caption(f"{a.latency_s:.1f} s · {a.tokens_in} in / {a.tokens_out} out tokens"
                                   f"{' (estimated)' if a.tokens_estimated else ''}")
                    else:
                        st.error(API_ERROR)
                        st.markdown(f"From the knowledge graph: {t.text}")
        else:
            st.markdown(f"From the knowledge graph: {t.text}")
        render_trace(t)
    elif t.route == "no_data":
        st.warning(t.text)
        if t.retrieval is not None:
            render_trace(t)
    elif t.route == "oos":
        st.markdown(f"🚫 {t.text}")                    # refusal: no retrieval trace
    elif t.route == "predict":
        st.success(t.text)
        if st.button("Open prediction view", key=f"go_{id(t)}"):
            ss.view = "Prediction"
            st.rerun()
    else:                                               # clarify / rephrase
        st.markdown(f"❓ {t.text}")
        for n in t.notes:
            st.caption(f"ℹ️ {n}")


def chat_view():
    st.header("Ask the knowledge graph")
    st.caption("Examples: *How many wins did Hamilton have at Silverstone before 2020?* · *Who won the 2019 German "
               "Grand Prix?* · *And in 2020?* · *Predict Norris at the 2024 Miami Grand Prix starting P5*")
    for h in ss.history:
        with st.chat_message(h["role"]):
            if h["role"] == "user":
                st.markdown(h["text"])
            else:
                render_turn(h["turn"])
    msg = st.chat_input("Ask about Formula 1 results, qualifying, pit stops, seasons…")
    if msg:
        ss.history.append({"role": "user", "text": msg})
        chosen = [m for m in dict.fromkeys([ma, mb]) if m]
        with st.spinner("Retrieving from the knowledge graph and asking the models…"):
            t = handle(msg, ss.sess, chosen, few_shot=few)
        ss.history.append({"role": "assistant", "turn": t})
        if t.route == "predict":
            ss.prefill = (t.prediction_prefill, getattr(t, "prediction_info", {}))
            ss.pred = None
            ss.view = "Prediction"
        st.rerun()


# ------------------------------------------------------------------ prediction view
@st.cache_data(show_spinner=False)
def driver_options() -> list[tuple[int, str]]:
    from f1rag.prediction.features import modelling_table
    drv = pd.read_csv(ROOT / "data" / "raw" / "drivers.csv")
    used = set(modelling_table().query("year >= 2006")["driverId"])
    d = drv[drv.driverId.isin(used)]
    return sorted(((int(r.driverId), f"{r.forename} {r.surname}") for r in d.itertuples()), key=lambda x: x[1])


@st.cache_data(show_spinner=False)
def race_options(year: int) -> list[tuple[int, str, str]]:
    from f1rag.prediction.features import tables
    r = tables()["races"]
    r = r[r.year == year].sort_values("round")
    return [(int(x.raceId), x.name, str(x.date.date())) for x in r.itertuples()]


def _num(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


def prediction_view():
    from f1rag.prediction.features import build_features, default_row, derive_flags, feature_specs
    st.header("Podium prediction explainer")
    st.caption("The saved Milestone 1 model (Logistic Regression, threshold from M1 validation) scores one "
               "pre-race feature row. Contributions show what the model relies on, not causes.")

    # --- choose / load a driver and race
    with st.expander("Load features for a real driver and race (computed from the M1 CSVs, leakage-safe)",
                     expanded=ss.prefill is None):
        c1, c2, c3 = st.columns([2, 1, 2])
        dopts = driver_options()
        di = c1.selectbox("Driver", range(len(dopts)), format_func=lambda i: dopts[i][1],
                          index=next((i for i, d in enumerate(dopts) if d[1] == "Lando Norris"), 0))
        year = c2.selectbox("Season", list(range(2024, 2005, -1)))
        ropts = race_options(year)
        ri = c3.selectbox("Race", range(len(ropts)), format_func=lambda i: ropts[i][1])
        if st.button("Load pre-race features"):
            rid, rname, rdate = ropts[ri]
            row, info = build_features(DriverRef(*dopts[di]), RaceRef(rid, rname, year, rdate))
            ss.prefill, ss.pred = (row, info), None
            st.rerun()
        if st.button("Manual entry (start from training medians)"):
            ss.prefill, ss.pred = (default_row(), {"entered": False, "notes": ["Manual entry: every value is a "
                                                   "default until you change it."]}), None
            st.rerun()
    if ss.prefill is None:
        st.info("Load a driver and race above, ask in the chat (e.g. *Predict Norris at the 2024 Miami Grand "
                "Prix starting P5*), or start a manual entry.")
        return

    row, info = ss.prefill
    who = (f"{row.driver.name} · {row.race.year} {row.race.name} ({row.race.date})"
           if row.driver and row.race else "Manual feature row (no specific driver/race)")
    st.subheader(who)
    for n in info.get("notes", []):
        st.caption(f"ℹ️ {n}")
    st.caption("Legend: :gray[grey = default value (not supplied)] · :blue[blue = from your message] · "
               "plain = computed from earlier races")

    specs = feature_specs()
    with st.form("features"):
        cols = st.columns(3)
        entered: dict[str, float | None] = {}
        editable = [s for s in specs.values() if s.kind != "derived"]
        for k, sp in enumerate(editable):
            src = row.source.get(sp.name, "computed")
            v = _num(row.values.get(sp.name))
            is_rate = sp.kind == "rate"
            shown = None if v is None else (round(100 * v, 1) if is_rate else v)
            tag = {"default": " :gray[· default]", "user": " :blue[· from your message]"}.get(src, "")
            lab = sp.label + (" (%)" if is_rate else "")
            lab = f":gray[{lab}]{tag}" if src == "default" else lab + tag
            rng = f"0-100 %" if is_rate else f"{sp.lo:g}-{sp.hi:g}"
            helptext = f"{sp.help} Valid range: {rng}." + (" Optional." if sp.optional else " Required.")
            with cols[k % 3]:
                val = st.number_input(lab, value=None if shown is None else float(shown), step=1.0 if sp.kind == "int"
                                      else 0.1, format="%.0f" if sp.kind == "int" else "%.3f",
                                      help=helptext, key=f"f_{sp.name}_{id(row)}", placeholder="blank = missing")
            entered[sp.name] = None if val is None else (val / 100 if is_rate else val)
        flags = derive_flags({k: (float("nan") if v is None else v) for k, v in entered.items()})
        st.caption("Derived automatically (as in M1): grid_missing = %d · qualifying_available = %d · q1_missing = %d"
                   % (flags["grid_missing"], flags["qualifying_available"], flags["q1_missing"]))
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        errors = _validate_form(entered, specs)
        if errors:
            ss.pred = None
            st.error("Not predicted. Please fix:\n\n" + "\n".join(f"- {e}" for e in errors))
        else:
            _run_prediction(row, info, entered)
    if ss.pred:
        _show_prediction()


def _validate_form(entered, specs) -> list[str]:
    from f1rag.prediction.features import validate
    errs = validate(entered)
    out = []
    for e in errs:                                    # show rate limits in % like the form
        for sp in specs.values():
            if sp.kind == "rate" and e.startswith(sp.label + " must be between"):
                e = f"{sp.label} must be between 0 and 100 %."
        out.append(e)
    return out


def _run_prediction(row, info, entered):
    from f1rag.contracts import FeatureRow
    from f1rag.prediction.features import derive_flags
    from f1rag.prediction.model import predict
    from f1rag.retrieval.retrieve import pre_race_facts
    vals = derive_flags({k: (float("nan") if v is None else float(v)) for k, v in entered.items()})
    src = dict(row.source)
    for k, v in entered.items():                      # a changed value becomes "user"
        old = _num(row.values.get(k))
        if (old is None) != (v is None) or (old is not None and v is not None and abs(old - v) > 1e-9):
            src[k] = "user"
    fr = FeatureRow({c: vals[c] for c in FEATURE_COLUMNS}, src, row.driver, row.race)
    with st.spinner("Scoring and computing SHAP / LIME for this row…"):
        p = predict(fr)
    facts = []
    if row.driver and row.race:
        from f1rag.prediction.features import tables
        races = tables()["races"]
        circ = int(races.loc[races.raceId == row.race.raceId, "circuitId"].iloc[0])
        try:
            facts = pre_race_facts(row.driver.driverId, info.get("constructorId"), circ, row.race.date, row.race.year)
        except Exception:
            facts = []
        p.graph_facts = facts
        p.actual_finish = info.get("actual_finish") if info.get("entered") else None
    ss.pred = {"p": p, "row": fr, "who": (f"{row.driver.name} at the {row.race.year} {row.race.name}"
                                          if row.driver else "a manually entered driver and race"),
               "expl": None, "info": info}


def _show_prediction():
    from f1rag.llm.answer import explain
    from f1rag.llm.prompts import FEATURE_NAMES
    d = ss.pred
    p = d["p"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Podium probability", f"{100 * p.probability:.1f}%")
    m2.metric("Predicted class", p.predicted_class)
    m3.metric("Threshold (M1)", f"{100 * p.threshold:.0f}%")
    m4.metric("Actual finish", p.actual_finish if p.actual_finish else "unknown",
              help="positionText from the race result when this race and driver are in the data "
                   "(R = retired, W = withdrew, D = disqualified, N = not classified).")
    left, right = st.columns([1, 1])
    with left:
        st.image(p.plot_png, caption="Local SHAP explanation for this row (log-odds). Red pushes toward podium, "
                                     "blue away from it.")
    with right:
        st.markdown(f"**Explanation** · `{ma}`")
        if d["expl"] is None and ma:
            with st.spinner("Writing the explanation…"):
                d["expl"] = explain(p, d["row"].values, d["row"].source, d["who"], p.graph_facts, ma)
            _log_prediction(d)
        a = d["expl"]
        if a is None:
            from f1rag.llm.prompts import explanation_fallback
            st.markdown(explanation_fallback(p))
        elif a.ok:
            st.markdown(a.text)
            st.caption(f"{a.latency_s:.1f} s · {a.tokens_in} in / {a.tokens_out} out tokens")
        else:
            st.error(API_ERROR)
            st.markdown(a.text)
    with st.expander("Contributions, LIME and graph facts"):
        rows = [{"feature": FEATURE_NAMES[c.feature], "value": c.value, "SHAP (log-odds)": round(c.shap, 3),
                 "≈ change (pp)": c.prob_points, "direction": "up" if c.shap > 0 else "down"}
                for c in p.top_positive + p.top_negative]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown(f"**LIME** (local surrogate R² = {p.lime_fidelity:.2f}) top weights")
        st.dataframe(pd.DataFrame(p.lime_weights[:8], columns=["feature", "weight"]), hide_index=True)
        st.markdown("**Global SHAP importance (Milestone 1)**")
        st.dataframe(pd.DataFrame(p.global_shap[:8], columns=["feature", "mean |SHAP|"]), hide_index=True)
        for r in p.graph_facts:
            st.markdown(f"**Graph fact** `{r.template_id}` (races before {d['row'].race.date}): {r.fallback_text}")
            st.code(r.cypher, language="cypher")
        if d["expl"] is not None:
            st.markdown("**Explanation prompt**")
            st.code(d["expl"].prompt, language="markdown")


def _log_prediction(d):
    p, a = d["p"], d["expl"]
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    rec = {"time": datetime.now().isoformat(timespec="seconds"), "who": d["who"], "features": d["row"].values,
           "source": d["row"].source, "probability": p.probability, "class": p.predicted_class,
           "threshold": p.threshold, "top_positive": [c.__dict__ for c in p.top_positive],
           "top_negative": [c.__dict__ for c in p.top_negative], "facts": [r.fallback_text for r in p.graph_facts],
           "model": a.model_id if a else None, "ok": a.ok if a else None, "explanation": a.text if a else None,
           "prompt": a.prompt if a else None, "latency_s": a.latency_s if a else None,
           "tokens_in": a.tokens_in if a else None, "tokens_out": a.tokens_out if a else None}
    with open(LOG_DIR / "predictions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


if ss.view == "Chat":
    chat_view()
else:
    prediction_view()
