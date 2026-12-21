"""Interface Streamlit — Assistant documentaire dermatologique (semaine 3).

Lancement :  streamlit run app.py   (Ollama doit tourner avec qwen2.5:3b)
Prototype éducatif, non validé cliniquement.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import requests
import streamlit as st

import rag_core as rc

st.set_page_config(page_title="Dermatology RAG", page_icon="🩺", layout="wide")


@st.cache_resource(show_spinner="Loading BGE model, FAISS index and knowledge graph…")
def warm_up():
    # Charger modèles, index et graphe une seule fois pour toute la session
    rc.load_resources()
    rc.load_graph()
    return True


def ollama_ready():
    try:
        tags = requests.get(f"{rc.OLLAMA_URL}/api/tags", timeout=3).json()
        return rc.LLM_MODEL in [m["name"] for m in tags.get("models", [])]
    except requests.RequestException:
        return False


STATUS_LABELS = {
    "answered_unverified": ("success", "Answer generated (citations checked, content not clinically verified)"),
    "answered_partial_unverified": ("success", "Partial answer (some statements discarded)"),
    "refused_low_similarity": ("warning", "Abstention: no sufficiently similar passage"),
    "refused_after_correction": ("warning", "Abstention: context still insufficient after one corrective retrieval"),
    "refused_insufficient_context": ("warning", "Abstention: the LLM judged the context insufficient"),
    "rejected_truncated": ("error", "Generation truncated"),
    "rejected_invalid_structure": ("error", "Generation rejected (invalid structure or citations)"),
}

# --- Barre latérale -------------------------------------------------------
with st.sidebar:
    st.header("Configuration")
    config_name = st.radio("RAG pipeline", list(rc.PIPELINES))
    st.caption(
        f"Corpus V4 · {rc.RETRIEVAL['passages']:,} passages · BGE-small-en-v1.5 · "
        f"FAISS exact · top-{rc.TOP_K} · cosine threshold {rc.MIN_SIMILARITY} · {rc.LLM_MODEL} (T=0)"
    )
    st.divider()
    if ollama_ready():
        st.success(f"Ollama ready ({rc.LLM_MODEL})")
    else:
        st.error("Ollama not reachable. Run `ollama serve` and `ollama pull qwen2.5:3b`.")
    st.info("Educational prototype — not clinically validated. Not a diagnostic or prescription tool.")

# --- Zone principale --------------------------------------------------------
st.title("Dermatology documentary assistant")
st.caption("Vector RAG · Knowledge Graph · Hybrid retrieval (RRF) · Corrective variant inspired by CRAG")

mode = st.radio("Mode", ["Single configuration", "Compare the 3 configurations"],
                horizontal=True,
                help="Compare mode runs the same question through Vector, Hybrid and Corrective RAG.")

with st.form("ask"):
    question = st.text_input("Your question (English)",
                             placeholder="e.g. What are the recommended treatments for classical scabies?")
    submitted = st.form_submit_button("Search", type="primary")

# Historique conservé pendant la session : la dernière question reste affichée
if "history" not in st.session_state:
    st.session_state.history = []


def run_pipeline(name, q):
    try:
        return rc.PIPELINES[name](q), None
    except requests.RequestException as exc:
        return None, f"LLM call failed (is Ollama running?): {exc}"
    except Exception as exc:  # message lisible plutôt qu'une trace brute
        return None, f"Unexpected error: {exc}"


def render_result(out, compact=False):
    kind, label = STATUS_LABELS.get(out["status"], ("info", out["status"]))
    getattr(st, kind)(label)

    if compact:
        c1, c2 = st.columns(2)
        c1.metric("Time", f"{out['response_time']} s")
        c2.metric("Best cosine", f"{out['best_score']:.3f}")
        c3, c4 = st.columns(2)
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Processing time", f"{out['response_time']} s")
        c2.metric("Best cosine", f"{out['best_score']:.3f}")
    c3.metric("Attempts", out.get("attempts", 1))
    c4.metric("Graph relations", len(out.get("graph_relations", [])))

    st.markdown("**Answer**")
    st.markdown(out["answer"].replace("\n", "  \n"))
    if out["citations"]:
        st.caption("Citations: " + ", ".join(out["citations"])
                   + (" — all match retrieved passages" if out["citations_valid"] else " — INVALID citation detected"))

    if out.get("trace"):
        with st.expander("Corrective decisions (trace)", expanded=out.get("attempts", 1) > 1 and not compact):
            for step in out["trace"]:
                st.json(step, expanded=False)

    if out.get("graph_relations"):
        with st.expander("Knowledge-graph relations exploited"):
            for rel in out["graph_relations"]:
                st.markdown(f"- {rel}")

    st.markdown("**Source passages**")
    cited = set(out["citations"])
    for p in out["sources"]:
        ref = p.get("reference", "")
        tag = "cited" if ref in cited else "not cited"
        origin = p.get("origin", "vector")
        title_len = 45 if compact else 90
        with st.expander(f"[{ref}] {p['title'][:title_len]} — {origin} · cos {p['score']:.3f} · {tag}"):
            st.caption(f"{p.get('source')} · page {p.get('page')} · section {p.get('section') or '-'} · "
                       f"passage_id {p['passage_id']}")
            if p.get("source_url"):
                st.markdown(f"[Open source]({p['source_url']})")
            st.write(p["text"])
            if p.get("graph_relations"):
                st.caption("Supported relations: " + "; ".join(p["graph_relations"][:5]))


def render_entry(entry):
    st.markdown(f"### ❓ {entry['question']}")
    results = entry["results"]
    if len(results) == 1:
        name, (out, err) = next(iter(results.items()))
        st.caption(f"Configuration: {name}")
        if err:
            st.error(err)
        else:
            render_result(out)
        return

    # Tableau récapitulatif de la comparaison
    rows = []
    for name, (out, err) in results.items():
        if err:
            rows.append({"Configuration": name, "Status": "error", "Time (s)": None, "Best cosine": None,
                         "Attempts": None, "Graph passages": None, "Citations": ""})
        else:
            rows.append({
                "Configuration": name,
                "Status": STATUS_LABELS.get(out["status"], ("", out["status"]))[1],
                "Time (s)": out["response_time"],
                "Best cosine": round(out["best_score"], 3),
                "Attempts": out.get("attempts", 1),
                "Graph passages": sum(p.get("origin") in ("graph", "both") for p in out["sources"]),
                "Citations": ", ".join(out["citations"]),
            })
    st.dataframe(rows, hide_index=True, width="stretch")

    cols = st.columns(len(results))
    for col, (name, (out, err)) in zip(cols, results.items()):
        with col:
            st.markdown(f"#### {name}")
            if err:
                st.error(err)
            else:
                render_result(out, compact=True)


if submitted:
    if not question.strip():
        st.error("Please enter a question.")
        st.stop()
    q = question.strip()
    warm_up()
    names = list(rc.PIPELINES) if mode.startswith("Compare") else [config_name]
    results = {}
    for name in names:
        with st.spinner(f"Running {name}…"):
            results[name] = run_pipeline(name, q)
    st.session_state.history.append({"question": q, "results": results})

history = st.session_state.history
if history:
    render_entry(history[-1])
    if len(history) > 1:
        st.divider()
        labels = [f"{i + 1}. {h['question']} ({len(h['results'])} config.)" for i, h in enumerate(history[:-1])]
        choice = st.selectbox("Previous questions in this session", ["—"] + labels[::-1])
        if choice != "—":
            render_entry(history[int(choice.split(".")[0]) - 1])
    if st.button("Clear history"):
        st.session_state.history = []
        st.rerun()
