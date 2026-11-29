"""Advisor Agent: Agentic RAG with self-reflection plus a ReAct SQL lookup (Sprint 1 + 2).

Flow: ``retrieve`` -> ``reflect`` (conditional edge). If the retrieved curriculum
context is judged insufficient the query is reformulated by ``rewrite`` and the search
runs again (at most ``MAX_RAG_ATTEMPTS`` times). Then ``profile`` runs a ReAct loop
(model -> SQL tool -> model) to fetch the learner's record, and ``compose`` writes the
advice. Store or database failures degrade to "Unable to verify" instead of guessing.
"""
from typing import Dict

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from ..config import MAX_RAG_ATTEMPTS, UNABLE_TO_VERIFY
from ..llm import get_llm
from ..logging_utils import log_line, log_message
from ..state import OrchestratorState
from ..tools import db_queries, rag_retriever


def retrieve_node(state: OrchestratorState) -> Dict:
    """Search ChromaDB with the current query and record latency and sources.

    The first attempt uses the learner's own words; later attempts use the query
    reformulated by ``rewrite_node``.
    """
    query = state.get("query") or str(state["messages"][-1].content)
    res = rag_retriever.retrieve(query)
    attempts = state.get("rag_attempts", 0) + 1
    ok = (not res["error"]) and bool(res["chunks"]) and max(res["similarities"] or [0]) >= 0.10 \
        and rag_retriever.keyword_overlap(query, res["chunks"]) >= 0.5
    log_line(f"  [rag] attempt {attempts} query='{query[:70]}' -> {len(res['chunks'])} chunks, "
             f"{res['ms']} ms (budget ok={res['within_budget']}), sufficient={ok}")
    return {"query": query, "context": res["chunks"], "context_sources": res["sources"], "retrieval_ms": res["ms"],
            "rag_attempts": attempts, "context_ok": ok,
            "trace": [f"advisor: retrieve#{attempts} {len(res['chunks'])} chunks in {res['ms']} ms sufficient={ok}"
                      + (f" ERROR {res['error']}" if res["error"] else "")]}


def reflect_edge(state: OrchestratorState) -> str:
    """Self-reflection conditional edge: sufficient context -> profile, else search again."""
    if state.get("context_ok"):
        return "profile"
    if state.get("rag_attempts", 0) >= MAX_RAG_ATTEMPTS:
        return "profile"
    return "rewrite"


def rewrite_node(state: OrchestratorState) -> Dict:
    """Reformulate the query (the 'reflection' action) before the next retrieval."""
    new_q = str(get_llm("rewriter").invoke(state["query"]).content)
    if new_q == state["query"]:  # nothing to add -> stop wasting attempts
        return {"rag_stop": True, "trace": ["advisor: query could not be improved; stopping retries"]}
    log_line(f"  [rag] reflection: context insufficient, reformulating -> '{new_q[:90]}'")
    return {"query": new_q, "trace": ["advisor: reformulated query after weak context"]}


def after_rewrite(state: OrchestratorState) -> str:
    """Search again only if the rewrite changed the query and attempts remain."""
    return "profile" if state.get("rag_stop") or state.get("rag_attempts", 0) >= MAX_RAG_ATTEMPTS else "retrieve"


def _build_react():
    """Tiny ReAct loop: ``agent`` node calls the model, ``tools`` node runs the SQL tool."""
    llm = get_llm("react").bind_tools([db_queries.lookup_learner])

    def agent(state: MessagesState) -> Dict:
        reply = llm.invoke(state["messages"])
        log_message("advisor-react", reply)
        return {"messages": [reply]}

    def more(state: MessagesState) -> str:
        return "tools" if state["messages"][-1].tool_calls else END

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode([db_queries.lookup_learner]))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", more, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile()


def profile_node(state: OrchestratorState) -> Dict:
    """Run the ReAct agent to read the learner's SQLite record (skipped without a student id)."""
    sid = state.get("student_id")
    if not sid:
        return {"profile": {}, "trace": ["advisor: no student id, skipping SQL tool"]}
    prompt = HumanMessage(content=f"Fetch the record of {sid} to answer: {state['messages'][-1].content}")
    out = _build_react().invoke({"messages": [prompt]})
    for m in out["messages"]:
        if isinstance(m, ToolMessage):
            log_message("sql-tool", m)
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    record = db_queries.parse_record(tool_msgs[-1].content) if tool_msgs else {}
    return {"profile": record, "trace": [f"advisor: ReAct SQL lookup -> {'found' if record else 'unverified'}"]}


def best_sentences(query: str, chunks, sources, n: int = 2):
    """Pick the ``n`` sentences (across all retrieved chunks) sharing most content words with the query.

    Returns ``(text, source_names)`` so the answer can cite exactly where the facts came from.
    """
    import re
    generic = {"what", "should", "know", "recommend", "about", "would", "could", "tell", "please", "there"}
    words = {w for w in re.findall(r"\w+", query.lower()) if len(w) > 3 and w not in generic}
    pool = []
    for chunk, src in zip(chunks, sources):
        for sent in re.split(r"(?<=[.!?])\s+", re.sub(r"^#.*$", "", chunk, flags=re.M)):
            sent = " ".join(sent.split())
            if len(sent) > 30 and sent[0].isupper():  # skip fragments cut by the chunk overlap
                pool.append((sent, src))
    # rare words count more: weight = 1 / (number of sentences containing the word)
    tok = lambda t: set(re.findall(r"\w+", t.lower()))
    df = {w: sum(w in tok(sent) for sent, _ in pool) or 1 for w in words}
    scored = [(sum(1 / df[w] for w in words if w in tok(sent)), sent, src) for sent, src in pool]
    best = sorted(scored, key=lambda x: -x[0])[:n]
    return " ".join(x[1] for x in best), sorted({x[2] for x in best})


def compose_node(state: OrchestratorState) -> Dict:
    """Write the advice from the retrieved context and the learner record.

    The answer cites the curriculum sources. When context or database access failed it
    says "Unable to verify" for that part instead of inventing numbers.
    """
    lines = []
    if state.get("context_ok"):
        fact, cited = best_sentences(state["query"], state["context"], state["context_sources"])
        lines.append(f"From the curriculum ({', '.join(cited)}): {fact}")
    else:
        lines.append(f"{UNABLE_TO_VERIFY}: no curriculum passage answered this question reliably "
                     f"(search attempts: {state.get('rag_attempts', 0)}).")
    p = state.get("profile") or {}
    earlier = [m for m in state["messages"][:-1] if isinstance(m, HumanMessage)]
    if earlier:  # multi-turn memory restored by the MemorySaver checkpointer for this student's thread
        lines.append(f"(Continuing our conversation - your earlier question was: '{str(earlier[-1].content)[:80]}')")
    if p and "second" in str(state["messages"][-1].content).lower():
        employers = [e.strip() for e in str(p["preferred_employers"]).split(",")]
        lines.append(f"Your second preferred employer is {employers[1]}." if len(employers) > 1
                     else "You listed only one preferred employer.")
    if p:
        lines.append(f"{p['name']} ({p['learner_id']}, {p['track']}): {p['completed_modules']} modules completed, "
                     f"python score {p['python_score']}, target {p['target_salary_egp']:,} EGP/month, "
                     f"preferred employers {p['preferred_employers']}, status '{p['readiness']}'.")
    elif state.get("student_id"):
        lines.append(f"{UNABLE_TO_VERIFY}: the learner record for {state['student_id']} could not be read.")
    text = "\n".join(lines)
    return {"advice": text, "final_answer": text, "messages": [AIMessage(content=text)], "trace": ["advisor: advice composed"]}


def build_advisor_graph():
    """Compile the Advisor sub-graph (usable stand-alone or as an orchestrator node)."""
    g = StateGraph(OrchestratorState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("rewrite", rewrite_node)
    g.add_node("profile", profile_node)
    g.add_node("compose", compose_node)
    g.add_edge(START, "retrieve")
    g.add_conditional_edges("retrieve", reflect_edge, {"profile": "profile", "rewrite": "rewrite"})
    g.add_conditional_edges("rewrite", after_rewrite, {"retrieve": "retrieve", "profile": "profile"})
    g.add_edge("profile", "compose")
    g.add_edge("compose", END)
    return g.compile()
