# Sprint 2 - StateGraph, TypedDict state and conditional routing

LangGraph models an application as a graph. Nodes are functions that receive the current state and return a partial update. Edges decide which node runs next. The shared state is declared as a TypedDict, and fields that should accumulate, such as the message list, carry a reducer like add_messages so that updates are appended instead of replacing the old value.

Routing is done with conditional edges. A router function inspects the state, for example the detected intent of the learner's message, and returns the name of the next node. In the Sprints orchestrator one router sends advice questions to the Advisor and code submissions to the Assessor. Because routing is explicit, the path of every request can be logged and tested.

Graphs are compiled before use. Compilation validates that every edge points to a real node and lets you attach a checkpointer. Dynamic routing must be built with graph edges rather than a linear chain, since a chain cannot loop back or branch on state.
