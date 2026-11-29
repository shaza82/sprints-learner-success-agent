# Sprint 2 - Agentic RAG and self-reflection

Plain RAG retrieves once and answers. Agentic RAG adds judgment. After retrieval a reflection step asks whether the retrieved chunks are sufficient to answer the question. If the evidence is weak, the agent reformulates the query, for example by expanding it with synonyms or domain terms, and searches again. A counter in the state limits the number of attempts so the loop always terminates.

In graph terms the reflection is a conditional edge: sufficient context goes to the answer node, insufficient context goes back to the retrieve node through a rewrite node. Logging the query at every attempt makes the behaviour auditable.

Sufficiency can be estimated cheaply, for instance by the number of retrieved chunks above a similarity threshold and by overlap between question keywords and the context, before spending tokens on an LLM judge.
