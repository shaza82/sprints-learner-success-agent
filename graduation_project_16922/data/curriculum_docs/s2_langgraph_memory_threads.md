# Sprint 2 - Checkpointers, MemorySaver and thread ids

Without memory every call to a graph starts from nothing, which is why a chatbot forgets the previous turn. A checkpointer saves the state after each step. MemorySaver keeps those snapshots in process memory and is ideal for development and teaching; production systems swap it for a database-backed saver without changing the graph.

Snapshots are grouped by thread id, passed in the configurable section of the run config. Each student receives a unique thread id so that one learner's conversation never leaks into another's. When the same thread id is used again the graph resumes with the stored messages, giving multi-turn memory and preventing context amnesia across sessions.

A checkpointer is also what makes human in the loop possible: the paused state has to be stored somewhere so that execution can continue later from exactly the same point.
