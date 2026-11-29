# Sprint 2 - Evaluator-Optimizer, human in the loop and agent protocols

The evaluator-optimizer pattern pairs a generator with a critic. The generator produces a first answer, the critic reviews it against an explicit rubric, and if the review fails the critique is fed back so the generator can improve. Because each loop spends tokens and time, the number of refinements must be capped; the Sprints rule is a maximum of three iterations, after which the best attempt is returned together with a note.

High-stakes actions need a person. LangGraph provides the interrupt primitive: a node calls interrupt with a payload, execution pauses, the payload is surfaced to the caller and the graph waits. A reviewer resumes the run with a Command that carries the decision. A checkpointer is mandatory because the paused state must survive the pause. In the career orchestrator a placement recommendation for a tier-1 partner such as Fawry is never released before a human approves it.

Agents communicate through typed messages. HumanMessage is input from a person, AIMessage is model output including tool calls and ToolMessage is the result of a tool call linked by tool_call_id. Enforcing these schemas between orchestrator and workers and printing them in verbose logs makes every hand-off traceable.
