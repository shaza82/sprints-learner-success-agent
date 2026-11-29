# Sprint 1 - Tools, the ReAct loop, SQL access and the Python REPL

A ReAct agent alternates between reasoning and acting. The model reads the conversation, decides whether a tool is needed, emits a tool call with arguments, receives the tool result as a ToolMessage and repeats until it can answer. The loop ends when the model returns an AIMessage that contains no tool call.

A tool is a plain Python function with a clear name, typed arguments and a docstring, because the docstring becomes the description the model reads when choosing tools. For database access the safest design is a narrow tool: it accepts a learner id, runs a parameterized SELECT against SQLite and returns only the columns the agent needs such as completed modules, target salary in EGP and preferred employers. Never let the model concatenate raw SQL strings.

Running student code is riskier. A Python REPL tool should run the snippet in a separate process with a timeout, capture stdout and the error text, and refuse dangerous imports. The captured output is evidence for grading: matching stdout supports a correctness score, a traceback explains why a submission failed.

Tools must fail politely. Wrap each tool body in try and except and return an Unable to verify message rather than crashing the graph.
