"""Verbose message tracing for the Agentic Protocol requirement.

``log_message`` prints every HumanMessage / AIMessage / ToolMessage that crosses an
agent boundary (type, sender, tool_call_id, content) and appends it to
``outputs/run_log.txt`` so an evaluator can trace a whole run afterwards.
"""
import sys
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from .config import RUN_LOG

VERBOSE = True


def log_line(text: str) -> None:
    """Print one trace line and mirror it into the run log file."""
    if VERBOSE:
        print(text, file=sys.stdout, flush=True)
    RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
    with RUN_LOG.open("a", encoding="utf-8") as fh:
        fh.write(text + "\n")


def log_message(sender: str, msg: BaseMessage) -> None:
    """Log a protocol message in a stable ``[Type] sender -> ...`` format."""
    kind = type(msg).__name__
    extra = ""
    if isinstance(msg, ToolMessage):
        extra = f" tool_call_id={msg.tool_call_id}"
    elif isinstance(msg, AIMessage) and msg.tool_calls:
        extra = " tool_calls=" + ",".join(f"{c['name']}({c['args']})" for c in msg.tool_calls)
    body = str(msg.content).replace("\n", " ")[:220]
    log_line(f"  [{kind}] {sender}{extra} :: {body}")
