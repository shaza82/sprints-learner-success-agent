"""Sandboxed Python runner for the Assessor (Sprint 1: custom Python REPL tool).

Student snippets are statically screened (AST) for dangerous imports and calls, then
executed in a *separate* interpreter process with a wall-clock timeout and memory /
CPU limits. stdout and the runtime error text are captured as grading evidence.
Failure of the runner itself (refused code, timeout, missing interpreter) raises
``ReplUnavailable`` - distinct from the learner's own bug, which is just evidence.
"""
import ast
import os
import subprocess
import sys
import tempfile
from typing import Any, Dict

TIMEOUT_SECONDS = 5
FORBIDDEN_MODULES = {"os", "sys", "subprocess", "socket", "shutil", "pathlib", "ctypes", "requests",
                     "urllib", "http", "importlib", "pickle", "multiprocessing", "threading"}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "open", "__import__", "input", "breakpoint"}


class ReplUnavailable(RuntimeError):
    """The sandbox refused or could not complete the run (not the learner's bug)."""


def screen_code(code: str) -> None:
    """Raise ``ReplUnavailable`` if the snippet imports or calls anything unsafe."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return  # a syntax error is the learner's bug; the interpreter reports it as evidence
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names = {(node.module or "").split(".")[0]}
        else:
            names = set()
        bad = names & FORBIDDEN_MODULES
        if bad:
            raise ReplUnavailable(f"import of {sorted(bad)[0]} is not allowed in the sandbox")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            raise ReplUnavailable(f"call to {node.func.id}() is not allowed in the sandbox")


def _limits() -> None:  # pragma: no cover - runs in the child process
    """Apply CPU-time and memory ceilings inside the sandbox child process."""
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_SECONDS, TIMEOUT_SECONDS))
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))


def run_python(code: str) -> Dict[str, Any]:
    """Execute ``code`` and return ``{"stdout", "error", "returncode"}``.

    ``error`` is the last line of the traceback when the learner's code crashed, else "".
    """
    screen_code(code)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "submission.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(code)
        try:
            proc = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
                                  cwd=tmp, env={"PATH": os.environ.get("PATH", "")},
                                  preexec_fn=_limits if os.name == "posix" else None)
        except subprocess.TimeoutExpired as exc:
            raise ReplUnavailable(f"execution exceeded {TIMEOUT_SECONDS}s") from exc
        except OSError as exc:
            raise ReplUnavailable(f"could not start interpreter ({exc})") from exc
    if proc.returncode < 0:  # killed by a signal, e.g. the CPU / memory limit
        raise ReplUnavailable(f"process terminated by signal {-proc.returncode} (resource limit)")
    err = proc.stderr.strip().splitlines()[-1] if proc.returncode != 0 and proc.stderr.strip() else ""
    return {"stdout": proc.stdout.strip(), "error": err, "returncode": proc.returncode}
