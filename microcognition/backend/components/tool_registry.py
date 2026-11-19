"""Deterministic Tool Registry and isolated execution layer."""

from __future__ import annotations

import ast
import math
import operator
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

from pydantic import BaseModel, Field


class ToolSpec(BaseModel):
    name: str
    description: str
    input_schema: dict[str, str]
    output_schema: dict[str, str]
    resource_limits: dict[str, Any] = Field(default_factory=dict)
    timeout_sec: float = 2.0
    permissions: list[str] = Field(default_factory=list)
    verified: bool = True


class ToolResult(BaseModel):
    tool: str
    passed: bool
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    elapsed_ms: float = 0.0
    error: str | None = None


browser_python_check: Callable

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_math(expr: str) -> float:
    node = ast.parse(expr.strip(), mode="eval").body

    def _eval(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return _SAFE_OPS[type(n.op)](_eval(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            right = _eval(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large")
            return _SAFE_OPS[type(n.op)](_eval(n.left), right)
        raise ValueError("Unsupported mathematical expression")

    return _eval(node)


def _sandbox_preexec(cpu_sec: int, mem_bytes: int):
    import resource

    def _apply():
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
        except Exception:
            pass

    return _apply


def _tool_python_exec(args: dict, spec: ToolSpec) -> ToolResult:
    code = str(args.get("code") or "").strip()
    expected_stdout = args.get("expected_stdout")
    if not code:
        return ToolResult(tool=spec.name, passed=False, exit_code=1, error="empty_code")
    try:
        ast.parse(code)
    except SyntaxError as err:
        return ToolResult(
            tool=spec.name,
            passed=False,
            exit_code=1,
            stderr=str(err),
            error=f"syntax_error: {err.msg}",
        )

    if sys.platform == "emscripten":
        result = browser_python_check(code, spec.timeout_sec)
        stdout = (result.get("stdout") or "").strip()
        stderr = (result.get("stderr") or "").strip()
        exit_code = result.get("exit_code", -1)
        if result.get("error"):
            return ToolResult(tool=spec.name, passed=False, exit_code=exit_code,
                              stdout=stdout, stderr=stderr, error=result["error"])
    else:
        mem_mb = int(spec.resource_limits.get("memory_mb", 128))
        cpu_sec = max(1, int(math.ceil(spec.timeout_sec)))
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-S", "-c", code],
                    cwd=tmpdir,
                    capture_output=True,
                    timeout=spec.timeout_sec,
                    env={"PATH": os.environ.get("PATH", ""), "HOME": tmpdir},
                    preexec_fn=_sandbox_preexec(cpu_sec, mem_mb * 1024 * 1024),
                )
            except subprocess.TimeoutExpired:
                return ToolResult(
                    tool=spec.name,
                    passed=False,
                    exit_code=-1,
                    error="execution_timeout",
                )
        stdout = proc.stdout.decode("utf-8", errors="replace").strip()
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        exit_code = proc.returncode
    if exit_code != 0:
        err_line = stderr.splitlines()[-1] if stderr else str(exit_code)
        return ToolResult(tool=spec.name, passed=False, exit_code=exit_code,
                          stdout=stdout, stderr=stderr, error=f"runtime_error: {err_line}")
    if expected_stdout is not None and stdout != str(expected_stdout).strip():
        return ToolResult(
            tool=spec.name,
            passed=False,
            exit_code=0,
            stdout=stdout,
            stderr=stderr,
            error="output_mismatch",
        )
    return ToolResult(
        tool=spec.name,
        passed=True,
        exit_code=0,
        stdout=stdout,
        stderr=stderr,
    )


def _tool_unit_test(args: dict, spec: ToolSpec) -> ToolResult:
    code = str(args.get("code") or "").strip()
    tests = str(args.get("tests") or "").strip()
    combined = f"{code}\n\n{tests}".strip()
    return _tool_python_exec({"code": combined}, spec)


def _tool_math_verify(args: dict, spec: ToolSpec) -> ToolResult:
    expr = str(args.get("expression") or "").strip()
    expected = args.get("expected")
    if not expr:
        return ToolResult(tool=spec.name, passed=False, exit_code=1, error="empty_expression")
    try:
        if "=" in expr and "==" not in expr:
            lhs, rhs = expr.split("=", 1)
            lval = _safe_eval_math(lhs)
            rval = _safe_eval_math(rhs)
            ok = math.isclose(lval, rval, rel_tol=1e-6, abs_tol=1e-6)
            return ToolResult(
                tool=spec.name,
                passed=ok,
                data={"lhs": lval, "rhs": rval},
                error=None if ok else "equation_not_equal",
            )
        val = _safe_eval_math(expr)
        if expected is not None:
            exp_val = float(expected)
            ok = math.isclose(val, exp_val, rel_tol=1e-6, abs_tol=1e-6)
            return ToolResult(
                tool=spec.name,
                passed=ok,
                data={"value": val, "expected": exp_val},
                error=None if ok else "numeric_mismatch",
            )
        return ToolResult(tool=spec.name, passed=True, data={"value": val})
    except Exception as err:
        return ToolResult(tool=spec.name, passed=False, exit_code=1, error=str(err))


def _tool_schema_validate(args: dict, spec: ToolSpec) -> ToolResult:
    record = args.get("record")
    required = args.get("required_fields") or []
    if not isinstance(record, dict):
        return ToolResult(tool=spec.name, passed=False, exit_code=1, error="record_not_dict")
    for field in required:
        if field not in record:
            return ToolResult(
                tool=spec.name,
                passed=False,
                exit_code=1,
                error=f"missing_field:{field}",
            )
    return ToolResult(tool=spec.name, passed=True, data={"fields": len(record)})


def _tool_source_verify(args: dict, spec: ToolSpec) -> ToolResult:
    claim = str(args.get("claim") or "")
    evidence = str(args.get("evidence") or "")
    claim_toks = set(re.findall(r"[a-z0-9_]{3,}", claim.lower()))
    ev_toks = set(re.findall(r"[a-z0-9_]{3,}", evidence.lower()))
    overlap = len(claim_toks & ev_toks)
    ratio = overlap / max(1, len(claim_toks))
    passed = overlap > 0
    return ToolResult(
        tool=spec.name,
        passed=passed,
        data={"overlap_tokens": overlap, "overlap_ratio": round(ratio, 3)},
        error=None if passed else "ungrounded_in_source_chunk",
    )


class ToolRegistry:
    def __init__(self):
        self._specs: dict[str, ToolSpec] = {}
        self._handlers: dict[str, Callable[[dict, ToolSpec], ToolResult]] = {}
        self.register_defaults()

    def register(self, spec: ToolSpec, handler: Callable[[dict, ToolSpec], ToolResult]):
        self._specs[spec.name] = spec
        self._handlers[spec.name] = handler

    def register_defaults(self):
        self.register(
            ToolSpec(
                name="python_exec",
                description="Execute Python code in an isolated subprocess with CPU, memory, and timeout limits.",
                input_schema={"code": "str", "expected_stdout": "str|None"},
                output_schema={"passed": "bool", "stdout": "str", "stderr": "str"},
                resource_limits={"memory_mb": 128, "network": False, "fs": "isolated_tmp"},
                timeout_sec=2.0,
                permissions=["sandbox_exec"],
            ),
            _tool_python_exec,
        )
        self.register(
            ToolSpec(
                name="unit_test",
                description="Execute generated Python code with unit test assertions in isolation.",
                input_schema={"code": "str", "tests": "str"},
                output_schema={"passed": "bool", "stdout": "str", "stderr": "str"},
                resource_limits={"memory_mb": 128, "network": False, "fs": "isolated_tmp"},
                timeout_sec=2.0,
                permissions=["sandbox_exec"],
            ),
            _tool_unit_test,
        )
        self.register(
            ToolSpec(
                name="math_verify",
                description="Deterministically evaluate arithmetic expressions and equations.",
                input_schema={"expression": "str", "expected": "float|None"},
                output_schema={"passed": "bool", "data": "dict"},
                resource_limits={"memory_mb": 16},
                timeout_sec=0.5,
                permissions=["deterministic_compute"],
            ),
            _tool_math_verify,
        )
        self.register(
            ToolSpec(
                name="schema_validate",
                description="Validate a JSON record against required schema fields.",
                input_schema={"record": "dict", "required_fields": "list[str]"},
                output_schema={"passed": "bool"},
                resource_limits={"memory_mb": 16},
                timeout_sec=0.5,
                permissions=["deterministic_compute"],
            ),
            _tool_schema_validate,
        )
        self.register(
            ToolSpec(
                name="source_verify",
                description="Verify lexical grounding of a claim against retrieved source evidence.",
                input_schema={"claim": "str", "evidence": "str"},
                output_schema={"passed": "bool", "data": "dict"},
                resource_limits={"memory_mb": 16},
                timeout_sec=0.5,
                permissions=["deterministic_compute"],
            ),
            _tool_source_verify,
        )
        from backend.components.email_tools import register_email_tools
        from backend.components.chat_tools import register_chat_tools

        register_email_tools(self)
        register_chat_tools(self)
        from backend.goals.tools import register_goal_tools

        register_goal_tools(self)

    def list_tools(self) -> list[dict]:
        return [s.model_dump() for s in self._specs.values()]

    def invoke(
        self,
        name: str,
        args: dict,
        *,
        allowed_permissions: set[str] | None = None,
    ) -> ToolResult:
        spec = self._specs.get(name)
        handler = self._handlers.get(name)
        if not spec or not handler:
            return ToolResult(tool=name, passed=False, exit_code=1, error=f"unknown_tool:{name}")
        if allowed_permissions is not None and not set(spec.permissions).issubset(allowed_permissions):
            return ToolResult(tool=name, passed=False, exit_code=1, error=f"permission_denied:{name}")
        if not isinstance(args, dict):
            return ToolResult(tool=name, passed=False, exit_code=1, error="invalid_arguments")
        start = time.perf_counter()
        result = handler(args, spec)
        result.elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return result


TOOL_REGISTRY = ToolRegistry()
