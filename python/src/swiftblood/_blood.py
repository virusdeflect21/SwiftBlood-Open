"""Thin host for Blood modules.

Core policy logic lives in ``blood/*.blood``. This module is only the
host: it parses/checks/evaluates the Blood subset (modules, typed
constants, pure functions over int/bool with arithmetic, comparison,
logic, if-then-else, and min/max/clamp) so Blood decisions drive the
Python API. It contains no policy of its own.
"""
from __future__ import annotations

import re
from importlib import resources
from typing import Any

from .errors import SwiftBloodError


class BloodError(SwiftBloodError):
    pass


_TOKEN = re.compile(
    r"\s*(?:(?P<comment>//[^\n]*)|(?P<num>\d+)|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>==|!=|>=|<=|[-+*/%<>(){}:;,=]))"
)


def _tokenize(src: str) -> list[str]:
    out, pos = [], 0
    while pos < len(src):
        m = _TOKEN.match(src, pos)
        if not m:
            if src[pos:].strip() == "":
                break
            raise BloodError("invalid Blood module")
        pos = m.end()
        if m.group("comment"):
            continue
        out.append(m.group("num") or m.group("ident") or m.group("op"))
    return out


class _Parser:
    def __init__(self, toks: list[str]):
        self.toks, self.i = toks, 0

    def peek(self) -> str | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def next(self, expect: str | None = None) -> str:
        t = self.peek()
        if t is None or (expect is not None and t != expect):
            raise BloodError("invalid Blood module")
        self.i += 1
        return t

    def accept(self, t: str) -> bool:
        if self.peek() == t:
            self.i += 1
            return True
        return False


# AST nodes are tuples: (kind, ...)
def _parse_expr(p: _Parser):
    if p.accept("if"):
        cond = _parse_expr(p)
        p.next("then")
        yes = _parse_expr(p)
        p.next("else")
        return ("if", cond, yes, _parse_expr(p))
    return _parse_or(p)


def _parse_or(p):
    node = _parse_and(p)
    while p.accept("or"):
        node = ("or", node, _parse_and(p))
    return node


def _parse_and(p):
    node = _parse_cmp(p)
    while p.accept("and"):
        node = ("and", node, _parse_cmp(p))
    return node


def _parse_cmp(p):
    node = _parse_add(p)
    while p.peek() in ("==", "!=", ">=", "<=", ">", "<"):
        node = ("bin", p.next(), node, _parse_add(p))
    return node


def _parse_add(p):
    node = _parse_mul(p)
    while p.peek() in ("+", "-"):
        node = ("bin", p.next(), node, _parse_mul(p))
    return node


def _parse_mul(p):
    node = _parse_unary(p)
    while p.peek() in ("*", "/", "%"):
        node = ("bin", p.next(), node, _parse_unary(p))
    return node


def _parse_unary(p):
    if p.accept("not"):
        return ("not", _parse_unary(p))
    if p.accept("-"):
        return ("neg", _parse_unary(p))
    return _parse_atom(p)


def _parse_atom(p):
    t = p.next()
    if t.isdigit():
        return ("num", int(t))
    if t in ("true", "false"):
        return ("bool", t == "true")
    if t == "(":
        node = _parse_expr(p)
        p.next(")")
        return node
    if p.accept("("):
        args = []
        if p.peek() != ")":
            args.append(_parse_expr(p))
            while p.accept(","):
                args.append(_parse_expr(p))
        p.next(")")
        return ("call", t, args)
    return ("ident", t)


class BloodModule:
    def __init__(self, name: str, consts: dict[str, Any], fns: dict[str, tuple[list[str], Any]]):
        self.name, self.consts, self.fns = name, consts, fns

    def call(self, fn: str, *args: Any, _depth: int = 0) -> Any:
        if fn in ("min", "max"):
            return (min if fn == "min" else max)(args)
        if fn == "clamp":
            v, lo, hi = args
            return max(lo, min(hi, v))
        if fn not in self.fns or _depth > 32:
            raise BloodError("invalid Blood module")
        params, body = self.fns[fn]
        if len(params) != len(args):
            raise BloodError("invalid Blood module")
        env = dict(self.consts)
        env.update(zip(params, args))
        return self._eval(body, env, _depth)

    def _eval(self, node, env, depth):
        kind = node[0]
        if kind in ("num", "bool"):
            return node[1]
        if kind == "ident":
            if node[1] not in env:
                raise BloodError("invalid Blood module")
            return env[node[1]]
        if kind == "if":
            return self._eval(node[2] if self._eval(node[1], env, depth) else node[3], env, depth)
        if kind == "and":
            return bool(self._eval(node[1], env, depth)) and bool(self._eval(node[2], env, depth))
        if kind == "or":
            return bool(self._eval(node[1], env, depth)) or bool(self._eval(node[2], env, depth))
        if kind == "not":
            return not self._eval(node[1], env, depth)
        if kind == "neg":
            return -self._eval(node[1], env, depth)
        if kind == "call":
            return self.call(node[1], *[self._eval(a, env, depth) for a in node[2]], _depth=depth + 1)
        if kind == "bin":
            _, op, lhs, rhs = node
            a, b = self._eval(lhs, env, depth), self._eval(rhs, env, depth)
            ops = {
                "+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b,
                "/": lambda: a // b, "%": lambda: a % b,
                "==": lambda: a == b, "!=": lambda: a != b,
                ">=": lambda: a >= b, "<=": lambda: a <= b,
                ">": lambda: a > b, "<": lambda: a < b,
            }
            return ops[op]()
        raise BloodError("invalid Blood module")


def parse_blood(src: str) -> BloodModule:
    p = _Parser(_tokenize(src))
    p.next("module")
    name = p.next()
    p.next(";")
    consts: dict[str, Any] = {}
    fns: dict[str, tuple[list[str], Any]] = {}
    raw_consts: list[tuple[str, Any]] = []
    while p.peek() is not None:
        if p.accept("const"):
            cname = p.next()
            p.next(":")
            p.next()  # type
            p.next("=")
            raw_consts.append((cname, _parse_expr(p)))
            p.next(";")
        elif p.accept("fn"):
            fname = p.next()
            p.next("(")
            params = []
            if p.peek() != ")":
                while True:
                    params.append(p.next())
                    p.next(":")
                    p.next()  # type
                    if not p.accept(","):
                        break
            p.next(")")
            if p.accept("-"):
                p.next(">")
                p.next()  # return type
            p.next("{")
            p.next("return")
            body = _parse_expr(p)
            p.next(";")
            p.next("}")
            if fname in fns:
                raise BloodError("invalid Blood module")
            fns[fname] = (params, body)
        else:
            raise BloodError("invalid Blood module")
    module = BloodModule(name, consts, fns)
    for cname, expr in raw_consts:
        if cname in consts:
            raise BloodError("invalid Blood module")
        consts[cname] = module._eval(expr, dict(consts), 0)
    # Check: every function body evaluates against dummy int/bool args is
    # too strict; instead verify identifiers resolve statically.
    known = set(consts) | set(fns) | {"min", "max", "clamp"}
    for params, body in fns.values():
        _check_idents(body, known | set(params))
    return module


def _check_idents(node, known: set[str]) -> None:
    kind = node[0]
    if kind == "ident" and node[1] not in known:
        raise BloodError("invalid Blood module")
    if kind == "call" and node[1] not in known:
        raise BloodError("invalid Blood module")
    for child in node[1:]:
        if isinstance(child, tuple):
            _check_idents(child, known)
        elif isinstance(child, list):
            for c in child:
                _check_idents(c, known)


_MODULES = ["engine", "memory", "prefill", "decode", "exactness", "streamsplice", "pulsecommit"]
_cache: dict[str, BloodModule] | None = None


def load_modules() -> dict[str, BloodModule]:
    global _cache
    if _cache is None:
        mods = {}
        base = resources.files("swiftblood").joinpath("blood")
        for name in _MODULES:
            src = base.joinpath(f"{name}.blood").read_text(encoding="utf-8")
            mod = parse_blood(src)
            if mod.name != name:
                raise BloodError("invalid Blood module")
            mods[name] = mod
        _cache = mods
    return _cache


def policy() -> dict[str, Any]:
    """Policy decisions computed by Blood modules (host only relays)."""
    m = load_modules()
    return {
        "presented_window": m["engine"].call("clamp_presented_window", m["memory"].consts["PRESENTED_WINDOW"]),
        "virtual_context_tokens": m["memory"].consts["VIRTUAL_CONTEXT_TOKENS"],
        "retrieval_k": m["memory"].consts["RETRIEVAL_K"],
        "chunk_words": m["memory"].consts["CHUNK_WORDS"],
        "prefill_chunk_default": m["prefill"].call("chunk_size", 8192),
        "ttft_budget_ms": m["prefill"].consts["TTFT_BUDGET_MS"],
        "decode_target_tps": m["decode"].consts["TARGET_TPS"],
        "vram_budget_bytes": m["exactness"].consts["VRAM_BUDGET_BYTES"],
        "ram_budget_bytes": m["exactness"].consts["RAM_BUDGET_BYTES"],
        "splice_repair_tokens": m["streamsplice"].call("repair_tokens", 8192),
        "pulse_gamma_default": m["pulsecommit"].consts["DEFAULT_GAMMA"],
        "modules": sorted(m),
    }
