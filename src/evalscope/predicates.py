"""Compile the closed feature AST to an executable mask and two portable spellings.

No expression string is evaluated by the server. One traversal chooses the
boundary, null semantics and boolean structure for all three targets.
"""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass
from functools import reduce
from typing import Literal

import polars as pl

from .models import PredicateCondition, PredicateNode


@dataclass(frozen=True, slots=True)
class PredicatePlan:
    expr: pl.Expr
    polars: str
    pandas: str


def literal_column_name(name: str) -> str:
    """Polars treats `*` and anchored names as selectors, not column literals."""
    return (
        "^" + re.escape(name) + "$"
        if name == "*" or (name.startswith("^") and name.endswith("$"))
        else name
    )


def compile_predicate(node: PredicateNode) -> PredicatePlan:
    if not isinstance(node, PredicateCondition):
        parts = [compile_predicate(child) for child in node.children]
        op, symbol = (operator.and_, " & ") if node.operator == "and" else (operator.or_, " | ")
        return PredicatePlan(
            reduce(op, (part.expr for part in parts)),
            "(" + symbol.join(part.polars for part in parts) + ")",
            "(" + symbol.join(part.pandas for part in parts) + ")",
        )
    pl_name = literal_column_name(node.column)
    c, pp, pd = pl.col(pl_name), f"pl.col({pl_name!r})", f"df[{node.column!r}]"
    which, value, values = node.operator, node.value, list(node.values)
    missing = f"{pd}.isna()"
    if node.numeric or which in ("f32_le", "f32_gt"):
        # Only numeric columns support IEEE NaN. Normalize it consistently with pandas.
        c, pp = c.fill_nan(None), pp + ".fill_nan(None)"
        # Arrow floating arrays can have a *valid* IEEE NaN distinct from a null.
        missing = f"({pd}.isna() | ({pd} != {pd}).fillna(False))"
    present = f"(~{missing})" if node.numeric else f"{pd}.notna()"
    if which == "is_null":
        return PredicatePlan(c.is_null(), pp + ".is_null()", missing)
    if which == "is_not_null":
        return PredicatePlan(c.is_not_null(), pp + ".is_not_null()", present)
    if which in ("is_in", "not_in", "is_null_or_in"):
        member = c.is_in(values).fill_null(False)
        p_member = f"{pp}.is_in({values!r}).fill_null(False)"
        d_member = f"{pd}.isin({values!r})"
        if which == "is_in":
            return PredicatePlan(member, p_member, d_member)
        if which == "not_in":
            return PredicatePlan(
                c.is_not_null() & ~member,
                f"({pp}.is_not_null() & ~{p_member})",
                f"({present} & ~{d_member})",
            )
        return PredicatePlan(
            c.is_null() | member,
            f"({pp}.is_null() | {p_member})",
            f"({missing} | {d_member})",
        )
    if which == "ne_missing":
        return PredicatePlan(
            c.ne_missing(pl.lit(value)),
            f"{pp}.ne_missing(pl.lit({value!r}))",
            f"({missing} | ({pd} != {value!r}).fillna(False))",
        )
    if which in ("f32_le", "f32_gt"):
        assert node.impute is not None
        # sklearn converts the *observations*, not the double-precision split, to
        # float32. Widen afterwards to prevent scalar promotion rounding the split.
        c = c.cast(pl.Float32).fill_null(pl.lit(node.impute).cast(pl.Float32)).cast(pl.Float64)
        pp += (
            f".cast(pl.Float32).fill_null(pl.lit({node.impute!r}).cast(pl.Float32))"
            ".cast(pl.Float64)"
        )
        pd += f".astype('float32').fillna({node.impute!r}).astype('float32').astype('float64')"
        missing = f"{pd}.isna()"
    operations = {
        "lt": (operator.lt, "<"),
        "le": (operator.le, "<="),
        "gt": (operator.gt, ">"),
        "ge": (operator.ge, ">="),
        "eq": (operator.eq, "=="),
        "ne": (operator.ne, "!="),
        "f32_le": (operator.le, "<="),
        "f32_gt": (operator.gt, ">"),
    }
    compare, symbol = operations[which]
    return PredicatePlan(
        compare(c, pl.lit(value)).fill_null(False),
        f"({pp} {symbol} pl.lit({value!r})).fill_null(False)",
        f"((~{missing}) & ({pd} {symbol} {value!r}).fillna(False))",
    )


def predicate_expr(node: PredicateNode) -> pl.Expr:
    return compile_predicate(node).expr


def predicate_code(node: PredicateNode, language: Literal["polars", "pandas"]) -> str:
    """Mask expression; generated examples assume the aligned input is named df."""
    plan = compile_predicate(node)
    return plan.polars if language == "polars" else plan.pandas


def predicate_label(node: PredicateNode) -> str:
    if not isinstance(node, PredicateCondition):
        glue = " AND " if node.operator == "and" else " OR "
        return glue.join(
            predicate_label(child)
            if isinstance(child, PredicateCondition)
            else f"({predicate_label(child)})"
            for child in node.children
        )
    c, op, v = node.column, node.operator, node.value
    if op == "is_null":
        return f"{c} is missing"
    if op == "is_not_null":
        return f"{c} is present"
    if op == "ne_missing":
        return f"{c} ≠ {v!r} (including missing)"
    if op in ("is_in", "not_in", "is_null_or_in"):
        suffix = " or missing" if op == "is_null_or_in" else ""
        return f"{c} {'not in' if op == 'not_in' else 'in'} {list(node.values)!r}{suffix}"
    sign = {
        "lt": "<",
        "le": "≤",
        "f32_le": "≤",
        "gt": ">",
        "f32_gt": ">",
        "ge": "≥",
        "eq": "=",
        "ne": "≠",
    }[op]
    return f"{c} {sign} {v!r}"
