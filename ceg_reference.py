#!/usr/bin/env python3
"""Reference implementation of Context-Evidence Graphs (CEGs), version 3.9.

This implementation uses only the Python standard library and was tested
with CPython 3.12.12. It implements the structures and checks defined in
the accompanying manuscript.

  I1  Referential closure, atom well-formedness, context-poset validity and
      full-schema atom-to-corpus binding.
  I2  Reversible, state-guarded curation patch ledger over strict RFC 6901
      JSON pointers and an RFC 8785 (JCS) canonical form restricted to
      float-free documents.
  I3  Proposition grounding in three tiers:
        I3_tok    role-typed, Unicode- and homoglyph-hardened numeral grounding,
        I3_clause two-level citation scoping, parenthetical/range unit, arm-order
                  and polarity checks over synthesis prose (a lint, not a proof),
        I3_typed  exact field-wise equality between typed propositions and
                  evidence atoms, with promotion coverage.
  I4  Context-transfer classification on a finite product poset, with unconditional
      target-context and prospective-falsifier gate validation.
  I5  Primary-source and figure-digitization promotion gate.
  I6  Non-vacuity, positive-claim support requirement and support/counter-evidence
      disjointness.

The prose tiers are deliberately conservative heuristics with measured false
acceptances and false rejections (see the synthetic and real-text benchmarks).
Guarantees attach to the typed layer and to the ledger, not to free prose.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys
import types
from typing import Any, Literal, Mapping, Sequence
import unicodedata

REFERENCE_VERSION = "3.9"


# ---------------------------------------------------------------------------
# Canonical JSON (RFC 8785 restricted to float-free documents) and hashing
# ---------------------------------------------------------------------------

_MAX_SAFE_INTEGER = 2**53 - 1


def _jcs_string(s: str) -> str:
    out = ['"']
    for ch in s:
        cp = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\f":
            out.append("\\f")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif cp < 0x20:
            out.append(f"\\u{cp:04x}")
        elif 0xD800 <= cp <= 0xDFFF:
            raise ValueError("CANONICAL_JSON_LONE_SURROGATE")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _jcs(obj: Any) -> str:
    if obj is None:
        return "null"
    if obj is True:
        return "true"
    if obj is False:
        return "false"
    if type(obj) is int:
        if abs(obj) > _MAX_SAFE_INTEGER:
            raise ValueError(f"CANONICAL_JSON_INTEGER_OUT_OF_RANGE: {obj}")
        return str(obj)
    if isinstance(obj, float):
        raise ValueError("CANONICAL_JSON_FLOAT_FORBIDDEN: carry non-integers as decimal strings")
    if type(obj) is str:
        return _jcs_string(obj)
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(_jcs(x) for x in obj) + "]"
    if isinstance(obj, dict):
        encoded_items: list[tuple[bytes, str, Any]] = []
        for k, v in obj.items():
            if type(k) is not str:
                raise ValueError(f"CANONICAL_JSON_NON_STRING_KEY: {k!r}")
            kj = _jcs_string(k)
            encoded_items.append((k.encode("utf-16-be"), kj, v))
        encoded_items.sort(key=lambda item: item[0])
        return "{" + ",".join(kj + ":" + _jcs(v) for _, kj, v in encoded_items) + "}"
    raise ValueError(f"CANONICAL_JSON_UNSUPPORTED_TYPE: {type(obj).__name__}")


def canonical_json_bytes(obj: Any) -> bytes:
    """RFC 8785 canonical UTF-8 bytes for float-free JSON values.

    Object keys are ordered by UTF-16 code units as RFC 8785 requires. Floats
    are rejected so that no number-serialization rule is ever exercised:
    non-integer quantities are carried as decimal strings.
    """
    return _jcs(obj).encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    """SHA-256 hex digest of the canonical JSON form."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def _json_equal(a: Any, b: Any) -> bool:
    """Type-strict JSON equality (True != 1, "1" != 1)."""
    return canonical_json_bytes(a) == canonical_json_bytes(b)


def _json_clone(obj: Any) -> Any:
    """Independent copy as a JSON tree.

    A round trip through the canonical form removes any sharing of sub-objects
    between studies, so an edit to one study can never reach another through an
    aliased container (copy.deepcopy would preserve such sharing).
    """
    return json.loads(canonical_json_bytes(obj).decode("utf-8"))


# ---------------------------------------------------------------------------
# Zero-cache source-pinned module loading, single-read JSON & package hygiene
# ---------------------------------------------------------------------------

def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ValueError(f"NON_FINITE_JSON_CONSTANT: {token!r}")


def _reject_duplicate_json_members(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """`object_pairs_hook` that refuses an object with a repeated member name (RFC 8259 leaves it undefined)."""
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"CANONICAL_JSON_DUPLICATE_KEY: {k!r}")
        out[k] = v
    return out


def _resolve_contained_path(root_dir: str | Path, rel_path: str | Path) -> Path:
    """Resolve `rel_path` strictly inside `root_dir`, rejecting absolute, `..` or symlink traversal."""
    root = Path(root_dir)
    if root.is_symlink():
        raise ValueError(f"HYGIENE_PATH_OR_SYMLINK_TRAVERSAL: symlink root {str(root)!r}")
    root_resolved = root.resolve()
    rel = Path(rel_path)
    if not str(rel) or rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"HYGIENE_PATH_OR_SYMLINK_TRAVERSAL: {str(rel)!r}")
    cur = root_resolved
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"HYGIENE_PATH_OR_SYMLINK_TRAVERSAL: symlink component {str(cur)!r}")
    resolved = cur.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"HYGIENE_PATH_OR_SYMLINK_TRAVERSAL: escaped root {str(rel)!r}") from exc
    return resolved


def load_json_single_read(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    root_dir: str | Path | None = None,
) -> tuple[Any, str, int]:
    """Read a UTF-8 JSON file once (`read_bytes -> sha256 -> json.loads`), rejecting NaN/Infinity and repeated member names."""
    target = _resolve_contained_path(root_dir, path) if root_dir is not None else Path(path)
    if root_dir is None and target.is_symlink():
        raise ValueError(f"HYGIENE_PATH_OR_SYMLINK_TRAVERSAL: symlink target {str(target)!r}")
    raw_bytes = target.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            f"JSON_SHA256_MISMATCH: expected {expected_sha256}, got {actual_sha256} for {target.name!r}"
        )
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"INVALID_UTF8_JSON_BYTES: {target.name!r}") from exc
    parsed = json.loads(
        text,
        parse_constant=_reject_nonfinite_json_constant,
        object_pairs_hook=_reject_duplicate_json_members,
    )
    return parsed, actual_sha256, len(raw_bytes)


def load_source_pinned_module(
    module_name: str,
    source_path: str | Path,
    *,
    expected_sha256: str | None = None,
    root_dir: str | Path | None = None,
) -> types.ModuleType:
    """Load a local Python module directly from SHA-256-verified source bytes.

    Compiles `raw_bytes` via `compile(raw_bytes, str(path), "exec")` with
    `mod.__cached__ = None` rather than `importlib.util.spec_from_file_location`
    or `importlib.reload`, eliminating `.pyc` cache lookup even when Python runs
    without `-B` under a poisoned `PYTHONPYCACHEPREFIX`.
    """
    target = _resolve_contained_path(root_dir, source_path) if root_dir is not None else Path(source_path)
    if root_dir is None and target.is_symlink():
        raise ValueError(f"HYGIENE_PATH_OR_SYMLINK_TRAVERSAL: symlink module {str(target)!r}")
    target = target.resolve()
    raw_bytes = target.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            f"SOURCE_MODULE_SHA256_MISMATCH: expected {expected_sha256}, got {actual_sha256} for {target.name!r}"
        )
    raw_bytes.decode("utf-8")
    code = compile(raw_bytes, str(target), "exec", dont_inherit=True)
    mod = types.ModuleType(module_name)
    mod.__file__ = str(target)
    mod.__cached__ = None
    mod.__loader__ = None
    mod.__package__ = ""
    mod.__dict__["__source_sha256__"] = actual_sha256
    sys.modules[module_name] = mod
    exec(code, mod.__dict__)
    return mod


def verify_chunk_or_package_hygiene(
    root_dir: str | Path,
    manifest_entries: Sequence[Mapping[str, Any]],
    *,
    byte_budget: int,
    token_budget: int | None = None,
) -> list[str]:
    """Verify package/chunk manifest hygiene without bare `assert` (identical under `python3 -O`).

    Rejects non-positive byte/token budgets, path or symlink traversal outside
    `root_dir`, `utf8_bytes` drift against the single-read byte buffer, SHA-256
    drift, invalid UTF-8, and `NaN`/`Infinity` JSON constants.
    """
    errs: list[str] = []
    if type(byte_budget) is not int or byte_budget <= 0:
        errs.append(f"HYGIENE_NON_POSITIVE_BUDGET: byte_budget={byte_budget!r}")
    if token_budget is not None and (type(token_budget) is not int or token_budget <= 0):
        errs.append(f"HYGIENE_NON_POSITIVE_BUDGET: token_budget={token_budget!r}")
    if errs:
        return errs

    for idx, entry in enumerate(manifest_entries):
        rel = entry.get("path")
        if not isinstance(rel, str) or not rel:
            errs.append(f"HYGIENE_INVALID_ENTRY_PATH[{idx}]: {rel!r}")
            continue
        try:
            target = _resolve_contained_path(root_dir, rel)
        except ValueError as exc:
            errs.append(str(exc))
            continue
        if not target.is_file():
            errs.append(f"HYGIENE_MISSING_FILE: {rel!r}")
            continue
        raw = target.read_bytes()
        actual_len = len(raw)
        if actual_len > byte_budget:
            errs.append(f"HYGIENE_BYTE_BUDGET_EXCEEDED ({rel}): {actual_len} > {byte_budget}")
        expected_bytes = entry.get("utf8_bytes")
        if expected_bytes is not None:
            if type(expected_bytes) is not int or expected_bytes < 0 or expected_bytes != actual_len:
                errs.append(
                    f"HYGIENE_UTF8_BYTES_DRIFT ({rel}): declared {expected_bytes!r} != actual {actual_len}"
                )
        expected_sha = entry.get("sha256")
        actual_sha = hashlib.sha256(raw).hexdigest()
        if expected_sha is not None and expected_sha != actual_sha:
            errs.append(f"HYGIENE_SHA256_MISMATCH ({rel}): declared {expected_sha!r} != actual {actual_sha}")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            errs.append(f"HYGIENE_INVALID_UTF8 ({rel})")
            continue
        if token_budget is not None:
            approx_tokens = len(text.split())
            if approx_tokens > token_budget:
                errs.append(f"HYGIENE_TOKEN_BUDGET_EXCEEDED ({rel}): {approx_tokens} > {token_budget}")
        if entry.get("require_json", rel.endswith(".json")):
            try:
                data = json.loads(text, parse_constant=_reject_nonfinite_json_constant,
                                  object_pairs_hook=_reject_duplicate_json_members)
                _reject_json_floats(data)
            except ValueError as exc:
                errs.append(f"HYGIENE_NON_FINITE_OR_INVALID_JSON ({rel}): {exc}")
    return errs


# ---------------------------------------------------------------------------
# Strict RFC 6901 pointers and the reversible patch ledger (Invariant I2)
# ---------------------------------------------------------------------------

_ARRAY_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")


def parse_json_pointer(pointer: str) -> list[str]:
    """Parse a non-empty RFC 6901 pointer into reference tokens.

    The empty pointer (whole document) is rejected because a ledger event
    replaces one location inside a parent container.
    """
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError(f"I2_INVALID_JSON_POINTER: {pointer!r}")
    tokens: list[str] = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise ValueError(f"I2_INVALID_JSON_POINTER_ESCAPE: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_json_pointer(doc: Any, pointer: str) -> tuple[Any, str | int]:
    """Resolve a pointer to (parent_container, key_or_index) of an existing location.

    Array indices must be canonical ("0" or digits without a leading zero), so
    each existing location has exactly one pointer.
    """
    tokens = parse_json_pointer(pointer)
    cur = doc
    for i, tok in enumerate(tokens):
        is_last = i == len(tokens) - 1
        if isinstance(cur, list):
            if not _ARRAY_INDEX_RE.fullmatch(tok):
                raise ValueError(f"I2_INVALID_ARRAY_INDEX: {tok!r} in {pointer!r}")
            idx = int(tok)
            if idx >= len(cur):
                raise ValueError(f"I2_POINTER_TARGET_MISSING: {pointer!r}")
            if is_last:
                return cur, idx
            cur = cur[idx]
        elif isinstance(cur, dict):
            if tok not in cur:
                raise ValueError(f"I2_POINTER_TARGET_MISSING: {pointer!r}")
            if is_last:
                return cur, tok
            cur = cur[tok]
        else:
            raise ValueError(f"I2_POINTER_THROUGH_SCALAR: {pointer!r}")
    raise ValueError(f"I2_INVALID_JSON_POINTER: {pointer!r}")


@dataclass(frozen=True)
class ReversiblePatchEvent:
    """One invertible curation edit: replace the value at a pointer inside one study."""

    event_id: str
    study_id: str
    json_pointer: str
    old_value: Any
    new_value: Any
    rationale: str
    study_sha256_before: str
    study_sha256_after: str


def ledger_sha256(events: Sequence[ReversiblePatchEvent]) -> str:
    """Digest of the whole ledger, rationales and identifiers included.

    Replay binds the corpora to the edits. It does not bind an event's rationale
    or identifier, and it accepts an inserted edit-and-revert pair. Publishing
    this digest beside the two corpus digests pins those as well.
    """
    return sha256_canonical(
        [
            {
                "event_id": e.event_id,
                "study_id": e.study_id,
                "json_pointer": e.json_pointer,
                "old_value": e.old_value,
                "new_value": e.new_value,
                "rationale": e.rationale,
                "study_sha256_before": e.study_sha256_before,
                "study_sha256_after": e.study_sha256_after,
            }
            for e in events
        ]
    )


def _first_forbidden_unicode_path(node: Any, path: str = "") -> str | None:
    """JSON-pointer-like path of the first string or member name holding a forbidden code point."""
    if isinstance(node, str):
        return path or "/" if contains_forbidden_unicode(node) else None
    if isinstance(node, Mapping):
        for k in node:
            if isinstance(k, str) and contains_forbidden_unicode(k):
                return f"{path}/<member name>"
            found = _first_forbidden_unicode_path(node[k], f"{path}/{k}")
            if found is not None:
                return found
    elif isinstance(node, (list, tuple)):
        for i, item in enumerate(node):
            found = _first_forbidden_unicode_path(item, f"{path}/{i}")
            if found is not None:
                return found
    return None


def _study_positions(corpus: Mapping[str, Any]) -> dict[str, int]:
    studies = corpus.get("studies") if isinstance(corpus, Mapping) else None
    if not isinstance(studies, list):
        raise ValueError("I2_CORPUS_MISSING_STUDIES_ARRAY")
    pos: dict[str, int] = {}
    for i, st in enumerate(studies):
        sid = st.get("study_id") if isinstance(st, dict) else None
        if not isinstance(sid, str):
            raise ValueError(f"I2_STUDY_WITHOUT_ID: /studies/{i}")
        if sid in pos:
            raise ValueError(f"I2_DUPLICATE_STUDY_ID: {sid}")
        pos[sid] = i
    return pos


def _check_event_scope(ev: ReversiblePatchEvent, study_pos: int) -> None:
    """Bind the event's pointer to the study whose digests guard it."""
    tokens = parse_json_pointer(ev.json_pointer)
    if len(tokens) < 3 or tokens[0] != "studies" or tokens[1] != str(study_pos):
        raise ValueError(
            f"I2_POINTER_OUTSIDE_DECLARED_STUDY: {ev.event_id} declares {ev.study_id} (/studies/{study_pos}) "
            f"but points at {ev.json_pointer!r}"
        )
    if tokens[2:] == ["study_id"]:
        raise ValueError(f"I2_STUDY_ID_IMMUTABLE: {ev.event_id}")
    # An edit inside `outcomes` addresses one member of one outcome record (release 3.2):
    # a single event can no longer replace the outcomes array or a whole outcome record.
    if tokens[2] == "outcomes" and len(tokens) < 5:
        raise ValueError(f"I2_POINTER_NOT_AT_OUTCOME_FIELD: {ev.event_id} points at {ev.json_pointer!r}")


def verify_bijective_patch_replay(
    initial_corpus: dict[str, Any],
    settled_corpus: dict[str, Any],
    events: Sequence[ReversiblePatchEvent],
    *,
    check_step_digests: bool = True,
) -> dict[str, Any]:
    """Verify forward replay D_0 -> D_m and exact inverse replay D_m -> D_0 (I2).

    With `check_step_digests=False`, structural projection closure still verifies
    every pointer, old_value -> new_value transition, and exact equality of the
    replayed corpora against `settled_corpus` and `initial_corpus`; with
    `check_step_digests=True` (default), per-step study SHA-256 guards are
    checked as an independent cryptographic layer. In both modes the event
    identifier, study identifier, pointer and rationale must be non-empty
    strings free of forbidden Unicode, and an edit inside `outcomes` must address
    one member of one outcome record. Replay proves the path between the two
    corpora; it does not inspect what their strings say. The settled corpus is
    screened for forbidden code points where atoms are bound to it
    (`verify_atoms_bound_to_corpus`), so a raw corpus may hold such a code point
    and a recorded edit may remove it.
    Raises ValueError with an I2_* code on the first violation.
    """
    seen_ids: set[str] = set()
    for idx, ev in enumerate(events):
        # Ledger strings must be non-empty strings (release 3.2) and are screened like
        # every other structured string (release 3.1).
        for label, text in (
            ("event_id", ev.event_id),
            ("study_id", ev.study_id),
            ("json_pointer", ev.json_pointer),
            ("rationale", ev.rationale),
        ):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"I2_INVALID_LEDGER_STRING: event {idx} ({label}) must be a non-empty string")
            if contains_forbidden_unicode(text):
                raise ValueError(f"I2_FORBIDDEN_UNICODE_IN_LEDGER_STRING: {ev.event_id!r} ({label})")
        if ev.event_id in seen_ids:
            raise ValueError(f"I2_DUPLICATE_EVENT_ID: {ev.event_id}")
        seen_ids.add(ev.event_id)
        if _json_equal(ev.old_value, ev.new_value):
            raise ValueError(f"I2_NOOP_EVENT: {ev.event_id}")

    work = _json_clone(initial_corpus)
    pos = _study_positions(work)
    for ev in events:
        if ev.study_id not in pos:
            raise ValueError(f"I2_UNKNOWN_STUDY_IN_PATCH: {ev.event_id} -> {ev.study_id}")
        _check_event_scope(ev, pos[ev.study_id])
        st = work["studies"][pos[ev.study_id]]
        if check_step_digests and sha256_canonical(st) != ev.study_sha256_before:
            raise ValueError(f"I2_PRE_HASH_MISMATCH: {ev.event_id}")
        parent, key = resolve_json_pointer(work, ev.json_pointer)
        if not _json_equal(parent[key], ev.old_value):
            raise ValueError(f"I2_OLD_VALUE_MISMATCH: {ev.event_id}")
        parent[key] = _json_clone(ev.new_value)
        if check_step_digests and sha256_canonical(st) != ev.study_sha256_after:
            raise ValueError(f"I2_POST_HASH_MISMATCH: {ev.event_id}")

    if not _json_equal(work, settled_corpus):
        raise ValueError("I2_FORWARD_SETTLED_DIGEST_MISMATCH")
    expected_settled_sha = sha256_canonical(settled_corpus)

    rev_work = _json_clone(settled_corpus)
    rev_pos = _study_positions(rev_work)
    for ev in reversed(events):
        if ev.study_id not in rev_pos:
            raise ValueError(f"I2_UNKNOWN_STUDY_IN_PATCH: {ev.event_id} -> {ev.study_id}")
        _check_event_scope(ev, rev_pos[ev.study_id])
        st = rev_work["studies"][rev_pos[ev.study_id]]
        if check_step_digests and sha256_canonical(st) != ev.study_sha256_after:
            raise ValueError(f"I2_REVERSE_POST_HASH_MISMATCH: {ev.event_id}")
        parent, key = resolve_json_pointer(rev_work, ev.json_pointer)
        if not _json_equal(parent[key], ev.new_value):
            raise ValueError(f"I2_REVERSE_NEW_VALUE_MISMATCH: {ev.event_id}")
        parent[key] = _json_clone(ev.old_value)
        if check_step_digests and sha256_canonical(st) != ev.study_sha256_before:
            raise ValueError(f"I2_REVERSE_PRE_HASH_MISMATCH: {ev.event_id}")

    if not _json_equal(rev_work, initial_corpus):
        raise ValueError("I2_INVERSE_INITIAL_DIGEST_MISMATCH")
    expected_initial_sha = sha256_canonical(initial_corpus)

    return {
        "events_replayed": len(events),
        "distinct_patched_studies": len({e.study_id for e in events}),
        "initial_sha256": expected_initial_sha,
        "settled_sha256": expected_settled_sha,
        "ledger_sha256": ledger_sha256(events),
        "step_digests_checked": check_step_digests,
        "bijective_replay_verified": True,
    }


# ---------------------------------------------------------------------------
# Product context poset (C, <=_C) and transfer classification (Invariant I4)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ContextAxisPoset:
    """Finite partially ordered axis given by the down-set of each element."""

    name: str
    # element -> every element it dominates, itself included (reflexive-transitive closure)
    dominates: Mapping[str, frozenset[str]]

    def __post_init__(self) -> None:
        from types import MappingProxyType
        frozen = {k: frozenset(v) for k, v in self.dominates.items()}
        object.__setattr__(self, "dominates", MappingProxyType(frozen))

    def __deepcopy__(self, memo):
        return type(self)(self.name, self.dominates)

    def validate(self) -> None:
        """Check that `dominates` really is a partial order written as down-sets."""
        if not self.dominates:
            raise ValueError(f"I4_EMPTY_AXIS_DOMAIN ({self.name})")
        elems = set(self.dominates)
        for e, down in self.dominates.items():
            if e not in down:
                raise ValueError(f"I4_POSET_NOT_REFLEXIVE ({self.name}): {e!r}")
            undeclared = sorted(set(down) - elems)
            if undeclared:
                raise ValueError(f"I4_POSET_UNDECLARED_ELEMENT ({self.name}): {undeclared}")
        for e, down in self.dominates.items():
            for x in down:
                if x != e and e in self.dominates[x]:
                    raise ValueError(f"I4_POSET_NOT_ANTISYMMETRIC ({self.name}): {x!r} ~ {e!r}")
                if not set(self.dominates[x]) <= set(down):
                    raise ValueError(f"I4_POSET_NOT_TRANSITIVE ({self.name}): below {x!r} but not below {e!r}")

    def leq(self, lower: str, higher: str) -> bool:
        """True iff `lower` <=_k `higher`."""
        if lower not in self.dominates or higher not in self.dominates:
            raise ValueError(f"I4_UNKNOWN_AXIS_ELEMENT ({self.name}): {lower!r} or {higher!r}")
        return lower in self.dominates[higher]


@dataclass(frozen=True)
class ContextSignature:
    """Multi-axis experimental or clinical context c in C."""

    axes: Mapping[str, str]

    def __post_init__(self) -> None:
        from types import MappingProxyType
        object.__setattr__(self, "axes", MappingProxyType(dict(sorted(self.axes.items()))))

    def __deepcopy__(self, memo):
        # Validated axes consist solely of string keys and values.
        return type(self)(self.axes)

    def get(self, axis: str) -> str:
        return self.axes[axis]


TransferClass = Literal["DIRECT_MATCH", "BOUNDED_BRIDGE", "INADMISSIBLE_TRANSFER"]


@dataclass(frozen=True)
class ContextLatticeSpec:
    """Product partial order over named context axes, with optional bridge floors."""

    axis_posets: Mapping[str, ContextAxisPoset]
    bridge_floor: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from types import MappingProxyType
        object.__setattr__(self, "axis_posets", MappingProxyType(dict(self.axis_posets)))
        if isinstance(self.bridge_floor, Mapping):
            object.__setattr__(self, "bridge_floor", MappingProxyType(dict(self.bridge_floor)))

    def __deepcopy__(self, memo):
        return type(self)(self.axis_posets, self.bridge_floor)

    def validate(self) -> None:
        if not isinstance(self.bridge_floor, Mapping):
            raise ValueError("I4_INVALID_BRIDGE_FLOOR")
        if not isinstance(self.axis_posets, Mapping) or not self.axis_posets:
            raise ValueError("I4_LATTICE_REQUIRES_AT_LEAST_ONE_AXIS")
        for name, poset in self.axis_posets.items():
            if poset.name != name:
                raise ValueError(f"I4_AXIS_NAME_MISMATCH: {name!r} vs {poset.name!r}")
            poset.validate()
        for axis, floor in self.bridge_floor.items():
            if axis not in self.axis_posets:
                raise ValueError(f"I4_BRIDGE_FLOOR_ON_UNKNOWN_AXIS: {axis!r}")
            if floor not in self.axis_posets[axis].dominates:
                raise ValueError(f"I4_BRIDGE_FLOOR_UNKNOWN_ELEMENT ({axis}): {floor!r}")

    def check_signature(self, sig: ContextSignature) -> None:
        if not isinstance(sig, ContextSignature) or not isinstance(sig.axes, Mapping):
            raise ValueError(f"I4_CONTEXT_SIGNATURE_MALFORMED: {type(sig).__name__}")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in sig.axes.items()):
            raise ValueError("I4_CONTEXT_SIGNATURE_MALFORMED: axis names and values must be strings")
        if set(sig.axes) != set(self.axis_posets):
            raise ValueError("I4_CONTEXT_SIGNATURE_AXIS_MISMATCH")
        for axis, val in sig.axes.items():
            if val not in self.axis_posets[axis].dominates:
                raise ValueError(f"I4_UNKNOWN_AXIS_ELEMENT ({axis}): {val!r}")

    def has_common_upper_bound(self, axis: str, a: str, b: str) -> bool:
        poset = self.axis_posets[axis]
        return any(a in down and b in down for down in poset.dominates.values())

    def evaluate_transfer(
        self,
        source: ContextSignature,
        target: ContextSignature,
    ) -> tuple[TransferClass, tuple[str, ...]]:
        """Classify the transfer from a source context to a target context.

        U = {k : target_k is not <=_k source_k} is the unresolved axis set.
          DIRECT_MATCH           U is empty (target <=_C source).
          INADMISSIBLE_TRANSFER  some k in U has no common upper bound of
                                 (source_k, target_k), or has a bridge floor
                                 that source_k does not reach.
          BOUNDED_BRIDGE         U is non-empty and no axis in U is inadmissible.
        Floors and common-upper-bound tests apply to unresolved axes only: an
        axis on which the source already covers the target needs no bridge.
        """
        self.check_signature(source)
        self.check_signature(target)
        unresolved: list[str] = []
        inadmissible = False
        for ax_name, poset in sorted(self.axis_posets.items()):
            s_val = source.axes[ax_name]
            t_val = target.axes[ax_name]
            if poset.leq(t_val, s_val):
                continue
            unresolved.append(ax_name)
            if not self.has_common_upper_bound(ax_name, s_val, t_val):
                inadmissible = True
            if ax_name in self.bridge_floor and not poset.leq(self.bridge_floor[ax_name], s_val):
                inadmissible = True
        if not unresolved:
            return "DIRECT_MATCH", ()
        if inadmissible:
            return "INADMISSIBLE_TRANSFER", tuple(unresolved)
        return "BOUNDED_BRIDGE", tuple(unresolved)


# ---------------------------------------------------------------------------
# Quantity sum type, multi-arm contrasts and evidence atoms
# ---------------------------------------------------------------------------

QuantityKind = Literal[
    "point_level",
    "relative_change",
    "interval_bound",
    "censored_observation",
    "missing_numeric",
]

RelationOp = Literal["=", "≈", "<", "<=", ">", ">="]
ChangeDirection = Literal["increase", "decrease", "neutral"]


_DECIMAL_LITERAL_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")
_NEGATIVE_ZERO_RE = re.compile(r"-0(?:\.0+)?")
# Structured identifiers: ASCII letters, digits and the separators used by tuple, arm and DOI identifiers.
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9_.:/()'+-]+")


def _is_identifier(value: Any) -> bool:
    return isinstance(value, str) and bool(_IDENTIFIER_RE.fullmatch(value))
RELATION_OPS = ("=", "≈", "<", "<=", ">", ">=")
STATISTIC_KINDS = (
    "mean",
    "observed_range", "relative_proportion_change", "percent_inhibition",
    "median",
    "proportion",
    "rate",
    "rate_ratio",
    "hazard_ratio",
    "odds_ratio",
    "risk_ratio",
    "difference",
    "fold_change",
    "qualitative",
)
RATIO_STATISTIC_KINDS = ("rate_ratio", "hazard_ratio", "odds_ratio", "risk_ratio")
_PERCENT_UNIT_STRINGS = frozenset({"%", "percent", "per cent", "percentage", "pct"})
ATOM_POLARITIES = ("favorable", "unfavorable", "neutral_or_mixed", "unresolved")
CONTRAST_KINDS = ("single_arm", "pairwise", "multi_arm_joint")
EPISTEMIC_ROLES = ("SUPPORTS", "CONTRADICTS", "SCOPING_QUALIFICATION", "CANDIDATE_UPGRADE", "FALSIFIED_GRAVEYARD")


def _is_percent_unit(unit: str | None) -> bool:
    """True iff `unit` denotes a percentage unit (`%`, `percent`, `per cent`, `percentage`)."""
    if not isinstance(unit, str):
        return False
    u = unit.strip().lower()
    return u in _PERCENT_UNIT_STRINGS or canonical_unit(unit) == "%"


def _parse_decimal_strict(val: str) -> Decimal:
    """Plain ASCII decimal literal: optional minus, digits, optional fraction. No exponent, sign or padding."""
    if not isinstance(val, str) or not _DECIMAL_LITERAL_RE.fullmatch(val):
        raise ValueError(f"NON_NUMERIC_QUANTITY_LITERAL: {val!r}")
    if _NEGATIVE_ZERO_RE.fullmatch(val):
        # Zero has one spelling per precision: "-0" and "-0.0" would differ from "0" and "0.0" in every digest.
        raise ValueError(f"NEGATIVE_ZERO_QUANTITY_LITERAL: {val!r}")
    try:
        return Decimal(val)
    except InvalidOperation as exc:  # unreachable for a literal that matched
        raise ValueError(f"NON_NUMERIC_QUANTITY_LITERAL: {val!r}") from exc


@dataclass(frozen=True)
class QuantitySpec:
    """Typed quantity: the tag `kind` selects which fields are meaningful (disjoint union)."""

    kind: QuantityKind
    relation: RelationOp | None = None
    value: str | None = None
    lower: str | None = None
    upper: str | None = None
    unit: str | None = None
    unit_dimension: str | None = None
    change_direction: ChangeDirection | None = None
    missing_reason: str | None = None

    def validate(self) -> None:
        for fname in ("kind", "relation", "value", "lower", "upper", "unit", "unit_dimension", "change_direction", "missing_reason"):
            fval = getattr(self, fname)
            if fval is not None and not isinstance(fval, str):
                raise ValueError(f"MALFORMED_QUANTITY_FIELD ({fname}): expected a string or None, got {type(fval).__name__}")
        for fname in ("unit_dimension", "missing_reason"):
            ftext = getattr(self, fname) or ""
            if contains_forbidden_unicode(ftext) or contains_confusable_homoglyphs(ftext):
                raise ValueError(f"FORBIDDEN_OR_CONFUSABLE_CODE_POINT_IN_{fname.upper()}")
        if self.kind == "point_level":
            if (
                self.relation not in ("=", "≈")
                or self.value is None
                or not (self.unit and self.unit.strip())
                or not (self.unit_dimension and self.unit_dimension.strip())
            ):
                raise ValueError(f"INVALID_POINT_LEVEL_QUANTITY: {self}")
            if self.change_direction is not None:
                raise ValueError("POINT_LEVEL_CANNOT_CARRY_RELATIVE_CHANGE_DIRECTION")
            if any(x is not None for x in (self.lower, self.upper, self.missing_reason)):
                raise ValueError(f"POINT_LEVEL_FORBIDDEN_CROSS_VARIANT_FIELD: {self}")
            _parse_decimal_strict(self.value)
        elif self.kind == "relative_change":
            if self.relation not in RELATION_OPS or self.value is None or self.unit not in ("%", "fold", "ratio", "log2_fc"):
                raise ValueError(f"INVALID_RELATIVE_CHANGE_QUANTITY: {self}")
            if self.change_direction not in ("increase", "decrease", "neutral"):
                raise ValueError(f"RELATIVE_CHANGE_REQUIRES_EXPLICIT_SIGN: {self}")
            if any(x is not None for x in (self.lower, self.upper, self.missing_reason)):
                raise ValueError(f"RELATIVE_CHANGE_FORBIDDEN_CROSS_VARIANT_FIELD: {self}")
            if self.unit_dimension is not None and not self.unit_dimension.strip():
                raise ValueError(f"EMPTY_UNIT_DIMENSION: {self}")
            value = _parse_decimal_strict(self.value)
            # Percent change is a magnitude. Log2 fold change is signed, and
            # multiplicative factors are positive with no change at one.
            if self.unit == "%" and value < 0:
                raise ValueError(f"RELATIVE_CHANGE_MAGNITUDE_MUST_BE_NON_NEGATIVE: {self}")
            if self.unit in {"fold", "ratio"} and value <= 0:
                raise ValueError("INVALID_CHANGE_FACTOR")
            if not _change_direction_feasible(self, value):
                if self.unit == "ratio":
                    raise ValueError("RATIO_STATISTIC_DIRECTION_MISMATCH")
                raise ValueError("INCONSISTENT_RELATIVE_MAGNITUDE")
        elif self.kind == "interval_bound":
            if (
                self.lower is None
                or self.upper is None
                or not (self.unit and self.unit.strip())
                or not (self.unit_dimension and self.unit_dimension.strip())
            ):
                raise ValueError(f"INVALID_INTERVAL_QUANTITY: {self}")
            if any(x is not None for x in (self.relation, self.value, self.change_direction, self.missing_reason)):
                raise ValueError(f"INTERVAL_BOUND_FORBIDDEN_CROSS_VARIANT_FIELD: {self}")
            lo = _parse_decimal_strict(self.lower)
            hi = _parse_decimal_strict(self.upper)
            if lo > hi:
                raise ValueError(f"INVERTED_INTERVAL_BOUNDS: {self.lower} > {self.upper}")
        elif self.kind == "censored_observation":
            if self.relation not in (">", ">=", "<", "<=") or self.value is None or not (self.unit and self.unit.strip()):
                raise ValueError(f"INVALID_CENSORED_QUANTITY: {self}")
            if any(x is not None for x in (self.lower, self.upper, self.change_direction, self.missing_reason)):
                raise ValueError(f"CENSORED_FORBIDDEN_CROSS_VARIANT_FIELD: {self}")
            if self.unit_dimension is not None and not self.unit_dimension.strip():
                raise ValueError(f"EMPTY_UNIT_DIMENSION: {self}")
            _parse_decimal_strict(self.value)
        elif self.kind == "missing_numeric":
            if any(
                x is not None
                for x in (
                    self.relation,
                    self.value,
                    self.lower,
                    self.upper,
                    self.unit,
                    self.unit_dimension,
                    self.change_direction,
                )
            ):
                raise ValueError(f"MISSING_NUMERIC_MUST_NOT_CARRY_VALUE: {self}")
            if not (self.missing_reason and self.missing_reason.strip()):
                raise ValueError("MISSING_NUMERIC_REQUIRES_REASON")
        else:
            raise ValueError(f"UNKNOWN_QUANTITY_KIND: {self.kind!r}")
        _validate_unit_dimension(self.unit, self.unit_dimension)


@dataclass(frozen=True)
class MultiArmContrast:
    """Arm-role binding that must account for every arm the source comparison names."""

    focal_arms: tuple[str, ...]
    comparator_arms: tuple[str, ...]
    contrast_kind: Literal["single_arm", "pairwise", "multi_arm_joint"]

    def validate(self, study_variable_ids: set[str], raw_mentioned_arms: Sequence[str]) -> None:
        for label, arms in (("focal_arms", self.focal_arms), ("comparator_arms", self.comparator_arms)):
            if not isinstance(arms, (tuple, list)) or any(not _is_identifier(a) for a in arms):
                raise ValueError(f"MALFORMED_CONTRAST_ARMS ({label}): expected a sequence of identifiers")
        all_bound = list(self.focal_arms) + list(self.comparator_arms)
        if not self.focal_arms:
            raise ValueError("CONTRAST_REQUIRES_AT_LEAST_ONE_FOCAL_ARM")
        if set(self.focal_arms) & set(self.comparator_arms):
            raise ValueError("FOCAL_AND_COMPARATOR_ARMS_OVERLAP")
        if len(set(all_bound)) != len(all_bound):
            raise ValueError("DUPLICATE_ARM_IN_CONTRAST")
        for v in all_bound:
            if v not in study_variable_ids:
                raise ValueError(f"UNKNOWN_STUDY_ARM_VARIABLE: {v}")
        if self.contrast_kind not in CONTRAST_KINDS:
            raise ValueError(f"UNKNOWN_CONTRAST_KIND: {self.contrast_kind!r}")
        if self.contrast_kind == "single_arm" and (self.comparator_arms or len(self.focal_arms) != 1):
            raise ValueError("SINGLE_ARM_CONTRAST_REQUIRES_EXACTLY_ONE_FOCAL_ARM_AND_NO_COMPARATOR")
        if self.contrast_kind == "pairwise" and (len(self.focal_arms) != 1 or len(self.comparator_arms) != 1):
            raise ValueError("PAIRWISE_CONTRAST_REQUIRES_EXACTLY_ONE_FOCAL_AND_ONE_COMPARATOR")
        if self.contrast_kind == "multi_arm_joint" and len(all_bound) < 3:
            raise ValueError("MULTI_ARM_JOINT_CONTRAST_REQUIRES_AT_LEAST_THREE_ARMS")
        missing_arms = [a for a in raw_mentioned_arms if a not in set(all_bound)]
        if missing_arms:
            raise ValueError(f"MULTI_ARM_TRUNCATION_DETECTED: dropped arms {missing_arms}")


@dataclass(frozen=True)
class ProvenancePin:
    """Source location and primary-verification metadata for an extracted outcome."""

    document_id: str
    section_pointer: str
    verbatim_quote: str
    requires_figure_digitization: bool
    primary_pdf_verified: bool


def split_outcome_tuple(outcome_tuple: str) -> tuple[str, str]:
    """Split `<study_or_doc_id>:<outcome_id>` via colon-safe `rsplit(':', 1)`.

    Preserves colon-bearing document identifiers such as `PMID:24836310:O1` or
    `DOI:10.1056/NEJMoa1402582:O1` rather than truncating at the first colon.
    """
    if not isinstance(outcome_tuple, str) or ":" not in outcome_tuple:
        raise ValueError(f"INVALID_OUTCOME_TUPLE: {outcome_tuple!r}")
    study_part, outcome_part = outcome_tuple.rsplit(":", 1)
    if not study_part or not outcome_part:
        raise ValueError(f"INVALID_OUTCOME_TUPLE: {outcome_tuple!r}")
    return study_part, outcome_part


@dataclass(frozen=True)
class EvidenceAtom:
    """Typed empirical record bound to a single outcome."""

    atom_id: str
    outcome_tuple: str
    study_id: str
    endpoint: str
    context: ContextSignature
    contrast: MultiArmContrast
    focal_quantity: QuantitySpec
    comparator_quantity: QuantitySpec | None
    statistic_kind: Literal[
        "mean",
        "observed_range", "relative_proportion_change", "percent_inhibition",
        "median",
        "proportion",
        "rate",
        "rate_ratio",
        "hazard_ratio",
        "odds_ratio",
        "risk_ratio",
        "difference",
        "fold_change",
        "qualitative",
    ]
    sample_size: int | None
    p_value_or_interval: str | None
    polarity: Literal["favorable", "unfavorable", "neutral_or_mixed", "unresolved"]
    provenance: ProvenancePin

    def _check_comparator_slot(self) -> None:
        if self.contrast.contrast_kind == "single_arm" and self.comparator_quantity is not None:
            raise ValueError(f"SINGLE_ARM_WITH_COMPARATOR_QUANTITY: {self.atom_id}")
        if self.comparator_quantity is not None and not self.contrast.comparator_arms:
            raise ValueError(f"COMPARATOR_QUANTITY_WITHOUT_ARM: {self.atom_id}")

    def validate(self, study_variable_ids: set[str], raw_mentioned_arms: Sequence[str]) -> None:
        # Field types first (release 3.2): a malformed atom is reported, never raised as a TypeError.
        for fname in ("atom_id", "outcome_tuple", "study_id"):
            if not _is_identifier(getattr(self, fname)):
                raise ValueError(f"INVALID_IDENTIFIER_SYNTAX ({fname}): {getattr(self, fname)!r}")
        for fname, ftype in (
            ("endpoint", str),
            ("context", ContextSignature),
            ("contrast", MultiArmContrast),
            ("focal_quantity", QuantitySpec),
            ("provenance", ProvenancePin),
        ):
            if not isinstance(getattr(self, fname), ftype):
                raise ValueError(f"MALFORMED_ATOM_FIELD ({fname}): expected {ftype.__name__}")
        if self.comparator_quantity is not None and not isinstance(self.comparator_quantity, QuantitySpec):
            raise ValueError("MALFORMED_ATOM_FIELD (comparator_quantity): expected QuantitySpec or None")
        if self.p_value_or_interval is not None and (
            not isinstance(self.p_value_or_interval, str) or not self.p_value_or_interval.strip()
        ):
            raise ValueError("P_VALUE_OR_INTERVAL_MUST_BE_A_NON_EMPTY_STRING_OR_NONE")
        for fname in ("document_id", "section_pointer", "verbatim_quote"):
            ftext = getattr(self.provenance, fname)
            if not isinstance(ftext, str) or not ftext.strip():
                raise ValueError(f"PROVENANCE_STRING_MUST_BE_NON_EMPTY ({fname})")
        if self.atom_id != f"ATOM:{self.outcome_tuple}":
            raise ValueError(f"ATOM_ID_MISMATCH: {self.atom_id} vs {self.outcome_tuple}")
        if not TUPLE_RE.fullmatch(self.outcome_tuple):
            raise ValueError(f"UNSUPPORTED_OUTCOME_TUPLE_SYNTAX: {self.outcome_tuple!r}")
        tuple_study_id, _ = split_outcome_tuple(self.outcome_tuple)
        if tuple_study_id != self.study_id:
            raise ValueError(f"CROSS_STUDY_ATOM_MISBINDING: {self.atom_id}")
        if self.statistic_kind not in STATISTIC_KINDS:
            raise ValueError(f"UNKNOWN_STATISTIC_KIND: {self.statistic_kind!r}")
        if self.polarity not in ATOM_POLARITIES:
            raise ValueError(f"UNKNOWN_ATOM_POLARITY: {self.polarity!r}")
        if self.sample_size is not None and (type(self.sample_size) is not int or self.sample_size < 1):
            raise ValueError(f"SAMPLE_SIZE_MUST_BE_A_POSITIVE_INTEGER: {self.sample_size!r}")
        if type(self.provenance.requires_figure_digitization) is not bool:
            raise ValueError(
                f"PROVENANCE_BOOLEAN_MUST_BE_BOOL (requires_figure_digitization): {self.provenance.requires_figure_digitization!r}"
            )
        if type(self.provenance.primary_pdf_verified) is not bool:
            raise ValueError(
                f"PROVENANCE_BOOLEAN_MUST_BE_BOOL (primary_pdf_verified): {self.provenance.primary_pdf_verified!r}"
            )
        if not self.endpoint.strip():
            raise ValueError(f"EMPTY_ENDPOINT_NAME: {self.atom_id}")
        self.contrast.validate(study_variable_ids, raw_mentioned_arms)
        self._check_comparator_slot()
        self.focal_quantity.validate()
        if self.comparator_quantity is not None:
            self.comparator_quantity.validate()
        checked_texts = (
            ("atom_id", self.atom_id),
            ("outcome_tuple", self.outcome_tuple),
            ("study_id", self.study_id),
            ("endpoint", self.endpoint),
            ("unit", self.focal_quantity.unit or ""),
            ("comparator_unit", self.comparator_quantity.unit if self.comparator_quantity and self.comparator_quantity.unit else ""),
            ("p_value_or_interval", self.p_value_or_interval or ""),
            ("document_id", self.provenance.document_id),
            ("section_pointer", self.provenance.section_pointer),
            ("verbatim_quote", self.provenance.verbatim_quote),
        )
        for label, text in checked_texts:
            if contains_forbidden_unicode(text):
                raise ValueError(f"FORBIDDEN_CODE_POINT_IN_{label.upper()}: {self.atom_id}")
        # The endpoint name is screened unmasked (release 3.1). Release 3.0 passed the
        # endpoint as its own masking lexicon, which blanked the whole name before the
        # script scan, so Cyrillic, Greek-confusable and mixed-script endpoint names
        # were never reported.
        for label, text, lex in (
            ("endpoint", self.endpoint, frozenset()),
            ("unit", self.focal_quantity.unit or "", frozenset()),
            (
                "comparator_unit",
                self.comparator_quantity.unit if self.comparator_quantity and self.comparator_quantity.unit else "",
                frozenset(),
            ),
        ):
            if _depth_profile(text) is None:
                raise ValueError(f"UNBALANCED_BRACKETS_IN_{label.upper()}: {self.atom_id}")
            if contains_confusable_homoglyphs(text, lex):
                raise ValueError(f"CONFUSABLE_HOMOGLYPH_IN_{label.upper()}: {self.atom_id}")
        # Arm identifiers are screened as well (release 3.1); release 3.0 did not inspect them.
        for arm in list(self.contrast.focal_arms) + list(self.contrast.comparator_arms):
            if contains_forbidden_unicode(arm):
                raise ValueError(f"FORBIDDEN_CODE_POINT_IN_ARM_IDENTIFIER: {self.atom_id}")
            if contains_confusable_homoglyphs(arm):
                raise ValueError(f"CONFUSABLE_HOMOGLYPH_IN_ARM_IDENTIFIER: {self.atom_id}")
        if contains_confusable_homoglyphs(self.p_value_or_interval or "", frozenset()):
            raise ValueError("CONFUSABLE_STATISTIC")
        q = self.focal_quantity
        if self.statistic_kind == "observed_range" and any(
            value is not None and value.kind != "interval_bound"
            for value in (q, self.comparator_quantity)
        ):
            raise ValueError("OBSERVED_RANGE_REQUIRES_LIMITS")
        if self.statistic_kind == "relative_proportion_change":
            if (q.kind != "relative_change" or q.unit != "%" or self.comparator_quantity is not None
                    or not self.contrast.comparator_arms):
                raise ValueError("EXPECTED_RELATIVE_PROPORTION_CHANGE")
            if q.change_direction == "decrease" and (
                Decimal(q.value) > 100 or q.relation == ">" and Decimal(q.value) == 100
            ):
                raise ValueError("RELATIVE_PROPORTION_DECREASE_OUT_OF_RANGE")
        for quantity in (q, self.comparator_quantity):
            if quantity is None:
                continue
            if self.statistic_kind == "percent_inhibition" and quantity.kind != "missing_numeric":
                if quantity.kind == "relative_change" or not _is_percent_unit(quantity.unit):
                    raise ValueError("INHIBITION_REQUIRES_PERCENT")
                if any(not 0 <= Decimal(v) <= 100 for v in
                       (quantity.value, quantity.lower, quantity.upper) if v is not None):
                    raise ValueError("INHIBITION_OUT_OF_SCOPE")
                if (quantity.relation == ">" and Decimal(quantity.value) >= 100
                        or quantity.relation == "<" and Decimal(quantity.value) <= 0):
                    raise ValueError("EMPTY_INHIBITION_INTERVAL")
            if self.statistic_kind == "proportion":
                error = _proportion_unit_error(quantity)
                if error:
                    raise ValueError(error)
        if self.statistic_kind == "qualitative" and (
            self.focal_quantity.kind != "missing_numeric"
            or (self.comparator_quantity is not None and self.comparator_quantity.kind != "missing_numeric")
        ):
            raise ValueError(f"QUALITATIVE_OUTCOME_CANNOT_EMIT_NUMERIC_ATOM: {self.atom_id}")
        if self.statistic_kind in RATIO_STATISTIC_KINDS:
            for q in (self.focal_quantity, self.comparator_quantity):
                if q is not None and _is_percent_unit(q.unit):
                    raise ValueError(
                        f"RATIO_STATISTIC_PERCENT_UNIT_MISMATCH: {self.atom_id} "
                        f"({self.statistic_kind} cannot carry percentage unit {q.unit!r})"
                    )
                if q is not None:
                    unit_error = _ratio_unit_error(q)
                    if unit_error:
                        raise ValueError(f"{unit_error}: {self.atom_id}")
        if self.p_value_or_interval and _PVAL_MARKER_RE.search(self.p_value_or_interval):
            if not _valid_probability_metadata(self.p_value_or_interval):
                raise ValueError("UNRESOLVED_PROBABILITY_STATISTIC")
        if self.provenance.requires_figure_digitization and (
            self.focal_quantity.kind == "point_level"
            or (self.comparator_quantity is not None and self.comparator_quantity.kind == "point_level")
        ):
            raise ValueError(f"UNDIGITIZED_FIGURE_CANNOT_EMIT_EXACT_POINT_ATOM: {self.atom_id}")
        if self.provenance.requires_figure_digitization:
            # The same exact point written another way (release 3.2): a zero-width interval or an exact relative change.
            for q in (self.focal_quantity, self.comparator_quantity):
                if q is None:
                    continue
                if q.kind == "interval_bound" and _parse_decimal_strict(q.lower or "") == _parse_decimal_strict(q.upper or ""):
                    raise ValueError(f"UNDIGITIZED_FIGURE_CANNOT_EMIT_EXACT_POINT_ATOM: {self.atom_id} (zero-width interval)")
                if q.kind == "relative_change" and q.relation == "=":
                    raise ValueError(f"UNDIGITIZED_FIGURE_CANNOT_EMIT_EXACT_POINT_ATOM: {self.atom_id} (exact relative change)")
        fq_, cq_ = self.focal_quantity, self.comparator_quantity
        if cq_ is not None and fq_.kind != "missing_numeric" and cq_.kind != "missing_numeric":
            if fq_.unit_dimension != cq_.unit_dimension or canonical_unit(fq_.unit) != canonical_unit(cq_.unit):
                raise ValueError(f"COMPARATOR_UNIT_OR_DIMENSION_DIFFERS_FROM_FOCAL: {self.atom_id}")


# ---------------------------------------------------------------------------
# Numeral, unit and number-word tokenization (I3_tok)
# ---------------------------------------------------------------------------

def _build_unit_table() -> dict[str, str]:
    """Surface spelling -> canonical unit. Matching is case-sensitive (mM is not mm, uM is not um)."""
    t: dict[str, str] = {"%": "%", "percent": "%", "per cent": "%", "percentage": "%", "pct": "%", "fold": "fold", "×": "fold", "log2_fc": "log2_fc"}
    micro = ("u", "µ", "μ", "mc")
    mass = [("pg", "pg"), ("ng", "ng"), ("mg", "mg"), ("g", "g")] + [(m + "g", "ug") for m in micro]
    for surface, canon in mass:
        for d_surface, d_canon in (("mL", "mL"), ("ml", "mL"), ("dL", "dL"), ("dl", "dL"), ("L", "L"), ("l", "L")):
            t[f"{surface}/{d_surface}"] = f"{canon}/{d_canon}"
        t[f"{surface}/kg"] = f"{canon}/kg"
        t[f"{surface}/lung"] = f"{canon}/lung"
        t[surface] = canon
    t["kg"] = "kg"
    t["kg/lung"] = "kg/lung"
    for m in micro:
        t[m + "L"] = "uL"
        t[m + "M"] = "uM"
        t[m + "m"] = "um"
    for surface, canon in (("mL", "mL"), ("ml", "mL"), ("dL", "dL"), ("dl", "dL"), ("L", "L"), ("l", "L")):
        t[surface] = canon
    for d_surface in ("mL", "ml"):
        for t_surface in ("year", "yr"):
            t[f"{d_surface}/{t_surface}"] = "mL/year"
    for s in ("liter", "liters", "litre", "litres"):
        t[s] = "L"
    # Molarity (uppercase M) vs SI length (lowercase m) kept strictly distinct.
    for s in ("fM", "pM", "nM", "mM", "M"):
        t[s] = s
    for s in ("fm", "pm", "nm", "mm", "cm", "m", "km"):
        t[s] = s
    for s in ("mmHg", "kPa", "W", "kW"):
        t[s] = s
    for s in ("mAh/g", "Wh/kg", "kg/ha", "t/ha", "req/s", "ms", "s"):
        t[s] = s
    for s in ("sec", "secs", "second", "seconds"):
        t[s] = "s"
    for s in ("point", "points"):
        t[s] = "points"
    for s in ("min", "mins", "minute", "minutes"):
        t[s] = "min"
    for s in ("h", "hr", "hrs", "hour", "hours"):
        t[s] = "h"
    for s in ("d", "day", "days"):
        t[s] = "days"
    for s in ("wk", "wks", "week", "weeks"):
        t[s] = "weeks"
    for s in ("mo", "mos", "month", "months"):
        t[s] = "months"
    for s in ("yr", "yrs", "year", "years"):
        t[s] = "years"
    return t


UNIT_TABLE: dict[str, str] = _build_unit_table()
_UNIT_CASEFOLD: dict[str, set[str]] = {}
for _surface, _canon in UNIT_TABLE.items():
    if _surface in {
        "fold", "percent", "per cent", "pct", "percentage", "liter", "liters", "litre", "litres", "point", "points",
        "second", "seconds", "minute", "minutes", "hour", "hours", "day", "days", "week",
        "weeks", "month", "months", "year", "years",
    }:
        _UNIT_CASEFOLD.setdefault(_surface, set()).add(_canon)


def canonical_unit(unit: str | None) -> str | None:
    """Canonical unit string, or the stripped input if the unit is not tabulated.

    Case-insensitive fallback applies only to multi-letter word units whose
    lowercase folding maps to a single unambiguous canonical unit (e.g. 'Months'
    -> 'months', never conflating 'mm' with 'mM' or 'um' with 'uM').
    """
    if unit is None:
        return None
    u = unit.strip()
    if u in UNIT_TABLE:
        return UNIT_TABLE[u]
    folded = _UNIT_CASEFOLD.get(u.lower(), set())
    if len(u) >= 3 and len(folded) == 1:
        return next(iter(folded))
    return u


# The dictionary covers the declared vocabulary, not arbitrary derived units.
# Keep domain-specific labels outside this table opaque. Never infer a scaling.
_DIMENSION_UNITS = {
    "mass_concentration": {u for u in UNIT_TABLE.values() if u.endswith(("/mL", "/dL", "/L"))},
    "mass_per_organ": {u for u in UNIT_TABLE.values() if u.endswith("/lung")},
    "mass": {"pg", "ng", "ug", "mg", "g", "kg"},
    "length": {"fm", "pm", "nm", "um", "mm", "cm", "m", "km"},
    "volume": {"uL", "mL", "dL", "L"},
    "molarity": {"fM", "pM", "nM", "uM", "mM", "M"},
    "time": {"ms", "s", "min", "h", "days", "weeks", "months", "years"},
    "flow_rate": {"mL/year"},
    "pressure": {"mmHg", "kPa"},
    "power": {"W", "kW"},
    "percent": {"%"},
    "ratio": {"ratio", "fold"},
}
_DIMENSION_ALIASES = {
    "mass_conc": "mass_concentration", "mass_organ": "mass_per_organ",
    "time_duration": "time", "duration": "time", "flow_decline": "flow_rate",
    "percentage": "percent", "dimensionless_percentage": "percent", "proportion": "percent",
}
_UNIT_SPELLINGS = frozenset(s.lower() for s in UNIT_TABLE)


def _validate_unit_dimension(unit: str | None, dimension: str | None) -> None:
    if not unit:
        return
    canonical = canonical_unit(unit)
    if canonical not in UNIT_TABLE.values() and unit.strip().lower() in _UNIT_SPELLINGS:
        raise ValueError(f"UNSUPPORTED_UNIT_CASE: {unit!r}")
    if dimension:
        dim = _DIMENSION_ALIASES.get(dimension, dimension)
        if dim in _DIMENSION_UNITS and canonical not in _DIMENSION_UNITS[dim]:
            raise ValueError(f"UNIT_DIMENSION_MISMATCH: {unit!r} vs {dimension!r}")


def _change_direction_feasible(q: QuantitySpec, value: Decimal) -> bool:
    """Is any value allowed by this relation on the stated side of the null?"""
    null = 1 if q.unit in {"fold", "ratio"} else 0
    direction = q.change_direction
    if direction == "neutral":
        return {"=": value == null, "≈": value == null,
                "<": null < value, "<=": null <= value,
                ">": null > value, ">=": null >= value}.get(q.relation, False)
    if q.unit == "%":
        # Either non-neutral sign needs a strictly positive magnitude.
        return value > 0 or q.relation in {">", ">="}
    if q.relation in {"<", "<="}:
        return direction == "decrease" or value > null
    if q.relation in {">", ">="}:
        return direction == "increase" or value < null
    return value > null if direction == "increase" else value < null


def _proportion_unit_error(q: QuantitySpec) -> str | None:
    """Guard both slots on explicitly recognized proportion scales."""
    if q.kind == "missing_numeric":
        return None
    if _is_percent_unit(q.unit):
        limit = 100
    elif (q.unit or "").strip().lower() in {"fraction", "proportion", "ratio"}:
        limit = 1
    else:
        # Do not infer a scale for opaque domain-specific units.
        return None
    if q.kind == "relative_change":
        return "DISTINGUISH_RELATIVE_CHANGE_FROM_PROPORTION"
    if any(not 0 <= Decimal(v) <= limit for v in (q.value, q.lower, q.upper) if v is not None):
        return "PROPORTION_OUT_OF_RANGE"
    if (q.relation == ">" and Decimal(q.value) == limit
            or q.relation == "<" and Decimal(q.value) == 0):
        return "EMPTY_PROPORTION_INTERVAL"
    return None


def _ratio_unit_error(q: QuantitySpec) -> str | None:
    if q.kind == "missing_numeric":
        return None
    if q.unit != "ratio":
        return "RATIO_STATISTIC_UNIT_MISMATCH"
    if q.unit_dimension not in (None, "ratio", "dimensionless", "unspecified"):
        return "RATIO_STATISTIC_DIMENSION_MISMATCH"
    if any(Decimal(v) < 0 for v in (q.value, q.lower, q.upper) if v is not None):
        return "NEGATIVE_RATIO_STATISTIC"
    if q.kind == "interval_bound" and q.upper is not None and Decimal(q.upper) == 0:
        return "IMPOSSIBLE_RATIO_BOUND"
    if q.value is None:
        return None
    value = Decimal(q.value)
    if q.relation in {"<", "<=", "=", "≈"} and value == 0:
        return "IMPOSSIBLE_RATIO_BOUND"
    if q.kind == "point_level":
        return "RATIO_STATISTIC_NOT_AN_ARM_LEVEL"
    if q.change_direction is not None and not _change_direction_feasible(q, value):
        return "RATIO_STATISTIC_DIRECTION_MISMATCH"
    return None


# Horizontal spaces of any width, so a thin or no-break space cannot detach a unit.
_SPACE_CLASS = "[ \\t\\u00a0\\u1680\\u2000-\\u200a\\u202f\\u205f\\u3000]"
_MINUS_SIGNS = "-‐‑‒–—―−"
_SIGN_CLASS = "[" + re.escape(_MINUS_SIGNS + "+") + "]"
_DETACHED_MINUS_RE = re.compile(
    r"(?:\b(?:minus|negative)\s+|(?<!\w)[" + re.escape(_MINUS_SIGNS) + r"]\s+)$", re.I
)
_SIGN_RE = re.compile(_SIGN_CLASS)
# Single-letter ambiguous units ('d', 'h', 'l', 'm', 'g') require an explicit space or hyphen
# after the numeral so panel/list labels ('4d' in 'Fig. 4d', '7h' in 'Fig. 7h', '2d' in 'Table 2d')
# do not parse as '4 days' or '7 h'.
_SPACED_ONLY_UNITS = frozenset({"d", "h", "l", "m", "g", "s"})
_DESIGNATOR_PREFIX_RE = re.compile(
    r"\b(?:fig(?:ure)?s?\.?|tab(?:le)?s?\.?|panels?|supp(?:lementary)?\.?)\s*$",
    re.IGNORECASE,
)
_DIRECT_UNITS = [s for s in UNIT_TABLE if s not in _SPACED_ONLY_UNITS]
_UNIT_DIRECT_ALT = "|".join(re.escape(s) for s in sorted(_DIRECT_UNITS, key=lambda s: (-len(s), s)))
_UNIT_SPACED_ALT = "|".join(re.escape(s) for s in sorted(_SPACED_ONLY_UNITS, key=lambda s: (-len(s), s)))
_UNIT_AFTER = (
    r"(?:(?:(?:" + _SPACE_CLASS + r"*|-)(?P<unit_direct>" + _UNIT_DIRECT_ALT + r")"
    r"|(?:" + _SPACE_CLASS + r"+|-)(?P<unit_spaced>" + _UNIT_SPACED_ALT + r"))(?![A-Za-z0-9/]))"
)
NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9._])"
    r"(?P<sign>" + _SIGN_CLASS + r"(?=[0-9.]))?"
    r"(?P<num>[1-9][0-9]{0,2}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:[.,][0-9]+)?|\.[0-9]+)"
    + _UNIT_AFTER + r"?"
)
_UNIT_AFTER_RE = re.compile(_UNIT_AFTER)
_MULTIPLIER_RE = re.compile(r"(?<![A-Za-z0-9])[x×]([0-9]+(?:\.[0-9]+)?)(?![A-Za-z0-9.])")
_GLUED_PREFIX_RE = re.compile(r"(?:[^\W\d_]|_)[0-9]+(?:[.,][0-9]+)?")

_ONES = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
WORD_NUMBERS: dict[str, str] = {
    "zero": "0", **{w: str(v) for w, v in _ONES.items()},
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
    "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19",
    **{w: str(v) for w, v in _TENS.items()},
    "hundred": "100", "thousand": "1000", "million": "1000000", "dozen": "12",
    "single": "1", "double": "2", "doubled": "2", "doubles": "2", "doubling": "2", "twice": "2",
    "triple": "3", "tripled": "3", "tripling": "3", "treble": "3", "trebled": "3", "trebling": "3", "thrice": "3",
    "quadruple": "4", "quadrupled": "4", "quadrupling": "4", "quintupled": "5",
    "halve": "0.5", "halved": "0.5", "halving": "0.5", "half": "0.5", "quarter": "0.25",
    "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5",
    "sixth": "6", "seventh": "7", "eighth": "8", "ninth": "9", "tenth": "10",
}
VULGAR_FRACTIONS: dict[str, str] = {
    "½": "0.5", "⅓": "0.333", "⅔": "0.667", "¼": "0.25", "¾": "0.75", "⅕": "0.2",
}

_WORD_ALT = "|".join(sorted(WORD_NUMBERS, key=lambda w: (-len(w), w)))
WORD_FOLD_RE = re.compile(r"(?<![A-Za-z])(" + _WORD_ALT + r")fold(?![A-Za-z])", re.IGNORECASE)
WORD_COMPOUND_RE = re.compile(
    r"(?<![A-Za-z])(" + "|".join(_TENS) + r")[- ](" + "|".join(_ONES) + r")(?![A-Za-z])", re.IGNORECASE
)
WORD_SINGLE_RE = re.compile(r"(?<![A-Za-z])(" + _WORD_ALT + r")(?![A-Za-z])", re.IGNORECASE)

# Fixed trial-design and statistics idioms whose number words do not denote a quantity.
IDIOM_RE = re.compile(
    r"(?<![A-Za-z])(?:"
    r"(?:single|double|triple)[- ]blind(?:ed)?|double[- ]dummy|"
    r"(?:first|second|third)[- ]line|first[- ]in[- ]human|"
    r"half[- ](?:life|lives|maximal)|"
    r"(?:one|two)[- ](?:way|sided|tailed)|"
    r"(?:zero|first|second)[- ]order|"
    r"single[- ](?:dose|cent(?:er|re)|arm|agent)|"
    r"(?:first|second|third)[- ]generation"
    r")(?![A-Za-z])",
    re.IGNORECASE,
)

# Bounded grammar for the paper and graph exports. Legacy M-prefixed
# observations and molecular records are explicit identifiers, never rewritten.
_DOC_ID_PAT = r"(?:DOI:10\.[0-9]{4,9}/[A-Za-z0-9_./()+-]+|[A-Z][A-Za-z0-9_.-]*(?::(?!O[0-9]+(?![A-Za-z0-9]))[A-Za-z0-9_.-]+)*)"
_TUPLE_PAT = _DOC_ID_PAT + r":(?:M[0-9]+_O|M|O)[0-9]+[A-Za-z0-9_-]*"
TUPLE_RE = re.compile(r"(?<![A-Za-z0-9_/])(" + _TUPLE_PAT + r")(?![A-Za-z0-9_/])")
# Only outcome-tuple identifiers are masked by pattern, and an unknown tuple is
# rejected outright. Every other name that embeds digits must be registered in
# the graph (entity lexicon) to be masked: a mask that swallows arbitrary
# upper-case tokens or identifier-shaped strings also swallows numerals glued to them.
IDENTIFIER_MASK_RE = TUPLE_RE
_ENTITY_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*")

# Unicode Default_Ignorable_Code_Point ranges: characters a renderer may draw with no width.
_DEFAULT_IGNORABLE_RANGES = (
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160), (0x17B4, 0x17B5),
    (0x180B, 0x180F), (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F), (0x3164, 0x3164),
    (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF), (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8),
    (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF),
)


_GREEK_CONFUSABLE_CODEPOINTS = frozenset({
    0x0391, 0x0392, 0x0395, 0x0396, 0x0397, 0x0399, 0x039A, 0x039C,
    0x039D, 0x039F, 0x03A1, 0x03A4, 0x03A5, 0x03A7, 0x03BD, 0x03BF,
})
_ALPHA_WORD_RE = re.compile(r"[^\W\d_]+")


def _is_alnum_or_identifier_separator(ch: str) -> bool:
    return bool(ch) and (
        ch.isalnum()
        or ch in "_.,+" or ch in _MINUS_SIGNS
    )


# This is a character repertoire. Passing it does not certify the meaning
# of an expression or support arbitrary operations involving these symbols.
_ALLOWED_MATH_SYMBOLS = frozenset("+=<>~≤≥≈×±−÷|")


def contains_forbidden_unicode(text: str) -> list[str]:
    """Code points that can hide, split or reorder what a reader sees (UTS #39).

    Format, control, surrogate, private-use and unassigned code points; non-ASCII
    spaces (`Zs`), line and paragraph separators (`Zl`/`Zp`); every default-ignorable
    code point (including variation selectors and tags); every enclosing mark (`Me`);
    and any combining mark (`Mn`/`Mc`/`Me`) splitting or adjoining an ASCII digit,
    identifier letter, decimal separator, math operator, sign, whitespace, or boundary.
    Mathematical symbols and dash punctuation outside the supported sets are refused.
    """
    bad: list[str] = []
    base = ""
    n = len(text)
    for idx, ch in enumerate(text):
        if ch in ("\n", "\t", "\r", " "):
            base = ch
            continue
        cat = unicodedata.category(ch)
        cp = ord(ch)
        ignorable = any(lo <= cp <= hi for lo, hi in _DEFAULT_IGNORABLE_RANGES)
        next_ch = text[idx + 1] if idx + 1 < n else ""
        mark_hazard = (
            cat == "Me"
            or (
                cat.startswith("M")
                and (
                    not base or not next_ch
                    or base.isspace() or next_ch.isspace() or base in "%‰µ°)]}"
                    or unicodedata.category(base) == "Sm" or unicodedata.category(next_ch) == "Sm"
                    or _is_alnum_or_identifier_separator(base)
                    or _is_alnum_or_identifier_separator(next_ch)
                )
            )
        )
        # NFD alone misses non-decomposing operators such as ≨ and ≫.
        unsupported_symbol = (cat == "Sm" and ch not in _ALLOWED_MATH_SYMBOLS
                              or cat == "Pd" and ch not in _MINUS_SIGNS)
        if cat in ("Cf", "Cc", "Cs", "Co", "Cn", "Zl", "Zp", "Zs") or ignorable or mark_hazard or unsupported_symbol:
            bad.append(f"U+{cp:04X}@pos{idx}")
        if not cat.startswith("M"):
            base = ch
    return bad


def contains_confusable_homoglyphs(text: str, lexicon: frozenset[str] = frozenset()) -> list[str]:
    """UTR #36 confusable scripts, mathematical/fullwidth look-alikes, and mixed-script words."""
    bad: list[str] = []
    for idx, ch in enumerate(text):
        cp = ord(ch)
        if (0x1D400 <= cp <= 0x1D7FF) or (0xFF01 <= cp <= 0xFF5E) or cp in (0x212A, 0x212B):
            bad.append(f"U+{cp:04X}@pos{idx}")
    masked = mask_identifiers(text, lexicon)
    for idx, ch in enumerate(masked):
        cp = ord(ch)
        if (
            (0x0400 <= cp <= 0x052F)
            or (0x2DE0 <= cp <= 0x2DFF)
            or (0xA640 <= cp <= 0xA69F)
            or (0x0530 <= cp <= 0x058F)
            or (0x13A0 <= cp <= 0x13FF)
            or (0xAB70 <= cp <= 0xABBF)
            or cp in _GREEK_CONFUSABLE_CODEPOINTS
            or (ch in "ıɑɡɪʀꜱ" and any(
                0 <= j < len(masked) and masked[j].isascii() and masked[j].isalpha()
                for j in (idx - 1, idx + 1)
            ))
        ):
            bad.append(f"U+{cp:04X}@pos{idx}")
    for m in _ALPHA_WORD_RE.finditer(masked):
        word = m.group(0)
        if word in UNIT_TABLE:
            continue
        has_latin = False
        has_non_latin = False
        for ch in word:
            if not unicodedata.category(ch).startswith("L"):
                continue
            if "a" <= ch <= "z" or "A" <= ch <= "Z":
                has_latin = True
            else:
                name = unicodedata.name(ch, "")
                if "LATIN" in name:
                    has_latin = True
                else:
                    has_non_latin = True
        if has_latin and has_non_latin:
            bad.append(f"mixed_script:{word}@pos{m.start()}")
    return bad


def normalize_numeric_literal(raw: str) -> str:
    """Canonical decimal string: ASCII minus, grouping commas removed, trailing zeros dropped."""
    s = raw.strip()
    for dash in _MINUS_SIGNS[1:]:
        s = s.replace(dash, "-")
    if re.fullmatch(r"[-+]?[1-9][0-9]{0,2}(?:,[0-9]{3})+(?:\.[0-9]+)?", s):
        s = s.replace(",", "")
    elif re.fullmatch(r"[-+]?[0-9]+,[0-9]+", s):
        s = s.replace(",", ".")
    if s.startswith("+"):
        s = s[1:]
    try:
        d = Decimal(s)
    except InvalidOperation:
        return s
    if not d.is_finite():
        return s
    # Decimal.normalize() rounds to the ambient precision before trimming zeros.
    norm = format(d, "f")
    if "." in norm:
        norm = norm.rstrip("0").rstrip(".")
    return "0" if norm in ("-0", "") else norm


@dataclass(frozen=True)
class Mention:
    """A numeral found in prose, in reading order. `end` includes an attached unit."""

    start: int
    end: int
    value: str
    unit: str | None


def build_entity_lexicon(
    atoms_by_tuple: Mapping[str, "EvidenceAtom"],
    arm_aliases: Mapping[str, tuple[str, ...]] | None = None,
) -> frozenset[str]:
    """Registered names that embed digits (PRO-C3, COL1A1, NX-410), lower-cased.

    Harvested from atom endpoints, arm identifiers, arm aliases, source document
    identifiers and units that contain numeric characters. Only these exact strings
    are masked before numeral extraction.
    """
    terms: set[str] = set()

    def harvest(text: str) -> None:
        for m in _ENTITY_TOKEN_RE.finditer(text):
            tok = m.group(0)
            if any(c.isnumeric() for c in tok):
                terms.add(tok.lower())

    for atom in atoms_by_tuple.values():
        harvest(atom.endpoint)
        for arm in list(atom.contrast.focal_arms) + list(atom.contrast.comparator_arms):
            terms.add(arm.lower())
            for part in arm.split(":")[-1].split("_"):
                harvest(part)
        doc_id = atom.provenance.document_id.strip()
        if any(c.isnumeric() for c in doc_id):
            terms.add(doc_id.lower())
        for q in (atom.focal_quantity, atom.comparator_quantity):
            if q is not None and q.unit and any(c.isnumeric() for c in q.unit):
                terms.add(q.unit.strip().lower())
    for aliases in (arm_aliases or {}).values():
        for alias in aliases:
            harvest(alias)
    return frozenset(terms)


def build_endpoint_phrases(atoms_by_tuple: Mapping[str, "EvidenceAtom"]) -> frozenset[str]:
    """Full registered endpoint names, lower-cased.

    A verbatim endpoint name is masked in prose, so a digit, a superscript or a
    word such as "reduced" inside the name is not read as a numeral or a cue.
    """
    return frozenset(a.endpoint.strip().lower() for a in atoms_by_tuple.values() if a.endpoint.strip())


@lru_cache(maxsize=512)
def _lexicon_regex(lexicon: frozenset[str]) -> re.Pattern[str] | None:
    if not lexicon:
        return None
    alt = "|".join(re.escape(t) for t in sorted(lexicon, key=lambda t: (-len(t), t)))
    return re.compile(r"(?<![A-Za-z0-9])(?:" + alt + r")(?![A-Za-z0-9])(?![.,][0-9])", re.IGNORECASE)


def _blank(text: str, pattern: re.Pattern[str] | None) -> str:
    if pattern is None:
        return text
    return pattern.sub(lambda m: " " * len(m.group(0)), text)


def mask_identifiers(text: str, lexicon: frozenset[str] = frozenset()) -> str:
    """Replace outcome identifiers and registered names by spaces (offsets preserved)."""
    return _blank(_blank(text, IDENTIFIER_MASK_RE), _lexicon_regex(lexicon))


def _matched_unit_key(m: re.Match[str]) -> str | None:
    return m.group("unit_direct") or m.group("unit_spaced")


def find_noncanonical_numerals(text: str, lexicon: frozenset[str] = frozenset()) -> list[str]:
    """Numerals written in forms the tokenizer will not read as an ASCII decimal.

    Outside registered names: any numeric character that is not an ASCII digit
    or one of six tabulated vulgar fractions (other scripts' digits, superscripts,
    circled digits, Roman-numeral characters); an unmasked letter or underscore
    glued directly to a digit (except a standalone prefix multiplier such as x10);
    and a numeral with a letter suffix that is not a recognized unit (29.4k, 29.4e3,
    3d without space). These fail closed.
    """
    bad: list[str] = []
    masked = mask_identifiers(text, lexicon)
    for idx, ch in enumerate(masked):
        if unicodedata.category(ch) in ("Nd", "No", "Nl") and not ("0" <= ch <= "9") and ch not in VULGAR_FRACTIONS:
            bad.append(f"U+{ord(ch):04X}@pos{idx}")
    chars = list(masked)
    for mm in _MULTIPLIER_RE.finditer(masked):
        if not _UNIT_AFTER_RE.match(masked, mm.end()):
            chars[mm.start():mm.end()] = " " * (mm.end() - mm.start())
    masked_no_mult = "".join(chars)
    for m in _GLUED_PREFIX_RE.finditer(masked_no_mult):
        bad.append(f"glued:{m.group(0).strip()}@pos{m.start()}")
    # A leading ± must not be silently dropped from a point estimate.
    # Preserve ordinary value ± spread forms with a numeric left operand.
    if "±" in masked:
        ends = {m.end() for m in NUM_TOKEN_RE.finditer(masked)}
        for op in re.finditer("±", masked):
            pos = op.start()
            while pos and masked[pos - 1].isspace():
                pos -= 1
            if pos not in ends:
                bad.append(f"unary-plus-minus@pos{op.start()}")
    for m in NUM_TOKEN_RE.finditer(masked):
        if _matched_unit_key(m) is None and m.end() < len(masked) and masked[m.end()].isalpha():
            bad.append(f"suffix:{masked[m.start():m.end() + 1]}@pos{m.start()}")
    return bad


def extract_mentions(text: str, lexicon: frozenset[str] = frozenset()) -> list[Mention]:
    """All numeral mentions in `text`, sorted by position."""
    masked = mask_identifiers(text, lexicon)
    found: list[Mention] = []

    def _is_designator_prefix(pos: int) -> bool:
        return bool(_DESIGNATOR_PREFIX_RE.search(masked[max(0, pos - 24):pos]))

    def with_unit(start: int, end: int, value: str) -> Mention:
        u = _UNIT_AFTER_RE.match(masked, end)
        ukey = _matched_unit_key(u) if u else None
        if u and ukey and not (ukey in ("d", "h", "s") and _is_designator_prefix(start)):
            return Mention(start, u.end(), value, UNIT_TABLE[ukey])
        return Mention(start, end, value, None)

    for idx, ch in enumerate(masked):
        if ch in VULGAR_FRACTIONS:
            found.append(with_unit(idx, idx + 1, VULGAR_FRACTIONS[ch]))

    for m in NUM_TOKEN_RE.finditer(masked):
        raw = (m.group("sign") or "") + m.group("num")
        ukey = _matched_unit_key(m)
        if ukey in ("d", "h", "s") and _is_designator_prefix(m.start()):
            found.append(Mention(m.start(), m.end("num"), normalize_numeric_literal(raw), None))
        else:
            unit = UNIT_TABLE[ukey] if ukey else None
            found.append(Mention(m.start(), m.end(), normalize_numeric_literal(raw), unit))

    for m in _MULTIPLIER_RE.finditer(masked):
        found.append(Mention(m.start(), m.end(), normalize_numeric_literal(m.group(1)), "fold"))

    def blank(pattern: re.Pattern[str], s: str) -> str:
        return pattern.sub(lambda m: " " * len(m.group(0)), s)

    words = blank(IDIOM_RE, masked)
    for m in WORD_FOLD_RE.finditer(words):
        found.append(Mention(m.start(), m.end(), WORD_NUMBERS[m.group(1).lower()], "fold"))
    words = blank(WORD_FOLD_RE, words)
    for m in WORD_COMPOUND_RE.finditer(words):
        total = _TENS[m.group(1).lower()] + _ONES[m.group(2).lower()]
        found.append(with_unit(m.start(), m.end(), str(total)))
    words = blank(WORD_COMPOUND_RE, words)
    for m in WORD_SINGLE_RE.finditer(words):
        if m.group(0).lower() == "second" and (
            re.search(r"\bper\s+$", words[:m.start()], re.IGNORECASE)
            or any(v.unit == "s" and v.start < m.start() < v.end for v in found)
        ):
            continue
        found.append(with_unit(m.start(), m.end(), WORD_NUMBERS[m.group(1).lower()]))

    # Include detached signs on the original spans. A dash inside a
    # numeric range is not an assertion about the sign of its right endpoint.
    for i, m in enumerate(found):
        sign = _DETACHED_MINUS_RE.search(masked, 0, m.start)
        if sign and not m.value.startswith("-"):
            if sign.group().strip() in _MINUS_SIGNS and re.search(r"\d\s*$", masked[:sign.start()]):
                continue
            found[i] = replace(m, start=sign.start(), value=normalize_numeric_literal("-" + m.value))
    found.sort(key=lambda x: (x.start, x.end))
    return found


def extract_prose_numeric_mentions(sentence: str) -> list[tuple[str, str | None]]:
    """(value, canonical_unit) pairs in reading order."""
    return [(m.value, m.unit) for m in extract_mentions(sentence)]


def atom_numeric_pool(atom: EvidenceAtom) -> set[str]:
    """Untyped union of every numeral an atom carries.

    Used only by the bag-of-numbers baselines. The prose verifier uses the
    role-typed pools of `atom_role_pools`, because an untyped pool lets a sample
    size or a digit from an endpoint name stand in for a measured value.
    """
    pool: set[str] = set()
    for q in (atom.focal_quantity, atom.comparator_quantity):
        if q is None:
            continue
        for v in (q.value, q.lower, q.upper):
            if v is not None:
                pool.add(normalize_numeric_literal(v))
    if atom.sample_size is not None:
        pool.add(str(atom.sample_size))
    if atom.p_value_or_interval:
        for nm, _ in extract_prose_numeric_mentions(atom.p_value_or_interval):
            pool.add(nm)
    for m_ep in re.finditer(r"[0-9]+(?:\.[0-9]+)?", atom.endpoint):
        pool.add(normalize_numeric_literal(m_ep.group(0)))
    for arm_id in list(atom.contrast.focal_arms) + list(atom.contrast.comparator_arms):
        tail = arm_id.split(":")[-1]
        for m_arm in re.finditer(r"[0-9]+(?:\.[0-9]+)?", tail):
            pool.add(normalize_numeric_literal(m_arm.group(0)))
    return pool


def prose_unit(unit: str | None) -> str | None:
    """The canonical unit the tokenizer attaches when `unit` follows a numeral, else None.

    Value slots are keyed by this reading of the atom's own unit string, so an
    atom's canonical rendering always agrees with its slots, whatever its unit.
    """
    if not unit:
        return None
    m = NUM_TOKEN_RE.match("0 " + unit.strip())
    ukey = _matched_unit_key(m) if m else None
    return UNIT_TABLE[ukey] if (m and ukey) else None


@dataclass(frozen=True)
class AtomPools:
    """Numerals an atom licenses in prose, separated by the role they play."""

    value_slots: frozenset[tuple[str, str | None]]  # measured values with the unit the tokenizer reads
    sample: frozenset[str]                          # sample size
    aux: frozenset[tuple[str, str | None]]          # numerals in the statistic string and in registered names
    outcome_units: frozenset[str]
    raw_units: frozenset[str]                       # the atom's unit strings exactly as recorded
    interval_pairs: frozenset[tuple[str, str]] = frozenset()  # (lower, upper) pairs for interval_bound slots

    @property
    def value_numbers(self) -> frozenset[str]:
        return frozenset(v for v, _ in self.value_slots)

    @property
    def aux_numbers(self) -> frozenset[str]:
        return frozenset(v for v, _ in self.aux)


def atom_role_pools(
    atom: EvidenceAtom,
    arm_aliases: Mapping[str, tuple[str, ...]] | None = None,
    lexicon: frozenset[str] = frozenset(),
) -> AtomPools:
    slots: set[tuple[str, str | None]] = set()
    units: set[str] = set()
    raw_units: set[str] = set()
    interval_pairs: set[tuple[str, str]] = set()
    for q in (atom.focal_quantity, atom.comparator_quantity):
        if q is None:
            continue
        pu = prose_unit(q.unit)
        if pu:
            units.add(pu)
        if q.unit:
            raw_units.add(q.unit.strip())
        for v in (q.value, q.lower, q.upper):
            if v is not None:
                slots.add((normalize_numeric_literal(v), pu))
        if q.kind == "interval_bound" and q.lower is not None and q.upper is not None:
            interval_pairs.add((normalize_numeric_literal(q.lower), normalize_numeric_literal(q.upper)))
    sample = {str(atom.sample_size)} if atom.sample_size is not None else set()
    aux: set[tuple[str, str | None]] = set()
    sources: list[str] = [atom.endpoint]
    if atom.p_value_or_interval:
        statistic = atom.p_value_or_interval
        marker = _PVAL_MARKER_RE.search(statistic)
        if marker and _scalar_p_pair(statistic) is None:
            # Never expose fragments of an unsupported p-expression as free numbers.
            statistic = statistic[:marker.start()]
        sources.append(statistic)
    for arm in list(atom.contrast.focal_arms) + list(atom.contrast.comparator_arms):
        sources.extend(arm.split(":")[-1].split("_"))
        sources.extend((arm_aliases or {}).get(arm, ()))
    for src in sources:
        for m in extract_mentions(src, lexicon):
            aux.add((m.value, m.unit))
    return AtomPools(
        frozenset(slots),
        frozenset(sample),
        frozenset(aux),
        frozenset(units),
        frozenset(raw_units),
        frozenset(interval_pairs),
    )


def classify_mention(m: Mention, pools: AtomPools) -> str | None:
    """None if the atom licenses the mention, else 'UNGROUNDED', 'UNIT' or 'ROLE'."""
    v, u = m.value, m.unit
    in_value = v in pools.value_numbers
    if in_value and (u is None or (v, u) in pools.value_slots):
        return None
    aux_units = {au for av, au in pools.aux if av == v}
    if aux_units and (u is None or u in aux_units):
        return None
    if v in pools.sample and u is None:
        return None
    if in_value:
        return "UNIT"
    if aux_units or v in pools.sample:
        return "ROLE" if u in pools.outcome_units else "UNIT"
    return "UNGROUNDED"


# Words that may follow a measured value written without a unit.
_CONTINUATION_WORDS = frozenset(
    "versus vs in on to from and or with for at of across among whereas while but although though compared relative "
    "respectively was were than after before by during under as".split()
)
_NEXT_TOKEN_RE = re.compile(r"[^\s,;:()\[\]{}.!?]+")
_RANGE_REST_RE = re.compile(r"^[-–—−‐‑‒]\s*([0-9]+(?:[.,][0-9]+)?)")


def unread_unit_after(text: str, m: Mention, pools: AtomPools) -> str | None:
    """The token after a unit-less measured value if it may be an unread unit, else None.

    A value written with no tabulated unit must be followed by the atom's own unit
    string, by a registered interval-range upper bound ('50-150 µM'), by punctuation,
    or by a function word. Anything else (mcg/mL, litres, million, a per-mille sign)
    could be a unit or multiplier the tokenizer cannot read, so it is refused.
    """
    rest = text[m.end:].lstrip(" \t               　")
    if not rest:
        return None
    for raw in pools.raw_units:
        if rest.startswith(raw) and not rest[len(raw):len(raw) + 1].isalnum():
            return None
    rm = _RANGE_REST_RE.match(rest)
    if rm and (m.value, normalize_numeric_literal(rm.group(1))) in pools.interval_pairs:
        return None
    tok = _NEXT_TOKEN_RE.match(rest)
    if tok is None or tok.group(0).lower() in _CONTINUATION_WORDS:
        return None
    return tok.group(0)


# ---------------------------------------------------------------------------
# Citation scoping, units, arm order and polarity over prose (I3_clause)
# ---------------------------------------------------------------------------

STRONG_SPLIT_RE = re.compile(
    r"(?:;|\bwhereas\b|\bwhile\b|\bbut\b|\beven\s+though\b|\balthough\b|\bthough\b"
    r"|,\s*(?=(?:(?:in|for|under|within|across|per|from)\s+)?"
    + _TUPLE_PAT
    + r"|\b[A-Za-z0-9_-]+\s+(?:was|were|had|reached|showed)\b)"
    r"|\band\b(?=[^.;]*" + _TUPLE_PAT + r"))",
    re.IGNORECASE,
)
WEAK_SPLIT_RE = re.compile(
    r"\bin\s+contrast\s+to\b|\bas\s+opposed\s+to\b|\bcompared\s+(?:with|to)\b|\brelative\s+to\b"
    r"|\bversus\b|\bvs\.?(?![A-Za-z])",
    re.IGNORECASE,
)

_COMPARATIVES = ("higher", "greater", "longer", "lower", "shorter", "smaller", "fewer")
_INC_RE = re.compile(
    r"\b(?:increas(?:e|es|ed|ing)|rise|rises|risen|rising|rose|raised|raises|elevat(?:ed|es|ion|ions)"
    r"|higher|greater|longer|gain(?:ed|s)?|grew|climbed|augmented|enhanced|up-?regulat(?:ed|ion)"
    r"|expanded|prolonged|lengthened|extended|stabilized|amplified|doubled|tripled|quadrupled)\b",
    re.IGNORECASE,
)
_DEC_RE = re.compile(
    r"\b(?:decreas(?:e|es|ed|ing)|reduc(?:e|es|ed|ing|tion|tions)|lower(?:ed|s)?|shorter|smaller|fewer"
    r"|fell|fall|falls|fallen|drop(?:s|ped)?|declin(?:e|es|ed|ing)|diminish(?:ed|es)?|shortened|suppress(?:ed|es|ion)"
    r"|attenuat(?:ed|es|ion)|halved|deplet(?:ed|ion)|abrogated|down-?regulat(?:ed|ion))\b",
    re.IGNORECASE,
)
# A negation cue, then at most four words (commas allowed), then the direction cue; or a "non-" prefix.
_NEGATED_TAIL_RE = re.compile(
    r"(?:(?:\b(?:not|no|never|neither|nor|without|rather\s+than|failed\s+to|unable\s+to|lack\s+of|absence\s+of)|n't)"
    r"(?:[\s,]+[A-Za-z-]+){0,4}[\s,]*|\bnon-)$",
    re.IGNORECASE,
)
_FOCAL_DENIAL_RE = re.compile(
    r"\b(?:not|nor|never|rather\s+than)\s+(?:seen\s+|observed\s+|present\s+|found\s+)?"
    r"(?:(?:in|on|for|with|among)\s+)?(?:the\s+)?",
    re.IGNORECASE,
)
# A direction cue is read as describing the comparator arm only when that arm is its adjacent
# subject. Any punctuation mark or connective between the arm and the cue starts a new clause,
# and so does a gap of more than four words (release 3.2; release 3.1 recognised only ";", ":"
# and "and/but/yet <one word>" directly before the cue). This is a bounded surface rule, not a parser.
_CLAUSE_RESET_RE = re.compile(
    r"[;:,]|\b(?:and|but|yet|so|while|whereas|although|though|because|since|instead|however|then|when|where)\b"
    r"|^\s*(?:\S+\s+){4,}\S+\s*$",
    re.IGNORECASE,
)
_ATTRIBUTION_RE = re.compile(r"\s*(?:in|on|for|with|among|of)\s+(?:the\s+)?", re.IGNORECASE)
_FROM_TO_WORD_RE = re.compile(r"\b(from|to)\b", re.IGNORECASE)
# An arm named only as the reference of a comparison ("compared with vehicle slices") is not the subject.
_REFERENCE_TAIL_RE = re.compile(
    r"(?:compared\s+(?:with|to)|in\s+contrast\s+to|as\s+opposed\s+to|versus|vs\.?|relative\s+to"
    r"|than(?:\s+(?:in|on|for|with|among))?|against|over)\s+(?:the\s+)?$",
    re.IGNORECASE,
)
_CONTRAST_CONNECTOR_RE = re.compile(
    r"\b(?:versus|vs\.?(?![A-Za-z])|compared\s+(?:with|to)|relative\s+to|against|than"
    r"|whereas|while|but|even\s+though|although|though|in\s+contrast\s+to|as\s+opposed\s+to|respectively)\b",
    re.IGNORECASE,
)
_CITATION_INTRODUCER_RE = re.compile(r"\b(?:see|cf|also|and|or|in|for|from|per|ref|refs)\b", re.IGNORECASE)
_CUE_DENIER_SUFFIX_RE = re.compile(r"^-(?:free|na[iï]ve|independent|deficient|negative)\b", re.IGNORECASE)
_CUE_DENIER_PREFIX_RE = re.compile(r"(?:non|un)-$", re.IGNORECASE)
_PAREN_UNIT_RE = re.compile(r"\(\s*([^()]+?)\s*\)")
_SAMPLE_PREFIX_RE = re.compile(r"\bn\s*=\s*$", re.IGNORECASE)
_COUNT_NOUN_AFTER_RE = re.compile(
    r"^\s+(?:patients|participants|subjects|mice|rats|animals|donors|slices|athletes|arms|cohorts|trials|studies|servers|plots)\b",
    re.IGNORECASE,
)
_PVAL_MARKER_RE = re.compile(r"\bp(?:[\s-]*value)?\s*(<=|>=|<|>|=|≤|≥|≈|~)\s*", re.IGNORECASE)
# Prose may pool a p-value across tuples. Metadata remains strictly scalar.
_PVAL_PREFIX_RE = re.compile(
    r"\bp(?:[\s-]*values?)?\s*(?:(?:was|were|is|are)\s+)?(<=|>=|<|>|=|≤|≥|≈|~)\s*$", re.I
)
_PVAL_COPULA_RE = re.compile(r"\bp(?:[\s-]*values?)?\s+(?:was|were|is|are)\s+$", re.I)
# A denial governing a probability and a claim about statistical significance
# have different meanings. Keep them separate even when only a "(" intervenes.
_NONSIGNIFICANCE_RE = re.compile(
    r"\b(?:non[- ]?significant|(?:not|never)\s+(?:statistically\s+)?significant"
    r"|(?:not|never|failed\s+to|didn['’]t)\s+(?:reach|attain|achieve|meet|show)"
    r"\s+(?:statistical\s+)?significance)\b[\s,;:(\[]*$", re.I
)
_NEGATED_P_PREFIX_RE = re.compile(
    r"\b(?:not|never|without|no|failed\s+to|didn['’]t)"
    r"(?:\s+(?:reach|attain|achieve|meet|satisfy|exceed|observe|show|find|demonstrate|report|a|the|threshold|of)){0,5}\s*$",
    re.I,
)


def _p_operator(prefix: str) -> str | None:
    match = _PVAL_PREFIX_RE.search(prefix)
    if match is None:
        return None
    op = match.group(1)
    return {"≤": "<=", "≥": ">=", "~": "≈"}.get(op, op)

def _scalar_p_pair(statistic: str) -> tuple[str, str] | None:
    """One complete decimal probability. Allow explicit accompanying CI or sample data."""
    markers = list(_PVAL_MARKER_RE.finditer(statistic))
    if len(markers) != 1:
        return None
    marker = markers[0]
    if _NEGATED_P_PREFIX_RE.search(statistic[:marker.start()]):
        return None
    literal = re.fullmatch(
        r"(0(?:\.[0-9]+)?|1(?:\.0+)?)"
        r"(?:\s*\((?:(?:log[- ]rank|fisher(?:'s)? exact|(?:two|one)[- ](?:sided|tailed)|chi[- ]square|wilcoxon"
        r"|mann[-– ]whitney(?: u)?)(?: test)?|student['’]s t(?:[- ]test)?)\))?"
        r"(?:\s*[,;]\s*(?:[0-9]+(?:\.[0-9]+)?%\s*)?CI\b[^;]*)?"
        r"(?:\s*[,;]\s*n\s*=\s*[0-9]+)?",
        statistic[marker.end():].strip(), re.I)
    if not literal:
        return None
    val = literal[1]
    op = _p_operator(statistic[:marker.end()])
    if op is None or (op in ("<", "<=", "=", "≈") and Decimal(val) == 0) or (op == ">" and Decimal(val) == 1):
        return None
    return normalize_numeric_literal(val), op


def _valid_probability_metadata(statistic: str) -> bool:
    """Permit non-scalar annotations, without licensing a mantissa or range end."""
    if _scalar_p_pair(statistic) is not None:
        return True
    markers = list(_PVAL_MARKER_RE.finditer(statistic))
    if len(markers) != 1:
        return False
    marker = markers[0]
    tail = statistic[marker.end():].strip()
    if (_NEGATED_P_PREFIX_RE.search(statistic[:marker.start()]) or
            re.search(r"\b(?:not|never|without|no)\b[^;]*$", statistic[:marker.start()], re.I)):
        return False
    if re.fullmatch(r"\d+(?:\.\d+)?[Ee][+-]?\d{1,4}", tail):
        val = Decimal(tail)
        return 0 < val <= 1 and not (marker[1] == ">" and val == 1)
    bounds = re.fullmatch(r"(0\.\d+)\s*[-–]\s*(0\.\d+)\s*\(range across the [a-z]+ factors\)",tail,re.I)
    if marker[1] == "=" and bounds:
        return 0 < Decimal(bounds[1]) <= Decimal(bounds[2]) <= 1
    # A paper's qualitative "much less than" is not an exact probability.
    return marker[1] == "<" and bool(re.fullmatch(r"<\s*0\.\d+",tail)) and Decimal(tail[1:].strip())>0


def _probability_prefix(prefix: str) -> str | None:
    """Treat a bare copula as equality. Decline unsupported verbal and negated p forms."""
    m = _PVAL_PREFIX_RE.search(prefix) or _PVAL_COPULA_RE.search(prefix)
    if m:
        if _NEGATED_P_PREFIX_RE.search(prefix[:m.start()]):
            return "UNRESOLVED"
        return _p_operator(prefix) or "="
    if re.search(r"\bp(?:[\s-]*values?)?\s+"
                 r"(?:(?:is|was|were|are|not|never|did|does|do|failed\s+to|didn['’]t|"
                 r"remains?|remained|far|well|just|slightly)\s+)*"
                 r"(?:(?:greater|higher|more|less|lower|smaller)\s+than|below|above|under|over|"
                 r"at\s+(?:least|most)|equal\s+to|exceed(?:ed|s|ing)?|surpass(?:ed|es)?|"
                 r"(?:fall(?:s|ing)?|fell|fallen)\s+(?:below|under)|approach(?:ed|es|ing)?|"
                 r"of|[=<>≤≥~≈]+)\s*$", prefix, re.I):
        return "UNRESOLVED"
    return None


def _p_context_unresolved(prefix: str, value: str, op: str) -> bool:
    # Flag a possible mismatch for manual review. A p-value alone does not
    # establish the study's testing threshold or multiplicity adjustment.
    marker = _PVAL_PREFIX_RE.search(prefix) or _PVAL_COPULA_RE.search(prefix)
    if not marker or not _NONSIGNIFICANCE_RE.search(prefix[:marker.start()]):
        return False
    threshold = Decimal("0.05")
    return ((op == "<" and Decimal(value) <= threshold)
            or (op in {"<=", "="} and Decimal(value) < threshold))


# Negated inequality prefixes are checked before unnegated ones so symbolic and
# verbal negations invert cleanly (e.g. "not < 5%" -> ">=", "not <= 5%" -> ">",
# "never > 10%" -> "<=", "not fewer than 5" / "never less than 5%" -> ">=").
_NEGATED_INEQ_PREFIX_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:not|never|neither|nor)\s*(?:<=|≤)\s*$", re.IGNORECASE), ">"),
    (re.compile(r"\b(?:not|never|neither|nor)\s+at\s+most\s+$", re.IGNORECASE), ">"),
    (re.compile(r"\b(?:not|never|neither|nor)\s*<\s*$", re.IGNORECASE), ">="),
    (re.compile(r"\b(?:not|never|no|neither|nor)\s+(?:less|fewer)\s+than\s+$", re.IGNORECASE), ">="),
    (re.compile(r"\b(?:not|never|neither|nor)\s+(?:below|under)\s+$", re.IGNORECASE), ">="),
    (
        re.compile(
            r"\b(?:(?:did|does|do)\s+not|didn't|doesn't|never|failed\s+to)\s+fall\s+(?:below|under)\s+$",
            re.IGNORECASE,
        ),
        ">=",
    ),
    (re.compile(r"\b(?:not|never|neither|nor)\s*(?:>=|≥)\s*$", re.IGNORECASE), "<"),
    (re.compile(r"\b(?:not|never|neither|nor)\s+at\s+least\s+$", re.IGNORECASE), "<"),
    (re.compile(r"\b(?:not|never|neither|nor)\s*>\s*$", re.IGNORECASE), "<="),
    (
        re.compile(
            r"\b(?:not|never|no|neither|nor)\s+(?:more|greater|higher|longer)\s+than\s+$",
            re.IGNORECASE,
        ),
        "<=",
    ),
    (re.compile(r"\b(?:not|never|neither|nor)\s+(?:above|over|exceeding)\s+$", re.IGNORECASE), "<="),
    (
        re.compile(
            r"\b(?:(?:did|does|do)\s+not|didn't|doesn't|never|failed\s+to)\s+exceed(?:ed)?\s+$",
            re.IGNORECASE,
        ),
        "<=",
    ),
)
_PLAIN_INEQ_PREFIX_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:>=|≥)\s*$|\bat\s+least\s+$", re.IGNORECASE), ">="),
    (re.compile(r"(?:<=|≤)\s*$|\bat\s+most\s+$", re.IGNORECASE), "<="),
    (re.compile(r">\s*$|\b(?:exceed(?:ed|s|ing)?|(?:more|greater|higher|longer)\s+than|above|over)\s+$", re.IGNORECASE), ">"),
    (re.compile(r"<\s*$|\b(?:(?:less|fewer|lower|shorter|smaller)\s+than|below|under)\s+$", re.IGNORECASE), "<"),
    (re.compile(r"(?:≈|~)\s*$|\b(?:approximately|approx\.?|about|roughly|around)\s+$", re.IGNORECASE), "≈"),
)
_INEQ_PREFIX_RULES: tuple[tuple[re.Pattern[str], str], ...] = _NEGATED_INEQ_PREFIX_RULES + _PLAIN_INEQ_PREFIX_RULES
_STACKED_BOUND_NEG_RE = re.compile(
    r"(?:\b(?:not|never|without|hardly|scarcely|barely|(?:did|does|do)\s+not)|n't)\s+(?:ever\s+)?"
    r"(?:\b(?:not|never|no|neither|nor|without|hardly|scarcely|barely|fail(?:ed)?\s+to)\b)"
    r"(?:\s+|\s*(?:<=|>=|<|>|=|≤|≥|≈|~)"
    r"|\s+(?:at\s+(?:least|most)|(?:less|fewer|more|greater|higher|longer)\s+than"
    r"|below|under|above|over|exceed(?:ed|ing)?|fall\s+(?:below|under)))*\s*$",
    re.IGNORECASE,
)
_AMBIGUOUS_PRE_INEQ_RE = re.compile(
    r"(?:\b(?:hardly|scarcely|barely)\s*(?:<=|>=|<|>|=|≤|≥|≈|~|"
    r"\b(?:at\s+(?:least|most)|(?:less|fewer|more|greater|higher|longer)\s+than|below|under|above|over|exceed(?:ed|s|ing)?)\b)?\s*$"
    r"|\b(?:not|never|neither|nor|without)\s*(?:=|≈|~|\b(?:approximately|approx\.?|about|roughly|around|exactly)\b)\s*$)",
    re.IGNORECASE,
)
_RESIDUAL_BOUND_NEG_RE = re.compile(
    r"\b(?:not|never|neither|nor|hardly|scarcely|barely)\s*$",
    re.IGNORECASE,
)

PooledPolicy = Literal["reject", "permit"]

_OPENERS, _CLOSERS = "([{", ")]}"


def parse_prose_bound_operator(prefix: str) -> str | None:
    """Return the effective relational operator preceding a numeral, 'AMBIGUOUS_NEGATION', or None."""
    if _PVAL_PREFIX_RE.search(prefix):
        return None
    if _STACKED_BOUND_NEG_RE.search(prefix) or _AMBIGUOUS_PRE_INEQ_RE.search(prefix):
        return "AMBIGUOUS_NEGATION"
    for pat, op in _NEGATED_INEQ_PREFIX_RULES:
        if pat.search(prefix):
            return op
    if _RESIDUAL_BOUND_NEG_RE.search(prefix):
        return "AMBIGUOUS_NEGATION"
    for pat, op in _PLAIN_INEQ_PREFIX_RULES:
        marker = pat.search(prefix)
        if marker:
            # A modifier between a negative cue and the bound invalidates
            # the plain reading. Do not infer the scope of free-form negation.
            head = prefix[:marker.start()]
            if re.search(r"\b(?:not|never|without|failed\s+to|didn't|doesn't)(?:\s+[A-Za-z]+){0,4}\s*$",
                         head, re.IGNORECASE):
                return "AMBIGUOUS_NEGATION"
            return op
    return None


def parse_prose_quantity_bound(
    fragment: str,
    *,
    default_unit_dimension: str = "unspecified",
) -> QuantitySpec:
    """Parse a prose quantity/bound snippet conservatively into a `QuantitySpec`.

    Inverts clean symbolic and verbal negated inequalities (`'not <5%'` -> `>= 5 %`,
    `'never >10%'` -> `<= 10 %`, `'not fewer than 5 days'` -> `>= 5 days`), while
    bailing out conservatively to `missing_numeric` on forbidden Unicode, stacked
    or ambiguous residual negations (`'not 5%'`, `'not never <5%'`, `'hardly <5%'`),
    or unrecognized/missing units.
    """
    if contains_forbidden_unicode(fragment) or find_noncanonical_numerals(fragment):
        return QuantitySpec(kind="missing_numeric", missing_reason="noncanonical_or_forbidden_surface_form")
    mentions = extract_mentions(fragment)
    if len(mentions) != 1 or mentions[0].unit is None:
        return QuantitySpec(kind="missing_numeric", missing_reason="ambiguous_or_unitless_quantity_fragment")
    m = mentions[0]
    prefix = fragment[:m.start]
    op = parse_prose_bound_operator(prefix)
    if op == "AMBIGUOUS_NEGATION":
        return QuantitySpec(kind="missing_numeric", missing_reason="ambiguous_residual_negation")
    eff_op: RelationOp = "=" if op is None else op  # type: ignore[assignment]
    if eff_op in ("<", "<=", ">", ">="):
        return QuantitySpec(
            kind="censored_observation",
            relation=eff_op,
            value=m.value,
            unit=m.unit,
            unit_dimension=default_unit_dimension,
        )
    return QuantitySpec(
        kind="point_level",
        relation=eff_op,
        value=m.value,
        unit=m.unit,
        unit_dimension=default_unit_dimension,
    )


def _depth_profile(sentence: str) -> list[int] | None:
    """Bracket depth at each character (round, square, curly), or None if unbalanced."""
    depth = 0
    out: list[int] = []
    for ch in sentence:
        if ch in _OPENERS:
            depth += 1
            out.append(depth)
        elif ch in _CLOSERS:
            out.append(depth)
            depth -= 1
            if depth < 0:
                return None
        else:
            out.append(depth)
    return out if depth == 0 else None


def _split_at_depth0(text: str, offset: int, depth: list[int], pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    """Spans of `text` (absolute offsets) separated by depth-0 matches of `pattern`."""
    spans: list[tuple[int, int]] = []
    last = 0
    for m in pattern.finditer(text):
        if depth[offset + m.start()] > 0:
            continue
        spans.append((offset + last, offset + m.start()))
        last = m.end()
    spans.append((offset + last, offset + len(text)))
    return spans


def _is_citation_only_segment(text: str) -> bool:
    """True when `text` carries only outcome anchors and citation connectives.

    The word "respectively" counts as a connective here (release 3.2). Without that, appending
    the word to a trailing citation list, or putting it in front of a leading one, turned the
    list into a clause of its own, so each cited tuple got a scope of one and the pooled
    refusal was avoided.
    """
    stripped = TUPLE_RE.sub(" ", text)
    stripped = _CITATION_INTRODUCER_RE.sub(" ", stripped)
    stripped = re.sub(r"\brespectively\b", " ", stripped, flags=re.IGNORECASE)
    return not any(ch.isalnum() for ch in stripped)


def scope_segments(sentence: str) -> list[tuple[str, tuple[str, ...]]] | None:
    """Two-level citation scoping: [(segment_text, cited_tuples)], or None if unbalanced.

    1. Strong separators (; whereas, while, but, although, though, clause comma,
       'and' before a cited tuple) cut the sentence into statements.
    2. Inside a statement, weak contrast connectors (versus, compared with,
       relative to, ...) cut fragments. If two fragments cite different tuples
       each fragment keeps its own scope; otherwise the statement is one segment.
    3. A fragment or statement that cites nothing inherits the scope of the
       nearest preceding scoped segment, else the nearest following one.
    4. Pure citation-only fragments (e.g. "; see C500:O2 and C500:O1" or
       "and (C500:O1)") fold into their adjacent empirical segment so split
       trailing/leading pooled citations keep their joint tuple scope.
    Only separators at bracket depth 0 count.
    """
    depth = _depth_profile(sentence)
    if depth is None:
        return None

    def tuples_in(a: int, b: int) -> tuple[str, ...]:
        return tuple(dict.fromkeys(TUPLE_RE.findall(sentence[a:b])))

    # Each entry: [text_parts, scope]; scope == () marks an orphan awaiting inheritance.
    segments: list[list[Any]] = []
    for s_a, s_b in _split_at_depth0(sentence, 0, depth, STRONG_SPLIT_RE):
        if not sentence[s_a:s_b].strip():
            continue
        frags = [
            (f_a, f_b, tuples_in(f_a, f_b))
            for f_a, f_b in _split_at_depth0(sentence[s_a:s_b], s_a, depth, WEAK_SPLIT_RE)
            if sentence[f_a:f_b].strip()
        ]
        scoped = [f for f in frags if f[2]]
        if len({f[2] for f in scoped}) >= 2:
            local: list[list[Any]] = []
            pending: list[str] = []
            for f_a, f_b, f_scope in frags:
                text = sentence[f_a:f_b].strip()
                if f_scope:
                    local.append([pending + [text], f_scope])
                    pending = []
                elif local:
                    local[-1][0].append(text)
                else:
                    pending.append(text)
            segments.extend(local)
        else:
            segments.append([[sentence[s_a:s_b].strip()], tuples_in(s_a, s_b)])

    resolved: list[list[Any]] = []
    leading: list[str] = []
    for parts, scope in segments:
        if scope:
            resolved.append([leading + parts, scope])
            leading = []
        elif resolved:
            resolved[-1][0].extend(parts)
        else:
            leading.extend(parts)
    if leading and not resolved:
        resolved.append([leading, ()])

    merged: list[list[Any]] = []
    pending_parts: list[str] = []
    pending_scope: list[str] = []
    for parts, scope in resolved:
        joined = " ".join(parts)
        if scope and _is_citation_only_segment(joined):
            if merged:
                merged[-1][0].extend(parts)
                merged[-1][1] = tuple(dict.fromkeys(list(merged[-1][1]) + list(scope)))
            else:
                pending_parts.extend(parts)
                pending_scope.extend(scope)
        else:
            combined_scope = tuple(dict.fromkeys(pending_scope + list(scope)))
            merged.append([pending_parts + parts, combined_scope])
            pending_parts = []
            pending_scope = []
    if pending_parts:
        if merged:
            merged[-1][0].extend(pending_parts)
            merged[-1][1] = tuple(dict.fromkeys(list(merged[-1][1]) + pending_scope))
        else:
            merged.append([pending_parts, tuple(dict.fromkeys(pending_scope))])
    return [(" ".join(parts), tuple(scope)) for parts, scope in merged]


def _arm_cues(arms: Sequence[str], arm_aliases: Mapping[str, tuple[str, ...]]) -> list[str]:
    cues: list[str] = []
    for a in arms:
        for c in arm_aliases.get(a, (a.split(":")[-1],)):
            if c:
                cues.append(c.lower())
    return cues


def _cue_starts_at(haystack: str, cue: str, pos: int) -> bool:
    if not haystack.startswith(cue, pos):
        return False
    end = pos + len(cue)
    if pos > 0 and haystack[pos - 1].isalnum():
        return False
    if end < len(haystack) and haystack[end].isalnum():
        return False
    if _CUE_DENIER_PREFIX_RE.search(haystack[max(0, pos - 4):pos]):
        return False
    if _CUE_DENIER_SUFFIX_RE.match(haystack[end:]):
        return False
    return True


def _cue_hits(haystack: str, cues: Sequence[str]) -> list[tuple[int, int]]:
    hits: list[tuple[int, int]] = []
    for c in cues:
        start = 0
        while True:
            p = haystack.find(c, start)
            if p < 0:
                break
            if _cue_starts_at(haystack, c, p):
                hits.append((p, p + len(c)))
            start = p + 1
    return hits


def _cue_text(text: str, atom: EvidenceAtom) -> str:
    """Lower-cased text for cue search: outcome identifiers and the atom's own endpoint name blanked."""
    return mask_identifiers(text, frozenset({atom.endpoint.strip().lower()})).lower()


def _true_direction(atom: EvidenceAtom) -> Literal["increase", "decrease"] | None:
    fq, cq = atom.focal_quantity, atom.comparator_quantity
    if fq.kind == "relative_change":
        return fq.change_direction if fq.change_direction in ("increase", "decrease") else None
    if fq.kind == "point_level" and cq is not None and cq.kind == "point_level" and fq.value and cq.value:
        fv, cv = _parse_decimal_strict(fq.value), _parse_decimal_strict(cq.value)
        if fv > cv:
            return "increase"
        if fv < cv:
            return "decrease"
    return None


# Negative slopes and signed differences can both encode loss. A comparison of how much was *lost*
# has the reverse ordering to a comparison of the signed slopes.
_LOSS_LABEL = (r"(?:the\s+)?(?:adjusted\s+)?(?:annual\s+)?(?:rate\s+of\s+)?"
               r"(?:fvc\s+)?(?:decline|loss|deterioration)(?:\s+in\s+fvc)?")
_LOSS_DEGREE = r"less|more|smaller|greater|slower|faster|lower|higher|larger"
_LOSS_VERB = (r"reduce[ds]?|decrease[ds]?|slow(?:ed|s)?|increase[ds]?|accelerate[ds]?|"
              r"worsen(?:ed|s)?|aggravate[ds]?|attenuate[ds]?")
_LOSS_ADVERB = r"(?:(?:significantly|substantially|markedly|considerably|slightly|much)\s+)?"
_LOSS_COMPARISON_RE = re.compile(
    rf"\b(?:(?:declined|deteriorated|worsened)\s+{_LOSS_ADVERB}(more slowly|more rapidly|less|more|slower|faster)"
    rf"|(slow(?:ed|s)?|accelerate[ds]?)\s+(?:the\s+)?(?:annual\s+)?fvc\s+change"
    rf"|({_LOSS_VERB}|{_LOSS_DEGREE})\s+{_LOSS_LABEL}"
    rf"|{_LOSS_LABEL}\s+(?:(?:was|is|has been)\s+)?{_LOSS_ADVERB}({_LOSS_DEGREE}|{_LOSS_VERB}))\b")
_CLINICAL_ADVERSE_RE = re.compile(
    r"\b(?:worsen(?:ed|s|ing)?|deteriorat(?:e|ed|es|ing|ion)|impair(?:ed|s|ing|ment)?|"
    r"exacerbat(?:e|ed|es|ing|ion)|aggravat(?:e|ed|es|ing|ion)|detrimental|"
    r"inferior|unfavou?rable|harmful)\b")
_CLINICAL_BENEFIT_RE = re.compile(
    r"\b(?:improv(?:e|es|ed|ing|ement)|beneficial|favou?rable|superior)\b")
# Denials preceding an attributed clinical predicate may span more words
# than the local numeric cue grammar. Keep the search within the clause.
_DIRECTION_DENIAL_RE = re.compile(
    r"\b(?:no|not|never|without|neither|absence of|lack of|failed to|"
    r"(?:false|incorrect|untrue)\s+that)\b[^;:,.!?]*$")


def _subject_hits(low: str, hits: Sequence[tuple[int, int]],
                  others: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Exclude preposed references and aliases embedded in a longer opposing label."""
    result = []
    for a, b in hits:
        if any(x <= a and b <= y and y-x > b-a for x, y in others):
            continue
        prefix = low[:a]
        lead = re.search(r"\b(?:those|patients|participants)\s+(?:receiving|given|taking|on)\s+$", prefix)
        if lead:
            prefix = prefix[:lead.start()]
        if not _REFERENCE_TAIL_RE.search(prefix):
            result.append((a, b))
    return result


def _check_direction(
    text: str,
    atom: EvidenceAtom,
    arm_aliases: Mapping[str, tuple[str, ...]],
    lexicon: frozenset[str] = frozenset(),
) -> list[str]:
    """Polarity check for one single-outcome segment.

    First distinguish loss magnitude, event labels and clinical polarity
    from numeric ordering. For the remaining numeric cues the rules below
    are bounded surface checks, not a general semantic parser.

    A verb or noun cue is ignored when the nearest arm mention before it is a
    comparator arm (it then describes the comparator). A comparative (higher,
    greater, longer, lower, shorter, smaller, fewer) attributed to the comparator
    arm, by position or by a following "in <comparator>", is read with its
    direction reversed. A negated cue of the true direction (including a post-hoc
    denial "not in <focal_arm>") is an error. Otherwise the governing cue is the
    last counted cue before the first mention of the focal value; if no cue
    precedes that value, the segment is wrong when it holds only cues of the
    opposite class.
    """
    true_dir = _true_direction(atom)
    low = _cue_text(text, atom)
    focal_cues = _arm_cues(atom.contrast.focal_arms, arm_aliases)
    comp_cues = _arm_cues(atom.contrast.comparator_arms, arm_aliases)
    focal_hits = _cue_hits(low, focal_cues)
    comp_hits = _cue_hits(low, comp_cues)

    # The baseline in a preposed "compared with B" cannot govern
    # a subsequent numeric, clinical or signed-change comparison.
    f_subjects = _subject_hits(low, focal_hits, comp_hits)
    c_subjects = _subject_hits(low, comp_hits, focal_hits)

    def governed_by_comparator(pos: int) -> bool:
        f_before = max((b for a, b in f_subjects if b <= pos), default=-1)
        c_before = max((b for a, b in c_subjects if b <= pos), default=-1)
        if c_before <= f_before:
            return False
        return not bool(_CLAUSE_RESET_RE.search(low[c_before:pos]))

    def arm_at(pos: int) -> str | None:
        # A comparator may also be a substring of a combination therapy.
        f = max((b for a, b in focal_hits if a == pos), default=-1)
        c = max((b for a, b in comp_hits if a == pos), default=-1)
        if f == c:
            return None if f < 0 else "ambiguous"
        return "focal" if f > c else "comparator"

    def attributed_to_comparator(end: int) -> bool:
        m = _ATTRIBUTION_RE.match(low, end)
        return bool(m) and arm_at(m.end()) == "comparator"

    def unclear():
        return [f"I3_CLINICAL_DIRECTION_UNRESOLVED ({atom.outcome_tuple})"]

    def erase(match):
        nonlocal low
        low = low[:match.start()] + " " * (match.end()-match.start()) + low[match.end():]

    def denied(pos: int) -> bool:
        return bool(_NEGATED_TAIL_RE.search(low[:pos]) or _DIRECTION_DENIAL_RE.search(low[:pos]))

    fq, cq = atom.focal_quantity, atom.comparator_quantity
    endpoint = atom.endpoint.strip().lower()
    signed_loss = (
        true_dir is not None and cq is not None
        and fq.kind == cq.kind == "point_level" and fq.relation == cq.relation == "="
        and fq.unit and cq.unit and canonical_unit(fq.unit) == canonical_unit(cq.unit)
        and Decimal(fq.value) < 0 and Decimal(cq.value) < 0
        and re.search(r"\b(?:decline|change|slope|loss)\b", endpoint))
    if signed_loss:
        # Use unmasked text to recover the endpoint noun in "reduced the
        # annual rate of decline". Consume only that comparison. Subsequent
        # contradictory cues remain available to the ordinary checks.
        for m in _LOSS_COMPARISON_RE.finditer(text.lower()):
            degree = next(g for g in m.groups() if g)
            if "fvc" in m[0] and not re.search(r"\bfvc\b|forced vital capacity", endpoint):
                return unclear()
            less = degree.startswith(("less", "smaller", "slow", "lower", "reduc", "decreas",
                                      "attenuat", "more slowly"))
            if denied(m.start()):
                # A literal denial of worsening is consistent with a smaller
                # loss. Do not license statistical claims or double negatives.
                denial = re.search(r"\bdid not\s+$", low[:m.start()])
                if not denial or degree != "worsen" or denied(denial.start()):
                    return unclear()
                less = True
            on_comp = governed_by_comparator(m.start()) or attributed_to_comparator(m.end())
            focal_lost_less = less != on_comp
            if focal_lost_less != (true_dir == "increase"):
                return unclear()
            if (_CLINICAL_ADVERSE_RE.search(m[0]) and
                    atom.polarity != ("favorable" if focal_lost_less else "unfavorable")):
                return unclear()
            erase(m)
        # Both observed changes are negative. A higher signed change
        # does not license a claim of an absolute gain in lung volume.
        if re.search(r"\bfvc\b|forced vital capacity", endpoint) and re.search(
            r"\b(?:(?:increase[ds]?|raise[ds]?|gain(?:ed|s)?)\s+(?:the\s+)?(?:fvc|forced vital capacity)"
            r"|(?:fvc|forced vital capacity)\s+(?:rose|grew|increase[ds]?))\b"
            r"(?!\s+(?:slope|change|rate)\b)", low):
            return unclear()
        # A purely descriptive shorter label with an explicit measured
        # value does not compare magnitudes ("the decline was -114.7 ...").
        for m in re.finditer(r"\b(?:fvc )?(?:decline(?: in fvc)?\s+(?:was|is)|declined)(?=\s+[-−]\d)", low):
            if denied(m.start()):
                return unclear()
            erase(m)
        # Do not interpret a residual noun as a signed numeric comparison.
        if re.search(r"\b(?:decline|loss|declined|slowed|accelerated)\b", low):
            return unclear()

    elif (_LOSS_COMPARISON_RE.search(text.lower()) and
          any(_DIMENSION_ALIASES.get(q.unit_dimension, q.unit_dimension) == "flow_rate"
              for q in (fq, cq) if q is not None)):
        # Unmatched units, crossed signs, bounds or ties cannot establish
        # a strict ordering of two negative point slopes by this rule.
        return unclear()

    # Abbreviated event names retain their role as labels. "Increase in
    # worsening renal function" still has the numeric cue "increase".
    rate = (atom.statistic_kind == "proportion" and _is_percent_unit(fq.unit)
            and fq.kind == "point_level" and fq.value is not None)
    label = re.sub(r"\s+(?:rate|proportion|incidence|percentage)$", "", endpoint)
    if rate and label.startswith("worsening "):
        for m in re.finditer(r"\b" + re.escape(label) + r"\b", text.lower()):
            # A denial may include modifiers. Leave quantitative trends
            # ("no increase in worsening renal function") to cue polarity.
            neg = re.search(r"\b(?:no|not|without|never)(?:\s+[\w-]+){0,3}\s+$", low[:m.start()])
            if neg and not (_INC_RE.search(neg[0]) or _DEC_RE.search(neg[0])):
                return unclear()
            erase(m)

    def event_occurrence(m):
        if not rate or m[0] != "worsened" or not endpoint.startswith("worsening "):
            return False
        event_subject = label.removeprefix("worsening ")
        if not re.search(r"\b" + re.escape(event_subject) + r"\s+$", low[:m.start()]):
            return False
        # Match the percentage to its labelled arm in either order.
        # Unlabelled rates may start with the focal value only.
        attr = re.match(r"\s+(?:in|among)\s+(?:the\s+)?", low[m.end():])
        if not attr:
            return False
        i = m.end() + attr.end()
        def matches(value, role):
            q = fq if role == "focal" else cq if role == "comparator" else None
            return (q is not None and q.kind == "point_level" and _is_percent_unit(q.unit)
                    and q.value is not None and Decimal(value) == Decimal(q.value))
        first_arm = arm_at(i)
        if first_arm is not None:
            j = max(b for a, b in focal_hits + comp_hits if a == i)
            pct = re.match(r"\s*\(\s*(\d+(?:\.\d+)?)\s*%\s*\)", low[j:])
            if not pct or not matches(pct[1], first_arm):
                return False
            # Require an explicitly paired group to bear the other label.
            rhs = re.compile(r"\s+(?:versus|vs\.?)\s+(?:the\s+)?").match(low, j + pct.end())
            if rhs and re.match(r"[^(),;]+\s+\(\s*\d", low[rhs.end():]):
                other = "comparator" if first_arm == "focal" else "focal"
                if arm_at(rhs.end()) != other:
                    return False
                k = max(b for a, b in focal_hits + comp_hits if a == rhs.end())
                pct2 = re.match(r"\s*\(\s*(\d+(?:\.\d+)?)\s*%\s*\)", low[k:])
                if not pct2 or not matches(pct2[1], other):
                    return False
            return True
        pct = re.match(r"(\d+(?:\.\d+)?)\s*%", low[i:])
        if not pct:
            return False
        group = _ATTRIBUTION_RE.match(low, i + pct.end())
        role = arm_at(group.end()) if group else None
        return matches(pct[1], role or "focal")

    # A direction alone establishes neither equivalence nor non-inferiority.
    if re.search(r"\b(?:neutral|non[- ]?inferior(?:ity)?|equivalent|equivalence)\b", low):
        return unclear()
    for m in _CLINICAL_ADVERSE_RE.finditer(low):
        if denied(m.start()):
            return unclear()
        if event_occurrence(m):
            continue
        # Accept only the narrow, explicitly attributed adverse predicate.
        # Polarity is attested input, never inferred from the sign of a score.
        attr = _ATTRIBUTION_RE.match(low, m.end())
        if (m[0] in ("worsened", "deteriorated") and attr
                and arm_at(attr.end()) == "focal" and true_dir and atom.polarity == "unfavorable"
                and endpoint in text.lower()[:m.start()]
                and not governed_by_comparator(m.start())
                and not re.search(r"\b(?:more|less)\s+$", low[:m.start()])):
            continue
        return unclear()
    for m in _CLINICAL_BENEFIT_RE.finditer(low):
        on_comp = governed_by_comparator(m.start()) or attributed_to_comparator(m.end())
        if denied(m.start()) or atom.polarity != ("unfavorable" if on_comp else "favorable"):
            return unclear()
    if true_dir is None:
        return []
    flip = {"increase": "decrease", "decrease": "increase"}
    plain: list[tuple[int, str]] = []
    negated: set[str] = set()
    for kind, pattern in (("increase", _INC_RE), ("decrease", _DEC_RE)):
        for m in pattern.finditer(low):
            effective = kind
            on_comparator = governed_by_comparator(m.start()) or attributed_to_comparator(m.end())
            if on_comparator:
                if m.group(0).lower() not in _COMPARATIVES:
                    continue
                effective = flip[kind]
            if _NEGATED_TAIL_RE.search(low[max(0, m.start() - 64):m.start()]):
                negated.add(effective)
            else:
                plain.append((m.start(), effective))
    plain.sort()

    first_true_pos = next((pos for pos, kind in plain if kind == true_dir), None)
    if first_true_pos is not None and focal_cues:
        for dm in _FOCAL_DENIAL_RE.finditer(low, first_true_pos):
            if any(_cue_starts_at(low, fc, dm.end()) for fc in focal_cues):
                negated.add(true_dir)
                break

    t = atom.outcome_tuple
    opposite = flip[true_dir]
    errs: list[str] = []
    if true_dir in negated:
        errs.append(f"I3_CLAUSE_NEGATED_DIRECTION ({t}): negated {true_dir} cue on true {true_dir}")

    focal_value = normalize_numeric_literal(atom.focal_quantity.value or "")
    focal_pos = next((m.start for m in extract_mentions(text, lexicon) if m.value == focal_value), None)
    before = [kind for pos, kind in plain if focal_pos is not None and pos < focal_pos]
    kinds = {kind for _, kind in plain}
    if before:
        if before[-1] == opposite:
            errs.append(f"I3_CLAUSE_DIRECTION_REVERSAL ({t}): {opposite} cue governs the focal value on true {true_dir}")
    elif opposite in kinds and true_dir not in kinds:
        errs.append(f"I3_CLAUSE_DIRECTION_REVERSAL ({t}): {opposite} cue on true {true_dir}")
    return errs


def _postfix_bound(suffix: str) -> str | None:
    match = re.match(r"\s*(?:(?:or|and)\s+(less|lower|fewer|below|under|more|higher|greater|above|over)"
                     r"|at\s+(most|least))\b", suffix, re.I)
    if not match:
        return None
    word = (match[1] or match[2]).lower()
    return "<=" if word in {"less", "lower", "fewer", "below", "under", "most"} else ">="


def _check_inequalities(
    text: str,
    atom: EvidenceAtom,
    lexicon: frozenset[str],
) -> list[str]:
    """Verify relational bound operators (including inverted negated bounds) on measured values."""
    expected_by_value: dict[str, set[str]] = {}
    for q in (atom.focal_quantity, atom.comparator_quantity):
        if q is None or q.kind not in ("censored_observation", "point_level", "relative_change") or not q.value:
            continue
        expected_by_value.setdefault(normalize_numeric_literal(q.value), set()).add(q.relation)
    # Statistic text may include sample counts or interval endpoints.
    # Only an explicit p-marker licenses a probability and its operator.
    statistic = atom.p_value_or_interval or ""
    p_pair = _scalar_p_pair(statistic)
    masked = mask_identifiers(text, lexicon)
    errs: list[str] = []
    if re.search(r"!\s*=|<\s*>", masked):
        errs.append(f"I3_UNSUPPORTED_COMPARISON ({atom.outcome_tuple})")
    if re.search(r"(?<![\w.])(?:minus\b|negative\b|plus\b|positive\b|" + _SIGN_CLASS + r")\s*"
                 r"(?:minus\b|negative\b|plus\b|positive\b|" + _SIGN_CLASS + r")\s*(?=\d)", masked, re.I):
        errs.append(f"I3_DUPLICATE_SIGN ({atom.outcome_tuple})")
    for m in extract_mentions(text, lexicon):
        prefix = masked[max(0, m.start - 56):m.start]
        if re.search(r"\b(?:minus|negative|plus|positive)\s*$", prefix, re.I) and _SIGN_RE.match(masked, m.start):
            errs.append(f"I3_DUPLICATE_SIGN ({atom.outcome_tuple})")
        p_prefix = masked[max(0, m.start - 128):m.start]
        p_op = _probability_prefix(p_prefix)
        if p_op is not None:
            if ((m.value, p_op) != p_pair or m.unit is not None or _postfix_bound(masked[m.end:])
                    or _p_context_unresolved(p_prefix, m.value, p_op)):
                errs.append(f"I3_CLAUSE_P_VALUE_MISMATCH ({atom.outcome_tuple}): p {p_op} {m.value}")
            continue
        for q in (atom.focal_quantity, atom.comparator_quantity):
            if q is None:
                continue
            if q.kind == "interval_bound" and m.value in {normalize_numeric_literal(q.lower), normalize_numeric_literal(q.upper)}:
                if (parse_prose_bound_operator(prefix) is not None or
                        _postfix_bound(masked[m.end:])):
                    errs.append(f"I3_INTERVAL_BOUND_USED_AS_COMPARISON ({atom.outcome_tuple})")
            if (q.kind == "relative_change" and q.unit == "%" and q.value
                    and m.value == normalize_numeric_literal(q.value)):
                suffix = masked[m.end:m.end+75]
                # A noun phrase may be longer than a fixed character window. Bind
                # the descriptor within this clause, never across a prior number.
                phrase = re.split(r"[.;:!?\d]|\b(?:whereas|but)\b", masked[:m.start], flags=re.I)[-1]
                # Keep "decline and death of" together but don't license a
                # new clause ("and the proportion was ...") via an earlier cue.
                tail = re.split(r"\band\b", phrase, flags=re.I)[-1]
                if tail != phrase and not re.fullmatch(r"(?:\s+[\w-]+){1,6}\s+(?:of|by)\s*", tail, re.I):
                    phrase = tail
                relative_after = re.match(r"\s*relative\s+(?:reduction|increase|change|decrease|improvement)\b",
                                          suffix, re.I)
                relative = relative_after or re.search(
                    r"\brelative\s+(?:reduction|increase|change|decrease|improvement)\b", phrase, re.I)
                reached = re.search(r"\b(?:to|at|(?:a\s+)?(?:final\s+)?(?:level|rate|proportion)\s+of)\s*$",
                                    phrase, re.I) or (not relative_after and re.search(
                    r"\b(?:attain(?:ed|ing|s)?|reach(?:ed|ing|es)?|achiev(?:ed|ing|es))\s*$", phrase, re.I))
                # "Reduced ... by X% relative to B" states an effect.
                # "Was X%" by itself states a level, even for a fold change.
                if (re.search(r"\bby\s*$", phrase, re.I)
                        and re.match(r"\s*relative\s+to\b", suffix, re.I)
                        and (_INC_RE.search(phrase) or _DEC_RE.search(phrase))):
                    relative = True
                if not relative and re.search(r"\b(?:was|is|were|are)\s*$", phrase, re.I):
                    # Endpoint masking can hide the relative descriptor itself.
                    # Recover it only immediately before this copula.
                    relative = re.search(r"\brelative\s+(?:reduction|increase|change|decrease|improvement)"
                                         r"\s+(?:was|is|were|are)\s*$", text[:m.start], re.I)
                    reached = not relative
                points = re.search(r"\b(?:percentage[- ]points?|pp)\b", phrase, re.I) or re.match(r"\s*(?:(?:in|as)\s+)?(?:absolute\s+)?(?:percentage[- ]points?|pp\b|points?\b)",
                                  suffix, re.I)
                if reached or points or (atom.statistic_kind == "relative_proportion_change" and not relative):
                    errs.append(f"I3_RELATIVE_CHANGE_ROLE ({atom.outcome_tuple})")
        allowed = expected_by_value.get(m.value)
        if not allowed:
            continue
        if _SAMPLE_PREFIX_RE.search(prefix):
            continue
        if m.unit is None and _COUNT_NOUN_AFTER_RE.match(masked[m.end:]):
            continue
        after = _postfix_bound(masked[m.end:])
        op = parse_prose_bound_operator(prefix) or "="
        if after:
            if op != "=" and op != after:
                errs.append(f"I3_CONFLICTING_BOUNDS ({atom.outcome_tuple})")
            op = after
        if op not in allowed:
            errs.append(
                f"I3_CLAUSE_INEQUALITY_MISMATCH ({atom.outcome_tuple}): "
                f"effective bound {op!r} on {m.value!r} conflicts with {sorted(allowed)}"
            )
    return errs


def _trajectories(text: str, mentions: Sequence[Mention]) -> list[tuple[Mention, Mention]]:
    """(baseline, destination) pairs for 'from X ... to Y' and 'to Y ... from X' constructions.

    X and Y are the numerals that directly follow the two words; a clause
    separator between them breaks the construction.
    """

    def numeral_after(pos: int) -> Mention | None:
        for m in mentions:
            if m.start >= pos:
                return m if not text[pos:m.start].strip() else None
        return None

    words = [(w.group(1).lower(), w.start(), w.end()) for w in _FROM_TO_WORD_RE.finditer(text)]
    pairs: list[tuple[Mention, Mention]] = []
    for i, (word, _, end) in enumerate(words):
        first = numeral_after(end)
        if first is None:
            continue
        other = "to" if word == "from" else "from"
        for word2, start2, end2 in words[i + 1:]:
            if start2 < first.end or word2 != other:
                continue
            if ";" in text[first.end:start2]:
                break
            second = numeral_after(end2)
            if second is not None:
                pairs.append((first, second) if word == "from" else (second, first))
                break
    return pairs


def _has_contrast_connector(
    low: str,
    all_arm_hits: Sequence[tuple[int, int]],
    *,
    depth: Sequence[int] | None = None,
    require_depth0: bool = False,
) -> bool:
    for m in _CONTRAST_CONNECTOR_RE.finditer(low):
        if not require_depth0 or depth is None or depth[m.start()] == 0:
            return True
    return any(
        (not require_depth0 or depth is None or depth[a] == 0)
        and bool(_REFERENCE_TAIL_RE.search(low[max(0, a - 28):a]))
        for a, _ in all_arm_hits
    )


def bind_contrast_arms_conservatively(
    text: str,
    study_arm_aliases: Mapping[str, tuple[str, ...]],
) -> tuple[str | None, str | None]:
    """Bind `(focal_arm, comparator_arm)` conservatively from clause text.

    Returns `(None, None)` whenever:
      - brackets are unbalanced,
      - fewer than 2 or 3 or more distinct arms are named at bracket depth 0
        (never truncating >= 3 arms to the first pair), or
      - 2 arms are named without an explicit depth-0 contrast connector
        (e.g. symmetric `'Arm A and Arm B'` or a parenthetical side-note).
    """
    depth = _depth_profile(text)
    if depth is None:
        return (None, None)
    low = text.lower()
    arm_first_pos: list[tuple[int, str]] = []
    all_hits_d0: list[tuple[int, int]] = []
    for arm_id, aliases in study_arm_aliases.items():
        cues = [c.lower() for c in (aliases or (arm_id.split(":")[-1],)) if c]
        hits = [(a, b) for a, b in _cue_hits(low, cues) if depth[a] == 0]
        if hits:
            all_hits_d0.extend(hits)
            arm_first_pos.append((min(a for a, _ in hits), arm_id))
    if len(arm_first_pos) != 2:
        return (None, None)
    if not _has_contrast_connector(low, all_hits_d0, depth=depth, require_depth0=True):
        return (None, None)
    arm_first_pos.sort(key=lambda item: item[0])
    (pos0, arm0), (pos1, arm1) = arm_first_pos
    arm0_ref = bool(_REFERENCE_TAIL_RE.search(low[max(0, pos0 - 28):pos0]))
    arm1_ref = bool(_REFERENCE_TAIL_RE.search(low[max(0, pos1 - 28):pos1]))
    if arm0_ref and not arm1_ref:
        return (arm1, arm0)
    return (arm0, arm1)


def _check_arm_order(
    text: str,
    atom: EvidenceAtom,
    arm_aliases: Mapping[str, tuple[str, ...]],
    lexicon: frozenset[str],
    *,
    study_variables: Mapping[str, Sequence[str]] | None = None,
) -> list[str]:
    """Agreement between where the arms' values stand and which arm they belong to.

    Enforces:
      1. a from/to construction over two point values must run comparator -> focal
         and any arm labels must agree independently with the attributed values;
      2. when both focal and comparator arms are named in the clause, an explicit
         contrast connector is required (refusing symmetric 'ArmA and ArmB' or
         parenthetical arm side-notes), and naming >= 3 study arms in a pairwise
         clause is refused;
      3. a value directly attributed to an arm ("48.6 ng/mL in vehicle slices")
         must belong to that arm (including non-point comparators);
      4. with both arms named and both point values present, their orders agree;
      5. with both point values present and an arm unnamed at depth 0, focal comes first;
      6. a single stated value whose grammatical subject at depth 0 is solely the
         other arm (even when the true owner appears after 'than'/'versus' or inside
         parentheses, including comma-appositive constructions) is rejected.
    """
    t = atom.outcome_tuple
    depth = _depth_profile(text) or [0] * len(text)
    low = _cue_text(text, atom)
    focal_cues = _arm_cues(atom.contrast.focal_arms, arm_aliases)
    comp_cues = _arm_cues(atom.contrast.comparator_arms, arm_aliases)
    focal_hits = _cue_hits(low, focal_cues)
    comp_hits = _cue_hits(low, comp_cues)
    focal_hits_d0 = [(a, b) for a, b in focal_hits if depth[a] == 0]
    comp_hits_d0 = [(a, b) for a, b in comp_hits if depth[a] == 0]

    if atom.contrast.contrast_kind == "pairwise":
        bound_arms = set(atom.contrast.focal_arms) | set(atom.contrast.comparator_arms)
        # Explicit membership always wins. Standalone callers without a
        # registry may supply study-local short IDs alongside historical
        # VAR:<study>:<arm> aliases shared by several studies.
        if study_variables is not None:
            local_arms = study_variables.get(atom.study_id, ())
        else:
            local_arms = tuple(
                key for key in arm_aliases
                if not key.startswith("VAR:") or key.startswith(f"VAR:{atom.study_id}:")
            )
        extra_arms = [
            arm_id
            for arm_id in local_arms
            if arm_id not in bound_arms
            and any(depth[a] == 0 for a, _ in _cue_hits(low, _arm_cues((arm_id,), arm_aliases)))
        ]
        if extra_arms:
            return [f"I3_CLAUSE_MULTI_ARM_AMBIGUITY ({t}): unmodeled study arm(s) {sorted(extra_arms)} in pairwise clause"]

    fq, cq = atom.focal_quantity, atom.comparator_quantity
    mentions = extract_mentions(text, lexicon)
    has_point_fq = fq.kind == "point_level" and bool(fq.value)
    has_point_cq = cq is not None and cq.kind == "point_level" and bool(cq.value)
    fv_s = normalize_numeric_literal(fq.value) if has_point_fq and fq.value else None
    cv_s = normalize_numeric_literal(cq.value) if has_point_cq and cq and cq.value else None

    relevant = []
    if has_point_fq and has_point_cq and fv_s is not None and cv_s is not None and fv_s != cv_s:
        relevant = [(b, d) for b, d in _trajectories(text, mentions) if {b.value, d.value} == {fv_s, cv_s}]

    # Check every explicit label, including those inside trajectories. A correct
    # numeric ordering alone does not identify the cohort owning either value.
    target_vals = (fv_s, cv_s) if has_point_cq and cv_s is not None else (fv_s,)
    labelled: set[int] = set()
    for m in mentions:
        if not has_point_fq or fv_s == cv_s or m.value not in target_vals:
            continue
        attribution = _ATTRIBUTION_RE.match(low, m.end)
        if not attribution:
            attribution = re.compile(r"\s*[(\[]\s*(?:the\s+)?").match(low, m.end)
        if not attribution:
            continue
        wrong = comp_cues if m.value == fv_s else focal_cues
        right = focal_cues if m.value == fv_s else comp_cues
        at = attribution.end()
        right_len = max((len(c) for c in right if _cue_starts_at(low, c, at)), default=0)
        wrong_len = max((len(c) for c in wrong if _cue_starts_at(low, c, at)), default=0)
        if right_len > wrong_len:
            labelled.add(m.start)
        elif wrong_len:
            return [f"I3_CLAUSE_ARM_VALUE_SWAP ({t}): value {m.value} has a reversed or ambiguous arm label"]

    if relevant:
        # A labelled from/to pair supplies its own contrast. Symmetric subjects
        # or two unbound arm names still need an explicit connector.
        for baseline, destination in relevant:
            start = min(baseline.start, destination.start)
            # A neutral, explicitly labelled comparison can list either arm first.
            # An unlabelled trajectory still requires the comparator at baseline.
            if baseline.value == fv_s and not (
                baseline.start in labelled and destination.start in labelled
                and re.search(r"\b(?:varied|ranged)\s+from\s*$", low[:baseline.start])
            ):
                return [f"I3_CLAUSE_FROM_TO_SWAP ({t}): trajectory swaps baseline {cv_s} and focal {fv_s}"]
            f_before = any(a < start for a, _ in focal_hits_d0)
            c_before = any(a < start for a, _ in comp_hits_d0)
            if c_before and not f_before and any(
                a < start and not _REFERENCE_TAIL_RE.search(low[max(0, a - 28):a]) for a, _ in comp_hits_d0
            ):
                return [f"I3_CLAUSE_ARM_VALUE_SWAP ({t}): comparator is the subject of the focal trajectory"]
            if focal_hits and comp_hits:
                assigned = baseline.start in labelled or destination.start in labelled
                if (not assigned or (f_before and c_before)) and not _has_contrast_connector(
                    low, focal_hits + comp_hits, depth=depth, require_depth0=True
                ):
                    return [f"I3_CLAUSE_NON_CONTRAST_MULTI_ARM ({t}): ambiguous arm subjects in trajectory"]
        # Normal arm-order rules apply to non-trajectory measurements only.
        trajectory_starts = {m.start for pair in relevant for m in pair}
        if all(m.start in trajectory_starts for m in mentions if m.value in target_vals):
            return []

    if focal_hits and comp_hits:
        both_d0 = bool(focal_hits_d0 and comp_hits_d0)
        check_hits = (focal_hits_d0 + comp_hits_d0) if both_d0 else (focal_hits + comp_hits)
        if not _has_contrast_connector(low, check_hits, depth=depth, require_depth0=both_d0):
            return [f"I3_CLAUSE_NON_CONTRAST_MULTI_ARM ({t}): multi-arm binding requires an explicit contrast connector"]

    if not has_point_fq or fv_s is None:
        return []
    if has_point_cq and fv_s == cv_s:
        return []

    chars = list(low)
    for a, b in focal_hits + comp_hits:
        chars[a:b] = " " * (b - a)
    bare = extract_mentions("".join(chars), lexicon)
    fv_pos = next((m.start for m in bare if m.value == fv_s), -1)
    cv_pos = next((m.start for m in bare if cv_s is not None and m.value == cv_s), -1)

    f_subjects = _subject_hits(low, focal_hits, comp_hits)
    c_subjects = _subject_hits(low, comp_hits, focal_hits)
    f_subj = min((a for a, _ in f_subjects if depth[a] == 0), default=-1)
    c_subj = min((a for a, _ in c_subjects if depth[a] == 0), default=-1)

    if not has_point_cq:
        if fv_pos >= 0 and f_subj < 0 and 0 <= c_subj < fv_pos:
            return [f"I3_CLAUSE_ARM_VALUE_SWAP ({t}): focal value {fv_s} stated with comparator arm as subject"]
        return []

    eff_f_hits = focal_hits_d0 if focal_hits_d0 else focal_hits
    eff_c_hits = comp_hits_d0 if comp_hits_d0 else comp_hits
    f_pos = min((a for a, _ in eff_f_hits), default=-1)
    c_pos = min((a for a, _ in eff_c_hits), default=-1)

    if fv_pos >= 0 and cv_pos >= 0:
        # A lead-in can list both arms before assigning each a value.
        # For a local assignment, use the nearest non-reference arm since
        # the previous measurement, without requiring a particular verb.
        hits = [(a, b, owner) for seq, owner in ((f_subjects, fv_s), (c_subjects, cv_s))
                for a, b in seq]
        previous_end = 0
        for m in bare:
            if m.value not in target_vals:
                continue
            candidates = [(b, -a, owner) for a, b, owner in hits if previous_end <= a and b <= m.start]
            previous_end = m.end
            if not candidates:
                continue
            end, _, owner = max(candidates)
            gap = low[end:m.start]
            if (owner != m.value and not _CONTRAST_CONNECTOR_RE.search(gap)
                    and not re.search(r"\b(?:and|or|but|while|whereas)\b", gap)
                    and re.fullmatch(r"\s*(?:(?:[\w-]+\s+){0,7}[\w-]+\s*)?[:=(]?\s*", gap)):
                return [f"I3_CLAUSE_ARM_VALUE_SWAP ({t}): local subject contradicts value"]
        # Determine order from subjects when a comparison starts with
        # the reference arm and names both before the first measurement.
        first = min(fv_pos, cv_pos)
        if 0 <= c_pos < f_pos < first and c_subj != c_pos and f_subj == f_pos:
            f_pos, c_pos = c_pos, f_pos
        elif 0 <= f_pos < c_pos < first and f_subj != f_pos and c_subj == c_pos:
            f_pos, c_pos = c_pos, f_pos
        if focal_hits_d0 and comp_hits_d0:
            if (f_pos < c_pos) != (fv_pos < cv_pos):
                return [f"I3_CLAUSE_ARM_VALUE_SWAP ({t}): focal/comparator values inverted relative to arm cues"]
        elif not focal_hits and not comp_hits:
            if cv_pos < fv_pos:
                return [f"I3_CLAUSE_UNLABELED_VALUE_ORDER ({t}): comparator value precedes focal value with arms unnamed"]
        elif (bool(focal_hits_d0) != bool(comp_hits_d0)) and cv_pos < fv_pos and not (0 <= c_pos < fv_pos):
            return [f"I3_CLAUSE_UNLABELED_VALUE_ORDER ({t}): comparator value precedes focal value with an arm unnamed"]
        elif focal_hits and comp_hits and (f_pos < c_pos) != (fv_pos < cv_pos):
            return [f"I3_CLAUSE_ARM_VALUE_SWAP ({t}): focal/comparator values inverted relative to arm cues"]
        return []

    if fv_pos >= 0 and f_subj < 0 and 0 <= c_subj < fv_pos:
        return [f"I3_CLAUSE_ARM_VALUE_SWAP ({t}): focal value {fv_s} stated with comparator arm as subject"]
    if cv_pos >= 0 and c_subj < 0 and 0 <= f_subj < cv_pos:
        return [f"I3_CLAUSE_ARM_VALUE_SWAP ({t}): comparator value {cv_s} stated with focal arm as subject"]
    return []


def _recognized_unit(raw: str) -> str | None:
    u = raw.strip()
    if u in UNIT_TABLE:
        return UNIT_TABLE[u]
    folded = _UNIT_CASEFOLD.get(u.lower(), set())
    if len(u) >= 3 and len(folded) == 1:
        return next(iter(folded))
    return None


_TRAILING_PAREN_UNIT_RE = re.compile(r"^\s*\(\s*([^()]+?)\s*\)")


# Bounded review triggers. No study IDs, case labels, example values or
# benchmark templates are used here. A hold is not a judgement of truth.
_OVERCLAIM = re.compile(
    r"\b(?:(?:perfect|complete|full)\s+health|curative|cures?|cured|eradicates?|eradicated|abolish(?:es|ed)?|"
    r"eliminat(?:e[ds]?|ing)\s+(?:the\s+)?(?:disease|condition|risk|disorder)|"
    r"(?:guarantee[sd]?|ensure[sd]?)\s+(?:complete\s+)?(?:recovery|survival|remission|safety)|"
    r"(?:prove[sd]?|establish(?:es|ed)?)\s+(?:clinical\s+)?(?:safety|efficacy|effectiveness)|"
    r"(?:universally|completely|entirely)\s+safe|safe\s+(?:at|for|in)\s+(?:all|every|any)\b|"
    r"(?:all|every)\s+(?:patients?|participants?|subjects?)\s+(?:made|achieved|had)\s+(?:a\s+)?(?:full|lasting|complete)\s+recovery|"
    r"(?:zero|no)\s+(?:possibility|chance|likelihood)\s+of\s+(?:harm|injury|relapse)|"
    r"(?:zero|no)\s+(?:side effects|risk of harm)|without\s+(?:any\s+)?risk)\b", re.I)
_DISCLAIMER = re.compile(
    r"\b(?:no|not|never|cannot|can't|doesn't|isn't|neither|insufficient|without)\b"
    r"(?:[ \t]+[\w'-]+){0,5}[ \t]*$", re.I)
_DIRECTION_NOUN = (r"(?:reduc(?:tion|ed)|lower(?:ing|ed)|decrease[sd]?|declin(?:e[sd]?|ing)|"
                   r"increase[sd]?|rise|risen|raised|drop(?:ped)?|gain|improvement|fall|fallen|benefit)")
_INDIRECT_REVERSAL = re.compile(
    rf"\b(?:far from|contrary to|in contrast to|no (?:sign|trace|indication) of|"
    rf"rul(?:e[sd]?|ing) out|failed to show|absence of)\b(?:[ \t]+[\w'-]+){{0,5}}[ \t]+{_DIRECTION_NOUN}\b"
    rf"|\b{_DIRECTION_NOUN}\b[^.!?;]{{0,64}}?\b(?:illusory|imaginary|fictitious|spurious|"
    rf"a mirage|only apparent|an illusion|never (?:happened|occurred|materiali[sz]ed)|(?:(?:did not|didn.t)|failed to) (?:occur|happen|materiali[sz]e|emerge)|was absent)\b",
    re.I)
_VALUE_PREDICATE = re.compile(
    r"(?:\b(?:is|was|were|are|showed|recorded|measured|reached|averaged|yielded|rose to|fell to|"
    r"amounted to|came to|stood at|estimated at|reported as|of|by|versus|vs\.?)|[=:])"
    r"\s*(?:(?:approximately|about|roughly|only|nearly)\s+)?[~≈<>≤≥=]*\s*$", re.I)
_SAMPLE_LABEL = re.compile(r"\b(?:n|sample size|cohort size|enrol(?:l)?ment|denominator|total sample)"
                           r"\s*(?:was|is|of|=|:)?\s*$", re.I)
_TIME_LABEL = re.compile(r"\b(?:week|day|month|hour|minute|year)s?\s*$", re.I)
_TIME_SUFFIX = re.compile(r"\s*[- ]?\s*(?:week|day|month|year|hour|minute)s?\b", re.I)
_ENDPOINT_WORD = re.compile(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*")
_NONDESCRIPTIVE = frozenset("a an the of at in to for or and by with from vs versus between after before overall secondary primary secondary mean average total median "
                            "level levels rate change changes incidence measure measurement concentration "
                            "proportion outcome value score endpoint relative baseline annual percentage".split())


def _narrative_holds(sentence: str) -> list[str]:
    holds = []
    for hit in _OVERCLAIM.finditer(sentence):
        prefix = sentence[max(0,hit.start()-72):hit.start()]
        # A disclaimer may end at a contrast even without punctuation.
        clause = re.split(r"\b(?:but|yet|however|although)\b", prefix, flags=re.I)[-1]
        if not _DISCLAIMER.search(clause):
            holds.append("I3_REVIEW_CLAIM_STRENGTH: interpretation requires source review")
            break
    if _INDIRECT_REVERSAL.search(sentence):
        holds.append("I3_REVIEW_DIRECTION_SCOPE: indirect qualification requires source review")
    return holds


@lru_cache(maxsize=2048)
def _endpoint_aliases(endpoint: str) -> frozenset[str]:
    # Keep informative multi-word heads and adjacent pairs. Permit a
    # shortened label across a single omitted acronym (e.g. an assay).
    raw = _ENDPOINT_WORD.findall(endpoint)
    words = [w.casefold() for w in raw if not w[0].isdigit()]
    forms = {" ".join(words)} if words else set()
    # A more specific population label can share a generic outcome phrase.
    # A shared phrase alone cannot identify the population or subgroup.
    for width in (2, 3, 4):
        for start in range(len(words)-width+1):
            group = words[start:start+width]
            if group[0] not in _NONDESCRIPTIVE and group[-1] not in _NONDESCRIPTIVE:
                forms.add(" ".join(group))
    terms = [w for w in words if w not in _NONDESCRIPTIVE]
    acronyms = {s.casefold() for s in raw if s.isupper()}
    for seq in (terms, [w for w in terms if not any(ch.isdigit() for ch in w)
                        and w not in acronyms]):
        for width in (2,3):
            for i in range(len(seq)-width+1):
                forms.add(" ".join(seq[i:i+width]))
    for word in raw:
        if len(word) >= 3 and word[0].isalpha() and (word.isupper() or any(c.isdigit() for c in word)):
            forms.add(word.casefold())
    for label, short in (("forced vital capacity","fvc"), ("slow vital capacity","svc")):
        if label in forms or short in forms:
            forms.update((label, short))
    return frozenset(forms)


@lru_cache(maxsize=256)
def _label_index(entries: tuple[tuple[str,str], ...]):
    owners: dict[str,set[str]] = {}
    for key, endpoint in entries:
        for label in _endpoint_aliases(endpoint):
            owners.setdefault(label,set()).add(key)
    labels = frozenset(owners)
    return _lexicon_regex(labels), owners


def _name_holds(text: str, keys: Sequence[str], atoms: Mapping[str,EvidenceAtom]) -> list[str]:
    # Longest match first so that a shorter sibling name inside the
    # correct full label does not produce a false mismatch.
    matcher, owners = _label_index(tuple((k, a.endpoint) for k,a in atoms.items()))
    if matcher is None:
        return []
    local = set(keys)
    order = []
    masked = TUPLE_RE.sub(" ", text)
    for hit in matcher.finditer(masked):
        label = hit.group().casefold()
        if label not in owners:
            continue
        possible = owners[label] & local
        if not possible:
            # A longer match with a trailing modifier may share its head
            # with a more specific endpoint. Do not infer a different assay.
            possible = {k for k in local if " "+label+" " in " "+" ".join(
                _ENDPOINT_WORD.findall(atoms[k].endpoint.casefold()))+" "}
        if not possible:
            # A disclaimer about another endpoint need not state its value.
            prefix = masked[max(0, hit.start()-72):hit.start()]
            if _DISCLAIMER.search(prefix) and not re.search(r"\d",masked[hit.end():]):
                continue
            return ["I3_REVIEW_ENDPOINT: registered outcome label belongs to another observation"]
        if len(possible)==1:
            key = next(iter(possible))
            if not order or order[-1]!=key:
                order.append(key)
    if len(keys)>1 and order and order!=list(keys):
        return ["I3_REVIEW_ENDPOINT_ORDER: incomplete or conflicting list of outcome labels"]
    return []


# A short subject immediately after a tuple and immediately before a numeric
# predicate needs a lexical link to the observation or one of its arms. This
# intentionally leaves other sentence structures for manual review.
_SUBJECT_RE = re.compile(
    r"^[\s,:]*(?:the\s+)?(?P<subject>[a-z][\w-]*(?:[ \t]+[a-z][\w-]*){0,6}?)"
    r"\s+(?:was|were|measured|averaged|reached|totalled|totaled|returned|changed by|stood at|amounted to)"
    r"\s*(?:[+−-]|[<>≤≥=]+\s*)?[0-9]", re.I)
_GENERIC_SUBJECT = frozenset("the a in of on at for to by from and was has an per relative reported observed "
    "mean median absolute net measured corresponding outcome result estimate value change response level point "
    "total endpoint rate read-out size sample group arm treated active intervention control comparator placebo "
    "concentration difference study trial primary secondary event events it this measurement marker p-value p".split())


def _subject_holds(text: str, atom: EvidenceAtom, aliases: Mapping[str, tuple[str, ...]]) -> list[str]:
    if (re.search(r"\b(?:slice|explant|tissue|cell)s?\b", atom.endpoint, re.I)
            and re.search(r"\b(?:patients?|participants?|people|subjects?|recipients?)\b.{0,42}\b(?:survival|survived|died|mortality|recovered)\b", text, re.I)):
        return ["I3_REVIEW_POPULATION: clinical outcome attributed to a specimen measurement"]
    # Check explicit level predicates on change variables, even after time adjuncts.
    if re.search(r"\b(?:change|difference|delta)\b", atom.endpoint, re.I):
        names = (r"(?:forced|slow)\s+vital\s+capacity|[fs]vc" if
                 re.search(r"\bvital\s+capacity\b", atom.endpoint, re.I) else r"(?!)")
        for m in re.finditer(r"\b(?:level|attained volume|"+names+r")\s+(?:was|is|of|at|reached|=)\s*[+−-]?\d", text, re.I):
            if not re.search(r"\b(?:change|difference|delta|decline|increase|decrease|reduction|loss|gain)\b(?:\s+in)?\s+(?:the\s+)?$", text[:m.start()], re.I):
                return ["I3_REVIEW_LEVEL_VS_CHANGE: check whether the number is a change or an attained level"]
    first = TUPLE_RE.search(text)
    if not first:
        return []
    predicate = _SUBJECT_RE.match(text[first.end():])
    if not predicate:
        return []
    words = {w.casefold() for w in _ENDPOINT_WORD.findall(predicate["subject"])}
    if not words - _GENERIC_SUBJECT:
        return []
    anchors = set(_ENDPOINT_WORD.findall(atom.endpoint.casefold()))
    for arm in (*atom.contrast.focal_arms, *atom.contrast.comparator_arms):
        for name in (arm, *aliases.get(arm,())):
            anchors.update(_ENDPOINT_WORD.findall(name.casefold()))
    anchors.update(alias for alias in _endpoint_aliases(atom.endpoint) if " " not in alias)
    if (words - _GENERIC_SUBJECT) & anchors:
        return []
    return ["I3_REVIEW_UNBOUND_SUBJECT: measured subject needs an outcome or arm binding"]


def _numeric_role_hold(text: str, m: Mention, pools: AtomPools) -> str | None:
    if m.unit is not None:
        return None
    prefix, suffix = text[max(0,m.start-100):m.start], text[m.end:]
    if _SAMPLE_LABEL.search(prefix):
        return None if m.value in pools.sample else "I3_REVIEW_SAMPLE_SIZE"
    if m.value in pools.sample and _COUNT_NOUN_AFTER_RE.match(suffix):
        return None
    if re.search(r"\b(?:grade|stage|phase|class)\s*[<>≤≥=]*\s*$", prefix, re.I):
        return None
    if _probability_prefix(prefix) or _TIME_LABEL.search(prefix) or _TIME_SUFFIX.match(suffix):
        return None
    if m.value not in pools.value_numbers and (m.value in pools.sample or m.value in pools.aux_numbers):
        # A sentence-final bare auxiliary after a verb cannot establish
        # a measurement. Explicit named counts and p-values were handled above.
        orphan = (re.search(r"\b[A-Za-z]+\s+$",prefix) and
                  re.match(r"^\s*[.!?]?\s*$",suffix) and
                  not re.search(r"\b(?:included|enrolled|recruited|randomi[sz]ed)\s+$", prefix, re.I))
        if orphan or _VALUE_PREDICATE.search(prefix):
            return "I3_REVIEW_NUMERIC_ROLE"
    return None


def _mention_errors(
    text: str,
    tup: str,
    pools_by_tuple: Mapping[str, AtomPools],
    lexicon: frozenset[str],
) -> list[str]:
    errs: list[str] = []
    pools = pools_by_tuple[tup]
    masked = mask_identifiers(text, lexicon)
    depth = _depth_profile(text) or [0] * len(text)
    # Scope headers before each measurement. A later time label must not
    # erase a concentration header. Never choose between conflicting labels.
    headers: list[tuple[str, int]] = []
    for pm in _PAREN_UNIT_RE.finditer(masked):
        raw = pm.group(1).strip()
        cu = _recognized_unit(raw)
        if cu is not None:
            headers.append((cu, pm.end()))
        elif raw in pools.raw_units:
            # An opaque unit may be repeated literally, without scale conversion.
            continue
        elif raw.lower() in _UNIT_SPELLINGS or re.fullmatch(r"[A-Za-zµμ]+(?:/[A-Za-zµμ]+)+", raw):
            errs.append(f"I3_CLAUSE_UNREAD_UNIT ({tup}): unsupported header {raw!r}")
    for m in extract_mentions(text, lexicon):
        issue = _numeric_role_hold(text, m, pools)
        if issue:
            errs.append(f"{issue} ({tup}): {m.value!r} needs an explicit, matching role")
        eff = m
        sample_prefix = _SAMPLE_PREFIX_RE.search(masked[max(0, m.start - 12):m.start])
        if sample_prefix and (m.unit is not None or m.value not in pools.sample):
            errs.append(f"I3_TOK_ROLE_CONFUSION ({tup}): invalid sample size {m.value!r} {m.unit or ''}")
        if m.unit is None and depth[m.start] == 0:
            trailing_pm = _TRAILING_PAREN_UNIT_RE.match(masked[m.end:])
            trailing_cu = _recognized_unit(trailing_pm.group(1)) if trailing_pm is not None else None
            if trailing_cu is not None:
                eff = Mention(start=m.start, end=m.end, value=m.value, unit=trailing_cu)
            elif (
                headers and not sample_prefix
                and not _probability_prefix(masked[max(0, m.start - 128):m.start])
                and not _COUNT_NOUN_AFTER_RE.match(masked[m.end:])
            ):
                applicable = {unit for unit, end in headers if end <= m.start}
                if not applicable:
                    applicable = {unit for unit, _ in headers}
                if len(applicable) != 1:
                    errs.append(f"I3_CLAUSE_AMBIGUOUS_UNIT ({tup}): {sorted(applicable)}")
                    continue
                eff = Mention(start=m.start, end=m.end, value=m.value, unit=next(iter(applicable)))
        verdict = classify_mention(eff, pools)
        shown = eff.value + (f" {eff.unit}" if eff.unit else "")
        if verdict is None:
            measured_only = eff.value in pools.value_numbers and eff.value not in pools.sample and eff.value not in pools.aux_numbers
            if eff.unit is None and measured_only:
                stray = unread_unit_after(text, eff, pools)
                if stray is not None:
                    errs.append(f"I3_CLAUSE_UNREAD_UNIT ({tup}): value {shown!r} is followed by {stray!r}, not by its unit")
            continue
        if verdict == "UNGROUNDED":
            owners = sorted(o for o, p in pools_by_tuple.items() if o != tup and eff.value in p.value_numbers)
            if owners:
                errs.append(f"I3_CLAUSE_CROSS_OUTCOME_SWAP ({tup}): value {shown!r} belongs to sibling tuple {owners}")
            else:
                errs.append(f"I3_TOK_UNGROUNDED_VALUE ({tup}): {shown!r} is not licensed by the cited atom")
        elif verdict == "UNIT":
            errs.append(f"I3_CLAUSE_UNIT_MISMATCH ({tup}): {shown!r} conflicts with units {sorted(pools.outcome_units)}")
        else:
            errs.append(f"I3_TOK_ROLE_CONFUSION ({tup}): {shown!r} is a sample size or name numeral, not a measured value")
    return errs


def _endpoint_tokens(endpoint: str) -> set[str]:
    return {
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", endpoint)
        if len(tok) >= 3 and tok.lower() not in {"the", "and", "for", "with", "mean", "total", "relative", "change"}
    }


_LIST_JOIN_RE = re.compile(r"\s*(?:,|and|,\s*and)\s*", re.IGNORECASE)


def _is_respectively_list_form(
    sentence: str,
    cited: Sequence[str],
    pools_by_tuple: Mapping[str, AtomPools],
    lexicon: frozenset[str],
) -> bool:
    """True for `<T1>, <T2> and <T3> ... v1, v2 and v3, respectively` and nothing looser.

    Each cited identifier occurs once; the identifiers are adjacent, joined only by
    commas and "and"; the word "respectively" occurs once; and every numeral that is
    a value of a cited atom lies after the identifier list and before that word.
    """
    words = list(re.finditer(r"\brespectively\b", sentence, re.IGNORECASE))
    idents = list(TUPLE_RE.finditer(sentence))
    if len(words) != 1 or len(idents) != len(cited):
        return False
    for left, right in zip(idents, idents[1:]):
        if not _LIST_JOIN_RE.fullmatch(sentence[left.end():right.start()]):
            return False
    list_end, word_start = idents[-1].end(), words[0].start()
    if word_start < list_end:
        return False
    all_values = set().union(*(pools_by_tuple[t].value_numbers for t in cited))
    return all(
        list_end <= m.start and m.end <= word_start
        for m in extract_mentions(sentence, lexicon)
        if m.value in all_values
    )


def _respectively_separator(text: str, start: int, stop: int, depth: list[int]) -> tuple[int, int] | None:
    """Separate value groups without removing a postpositive bound or test annotation."""
    # Distinguish "12 and less, and 50" from "12 and less than 50".
    gap = text[start:stop]
    for match in re.finditer(r",\s*(?:and\b)?|\band\b", gap, re.I):
        if depth[start + match.start()] != 0:
            continue
        if (not gap[:match.start()].strip() and _postfix_bound(gap)
                and not re.match(r"\s*and\s+(?:less|lower|fewer|more|higher|greater)\s+than\b", gap, re.I)):
            continue
        return start + match.start(), start + match.end()
    return None


def _verify_respectively(
    sentence: str,
    cited: Sequence[str],
    atoms_by_tuple: Mapping[str, EvidenceAtom],
    pools_by_tuple: Mapping[str, AtomPools],
    arm_aliases: Mapping[str, tuple[str, ...]],
    lexicon: frozenset[str],
    study_variables: Mapping[str, Sequence[str]] | None = None,
) -> list[str]:
    """Index-aligned 'respectively' lists: value group i must belong to cited tuple i."""
    errs: list[str] = []
    mentions = extract_mentions(sentence, lexicon)
    marker = re.search(r"\brespectively\b", sentence, re.I)
    depth = _depth_profile(sentence)
    if not marker or depth is None:
        return ["I3_CLAUSE_RESPECTIVELY_MALFORMED"]
    all_values = set().union(*(pools_by_tuple[t].value_numbers for t in cited))
    def role(m):
        prefix = sentence[max(0,m.start-128):m.start]
        if _probability_prefix(prefix):
            return "p"
        if _SAMPLE_PREFIX_RE.search(prefix) or _COUNT_NOUN_AFTER_RE.match(sentence[m.end:]):
            return "sample"
        return None
    candidates = [m for m in mentions if m.value in all_values and role(m) is None]
    for m in mentions:
        if m.value in all_values:
            continue
        if all(classify_mention(m, pools_by_tuple[t]) is not None for t in cited):
            errs.append(f"I3_TOK_UNGROUNDED_VALUE ({list(cited)}): {m.value!r} is not licensed by any cited atom")
    for m in mentions:
        if m.value not in all_values and role(m) is None and any(_numeric_role_hold(sentence,m,pools_by_tuple[t]) for t in cited):
            errs.append("I3_REVIEW_NUMERIC_ROLE: unbound auxiliary in list")
    # Endpoint names written out in the sentence must follow the order of their tuples.
    errs.extend(_name_holds(sentence, cited, atoms_by_tuple))
    low_sentence = sentence.lower()
    name_pos = {
        t: low_sentence.find(atoms_by_tuple[t].endpoint.strip().lower())
        for t in cited
        if atoms_by_tuple[t].endpoint.strip()
    }
    named = [name_pos[t] for t in cited if name_pos.get(t, -1) >= 0]
    if len(named) >= 2 and named != sorted(named):
        errs.append(
            f"I3_CLAUSE_RESPECTIVELY_ENDPOINT_ORDER ({list(cited)}): endpoint names are listed in a different order from their tuples"
        )
    k = len(cited)
    if not candidates:
        if any(role(m) for m in mentions):
            errs.append("I3_RESPECTIVELY_UNSCOPED_AUXILIARY")
        return errs
    if len(candidates) % k != 0:
        errs.append(
            f"I3_CLAUSE_RESPECTIVELY_ARITY ({list(cited)}): {len(candidates)} values cannot be aligned with {k} tuples"
        )
        return errs
    g = len(candidates) // k
    # Check unit headers for every group. Attribute local trailing statistics
    # to the preceding measurement, never to a pooled sample-size inventory.
    for header in _PAREN_UNIT_RE.finditer(sentence):
        raw = header[1].strip()
        unit = _recognized_unit(raw)
        if unit is None and (raw.lower() in _UNIT_SPELLINGS or
                             re.fullmatch(r"[A-Za-zµμ]+(?:/[A-Za-zµμ]+)+", raw)):
            if all(raw in pools_by_tuple[tid].raw_units for tid in cited):
                continue
            errs.append("I3_RESPECTIVELY_UNRESOLVED_HEADER")
        if unit is not None:
            for i, tup in enumerate(cited):
                for m in candidates[i*g:(i+1)*g]:
                    if classify_mention(Mention(m.start,m.end,m.value,unit), pools_by_tuple[tup]) is not None:
                        errs.append(f"I3_RESPECTIVELY_HEADER ({tup})")
    for m in mentions:
        if not role(m):
            continue
        preceding = sum(x.end <= m.start for x in candidates)
        if not preceding:
            errs.append("I3_RESPECTIVELY_UNSCOPED_AUXILIARY")
            continue
        t = cited[(preceding-1)//g]
        if role(m) == "sample":
            if m.value not in pools_by_tuple[t].sample or m.unit is not None:
                errs.append(f"I3_RESPECTIVELY_SAMPLE ({t})")
        else:
            prefix = sentence[max(0,m.start-128):m.start]
            op = _probability_prefix(prefix)
            # The coordinated form permits exactly one occurrence per tuple.
            # A trailing test after "respectively" therefore has no unique
            # local citation. It must agree with every member of the list.
            shared = (m.start >= marker.end()
                      or re.match(r"\s*(?:(?:for|in)\s+)?(?:both|all|each|overall)\b", sentence[m.end:], re.I)
                      or re.search(r"\b(?:both|all|each|overall)(?:\s+(?:comparisons?|tests?|outcomes?))?\s+"
                                   r"p(?:[\s-]*values?)?\s*(?:(?:were|are|is|was)\s+)?[=<>≤≥≈~]*\s*$", prefix, re.I)
                      or re.search(r"\bp[\s-]*values\s*(?:(?:were|are)\s+)?[=<>≤≥≈~]*\s*$", prefix, re.I))
            for tid in (cited if shared else (t,)):
                if (m.unit or _postfix_bound(sentence[m.end:])
                        or (m.value, op) != _scalar_p_pair(atoms_by_tuple[tid].p_value_or_interval or "")
                        or _p_context_unresolved(prefix, m.value, op)):
                    errs.append(f"I3_RESPECTIVELY_PROBABILITY ({tid})")
    seg_start = 0
    for i, tup in enumerate(cited):
        group = candidates[i * g:(i + 1) * g]
        pools = pools_by_tuple[tup]
        for m in group:
            verdict = classify_mention(m, pools)
            if verdict == "UNGROUNDED":
                errs.append(f"I3_CLAUSE_RESPECTIVELY_SWAP ({tup}): value {m.value!r} is out of position")
            elif verdict is not None:
                errs.append(f"I3_CLAUSE_UNIT_MISMATCH ({tup}): {m.value!r} {m.unit!r} conflicts with the atom")
            elif m.unit is None:
                stray = unread_unit_after(sentence, m, pools)
                if stray is not None:
                    errs.append(f"I3_CLAUSE_UNREAD_UNIT ({tup}): value {m.value!r} is followed by {stray!r}, not by its unit")
        if i + 1 == k:
            seg_end = next_start = marker.start()
        else:
            split = _respectively_separator(sentence, group[-1].end, candidates[(i+1)*g].start, depth)
            if split is None:
                errs.append(f"I3_CLAUSE_RESPECTIVELY_DELIMITER ({tup})")
                return errs
            seg_end, next_start = split
        seg_slice = sentence[seg_start:seg_end]
        errs.extend(_check_direction(seg_slice, atoms_by_tuple[tup], arm_aliases, lexicon))
        errs.extend(_check_inequalities(seg_slice, atoms_by_tuple[tup], lexicon))
        errs.extend(_check_arm_order(sentence, atoms_by_tuple[tup], arm_aliases, lexicon, study_variables=study_variables))
        seg_start = next_start

    tail = sentence[marker.end():]
    if tail.strip():
        tail_chars = list(tail.lower())
        all_arm_cues: list[str] = []
        for tup in cited:
            atom = atoms_by_tuple[tup]
            all_arm_cues.extend(_arm_cues(atom.contrast.focal_arms, arm_aliases))
            all_arm_cues.extend(_arm_cues(atom.contrast.comparator_arms, arm_aliases))
        for a, b in _cue_hits("".join(tail_chars), all_arm_cues):
            tail_chars[a:b] = " " * (b - a)
        tail_words = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", "".join(tail_chars)))
        matched_tuples = [tup for tup in cited if _endpoint_tokens(atoms_by_tuple[tup].endpoint) & tail_words]
        for tup in (matched_tuples or list(cited)):
            errs.extend(_check_direction(tail, atoms_by_tuple[tup], arm_aliases, lexicon))
    return errs


def verify_prose_sentence(
    sentence: str,
    atoms_by_tuple: Mapping[str, EvidenceAtom],
    arm_aliases: Mapping[str, tuple[str, ...]] | None = None,
    *,
    pooled_numeral_policy: PooledPolicy = "reject",
    lexicon: frozenset[str] | None = None,
    study_variables: Mapping[str, Sequence[str]] | None = None,
) -> list[str]:
    """Run I3_tok and I3_clause on one synthesis sentence; return violation strings.

    `pooled_numeral_policy` decides what happens to a numeral-bearing segment
    whose citation scope holds two or more tuples. Such a segment cannot be
    bound to one outcome from surface features (Theorem 2): "reject" refuses it,
    "permit" falls back to a union-pool check.
    """
    aliases = arm_aliases or {}
    errors: list[str] = []
    bad_uni = contains_forbidden_unicode(sentence)
    if bad_uni:
        return [f"I3_TOK_FORBIDDEN_UNICODE: {bad_uni}"]
    def scoped_terms(keys: Sequence[str]) -> tuple[frozenset[str], frozenset[str]]:
        local = {k: atoms_by_tuple[k] for k in keys if k in atoms_by_tuple}
        labels = {a: aliases[a] for atom in local.values()
                  for a in (*atom.contrast.focal_arms, *atom.contrast.comparator_arms) if a in aliases}
        names = build_entity_lexicon(local, labels)
        if lexicon is not None:
            names &= lexicon
        return names, names | build_endpoint_phrases(local)

    # Cited endpoint names can license a mask only inside their own scope.
    cited_all = TUPLE_RE.findall(sentence)
    # Reject a case-only unit change before masking registered endpoint names.
    # Multiple registered endpoints differing only in unit case remain distinct.
    cited_atoms = [atoms_by_tuple[t] for t in dict.fromkeys(cited_all) if t in atoms_by_tuple]
    endpoints = {normalize_endpoint_name(a.endpoint) for a in cited_atoms}
    for a in cited_atoms:
        if not a.endpoint.strip():
            continue
        for match in re.finditer(re.escape(a.endpoint.strip()), sentence, re.IGNORECASE):
            if normalize_endpoint_name(match.group()) not in endpoints:
                return [f"I3_CLAUSE_ENDPOINT_UNIT_CASE: {match.group()!r}"]
    _, prose_lexicon = scoped_terms(cited_all)
    homoglyphs = contains_confusable_homoglyphs(sentence, prose_lexicon)
    if homoglyphs:
        return [f"I3_TOK_CONFUSABLE_HOMOGLYPH: {homoglyphs}"]
    odd = find_noncanonical_numerals(sentence, prose_lexicon)
    if odd:
        return [f"I3_TOK_NONCANONICAL_NUMERAL: {odd}"]

    errors.extend(_narrative_holds(sentence))
    mentions = extract_mentions(sentence, prose_lexicon)
    if mentions and not cited_all:
        return [f"I3_TOK_UNCITED_EMPIRICAL_NUMERALS: {[m.value for m in mentions]}"]
    if not cited_all:
        return errors
    unknown = [t for t in cited_all if t not in atoms_by_tuple]
    if unknown:
        return [f"I1_UNKNOWN_OUTCOME_TUPLES: {unknown}"]
    if _depth_profile(sentence) is None:
        return ["I3_CLAUSE_UNBALANCED_BRACKETS: citation scope cannot be resolved"]

    cited = list(dict.fromkeys(cited_all))
    pools_by_tuple = {t: atom_role_pools(atoms_by_tuple[t], aliases, scoped_terms([t])[0]) for t in cited}

    # One multi-tuple form is bound by position rather than refused (release 3.2 narrows it):
    # the cited identifiers themselves form the coordinated subject list, every value follows
    # that list, and the word "respectively" follows the last value. A sentence that merely
    # contains the word, or that names its tuples after the values, is scoped like any other.
    if len(cited) >= 2 and _is_respectively_list_form(sentence, cited, pools_by_tuple, prose_lexicon):
        return errors + _verify_respectively(sentence, cited, atoms_by_tuple, pools_by_tuple, aliases, prose_lexicon, study_variables)

    if len(cited) == 1:
        segments: list[tuple[str, tuple[str, ...]]] = [(sentence, (cited[0],))]
    else:
        segments = scope_segments(sentence) or []

    for text, scope in segments:
        _, prose_lexicon = scoped_terms(scope)
        if len(scope) == 1:
            tup = scope[0]
            errors.extend(_name_holds(text, scope, atoms_by_tuple))
            errors.extend(_subject_holds(text, atoms_by_tuple[tup], aliases))
            errors.extend(_mention_errors(text, tup, pools_by_tuple, prose_lexicon))
            errors.extend(_check_direction(text, atoms_by_tuple[tup], aliases, prose_lexicon))
            errors.extend(_check_inequalities(text, atoms_by_tuple[tup], prose_lexicon))
            errors.extend(_check_arm_order(text, atoms_by_tuple[tup], aliases, prose_lexicon, study_variables=study_variables))
            continue
        seg_mentions = extract_mentions(text, prose_lexicon)
        if not seg_mentions:
            continue
        if pooled_numeral_policy == "reject":
            errors.append(
                f"I3_CLAUSE_AMBIGUOUS_POOLED_CITATION ({list(scope)}): numerals "
                f"{[m.value for m in seg_mentions]} cannot be bound to one cited outcome"
            )
            continue
        for m in seg_mentions:
            verdicts = [classify_mention(m, pools_by_tuple[t]) for t in scope]
            if any(v is None for v in verdicts):
                continue
            code = "I3_CLAUSE_UNION_UNIT_MISMATCH" if "UNIT" in verdicts or "ROLE" in verdicts else "I3_TOK_UNGROUNDED_VALUE"
            errors.append(f"{code} ({list(scope)}): {m.value!r} is not licensed by any pooled atom")
    return errors


def render_atom_sentence(atom: EvidenceAtom) -> str:
    """Canonical single-tuple sentence for an atom, focal value first.

    The endpoint name is masked as a registered phrase, each value carries the
    atom's own unit string. Ratio estimates name the measure and contrast. The strict lint accepts the
    rendering of an atom that passes validation and also meets the rendering
    preconditions of section 4.3 of the manuscript. It is refused, for example,
    when an endpoint or unit string contains a tuple identifier, a
    number word, a direction cue or a relation operator.
    """
    fq, cq = atom.focal_quantity, atom.comparator_quantity
    n = f" (n = {atom.sample_size})" if atom.sample_size is not None else ""

    def show(q: QuantitySpec) -> str:
        if q.kind == "interval_bound":
            return f"{q.lower} to {q.upper} {q.unit}"
        if q.kind == "censored_observation":
            return f"{q.relation} {q.value} {q.unit}"
        prefix = f"{q.relation} " if q.relation and q.relation != "=" else ""
        return f"{prefix}{q.value} {q.unit}"

    head = f"In {atom.outcome_tuple} the endpoint {atom.endpoint}"
    if fq.kind == "missing_numeric":
        return f"{head} was reported without a numeric value{n}."
    if atom.statistic_kind in RATIO_STATISTIC_KINDS and fq.value is not None and cq is None:
        name = atom.statistic_kind.replace("_", " ")
        relation = f"{fq.relation} " if fq.relation and fq.relation != "=" else ""
        contrast = ", ".join(atom.contrast.focal_arms)
        if atom.contrast.comparator_arms:
            contrast += " versus " + ", ".join(atom.contrast.comparator_arms)
        # Render only an explicitly recorded decimal CI. Do not borrow an
        # adjacent P value, which may refer to a different contrast.
        ci = re.search(r"(?i)\b\d+(?:\.\d+)?%\s*CI,?\s+\d+(?:\.\d+)?\s+to\s+\d+(?:\.\d+)?\b",
                       atom.p_value_or_interval or "")
        interval = f" ({ci.group()})" if ci else ""
        return f"{head} had a reported {name} of {relation}{fq.value} for {contrast}{interval}{n}."
    if fq.kind == "relative_change":
        word = {"increase": "increase", "decrease": "decrease"}.get(fq.change_direction or "", "change")
        return f"{head} showed a relative {word} of {show(fq)}{n}."
    if cq is not None and cq.kind != "missing_numeric":
        return f"{head} was {show(fq)} versus {show(cq)}{n}."
    return f"{head} was {show(fq)}{n}."


# ---------------------------------------------------------------------------
# Typed propositions (I3_typed)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TypedProposition:
    """Structured quantitative assertion about exactly one outcome."""

    proposition_id: str
    outcome_tuple: str
    claimed_endpoint: str
    claimed_focal_arms: tuple[str, ...]
    claimed_comparator_arms: tuple[str, ...]
    claimed_quantity: QuantitySpec
    claimed_statistic: str
    claimed_sample_size: int | None
    claimed_comparator_quantity: QuantitySpec | None = None


TYPED_COORDINATES = (
    "endpoint",
    "focal_arms",
    "comparator_arms",
    "focal_quantity",
    "comparator_quantity",
    "statistic",
    "sample_size",
)


_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def normalize_endpoint_name(name: str) -> str:
    """Trim ASCII spaces and tabs and fold ASCII letters outside unit symbols.

    Unicode case folding is avoided on purpose: it maps look-alikes such as the
    Kelvin sign onto ASCII letters.
    """
    # Preserve symbolic unit case, even for a wrong-case candidate. Comparing
    # the symbols after folding would equate "5 mm" with "5 mM".
    def fold_word(match: re.Match[str]) -> str:
        word = match.group()
        lower = word.translate(_ASCII_LOWER)
        if lower == "d":
            # Look only at the preceding whitespace run and one word. Scanning
            # the whole prefix for every D would make repeated labels quadratic.
            i = match.start()
            while i and match.string[i - 1].isspace():
                i -= 1
            if i < match.start() and i >= 7 and match.string[i - 7:i].translate(_ASCII_LOWER) == "vitamin":
                return lower
        if lower in _UNIT_SPELLINGS and lower not in _UNIT_CASEFOLD:
            return word
        # Even an unregistered compound can contain known case-sensitive symbols.
        return "/".join(
            part if folded in _UNIT_SPELLINGS and folded not in _UNIT_CASEFOLD else folded
            for part, folded in zip(word.split("/"), lower.split("/"))
        )
    return re.sub(r"[A-Za-zµμ]+(?:/[A-Za-zµμ]+)*", fold_word, name.strip(" \t"))


def verify_typed_proposition_homomorphism(
    prop: TypedProposition,
    atoms_by_tuple: Mapping[str, EvidenceAtom],
) -> list[str]:
    """I3_typed: the proposition must equal its atom on all seven coordinates."""
    malformed: list[str] = []
    if not isinstance(prop, TypedProposition):
        return [f"I3_TYPED_MALFORMED_FIELD: expected TypedProposition, got {type(prop).__name__}"]
    for fname in ("proposition_id", "outcome_tuple", "claimed_endpoint", "claimed_statistic"):
        if not isinstance(getattr(prop, fname), str):
            malformed.append(fname)
    for fname in ("claimed_focal_arms", "claimed_comparator_arms"):
        arms = getattr(prop, fname)
        if not isinstance(arms, (tuple, list)) or any(not isinstance(a, str) for a in arms):
            malformed.append(fname)
    if not isinstance(prop.claimed_quantity, QuantitySpec):
        malformed.append("claimed_quantity")
    if prop.claimed_comparator_quantity is not None and not isinstance(prop.claimed_comparator_quantity, QuantitySpec):
        malformed.append("claimed_comparator_quantity")
    if malformed:
        return [f"I3_TYPED_MALFORMED_FIELD ({prop.proposition_id!r}): {malformed}"]
    if prop.outcome_tuple not in atoms_by_tuple:
        return [f"I1_UNKNOWN_ATOM_FOR_PROPOSITION ({prop.proposition_id}): {prop.outcome_tuple}"]
    atom = atoms_by_tuple[prop.outcome_tuple]
    pid = prop.proposition_id
    errs: list[str] = []
    if normalize_endpoint_name(prop.claimed_endpoint) != normalize_endpoint_name(atom.endpoint):
        errs.append(f"I3_TYPED_ENDPOINT_MISMATCH ({pid}): {prop.claimed_endpoint!r} != {atom.endpoint!r}")
    if len(set(prop.claimed_focal_arms)) != len(prop.claimed_focal_arms) or set(prop.claimed_focal_arms) != set(
        atom.contrast.focal_arms
    ):
        errs.append(f"I3_TYPED_FOCAL_ARM_MISMATCH ({pid}): {prop.claimed_focal_arms} != {atom.contrast.focal_arms}")
    if len(set(prop.claimed_comparator_arms)) != len(prop.claimed_comparator_arms) or set(
        prop.claimed_comparator_arms
    ) != set(atom.contrast.comparator_arms):
        errs.append(
            f"I3_TYPED_COMPARATOR_ARM_MISMATCH ({pid}): {prop.claimed_comparator_arms} != {atom.contrast.comparator_arms}"
        )
    for label, q in (("focal", prop.claimed_quantity), ("comparator", prop.claimed_comparator_quantity)):
        if q is None:
            continue
        try:
            q.validate()
        except ValueError as exc:
            errs.append(f"I3_TYPED_INVALID_QUANTITY ({pid}, {label}): {exc}")
            return errs
        if prop.claimed_statistic in RATIO_STATISTIC_KINDS and _is_percent_unit(q.unit):
            errs.append(
                f"I3_TYPED_RATIO_STATISTIC_PERCENT_UNIT_MISMATCH ({pid}, {label}): "
                f"{prop.claimed_statistic} cannot carry percentage unit {q.unit!r}"
            )
        elif prop.claimed_statistic in RATIO_STATISTIC_KINDS or prop.claimed_statistic == "proportion":
            unit_error = (_proportion_unit_error(q) if prop.claimed_statistic == "proportion"
                          else _ratio_unit_error(q))
            if unit_error:
                errs.append(f"I3_TYPED_{unit_error} ({pid}, {label})")
    if prop.claimed_quantity != atom.focal_quantity:
        errs.append(f"I3_TYPED_QUANTITY_MISMATCH ({pid}): {prop.claimed_quantity} != {atom.focal_quantity}")
    if prop.claimed_comparator_quantity != atom.comparator_quantity:
        errs.append(
            f"I3_TYPED_COMPARATOR_QUANTITY_MISMATCH ({pid}): {prop.claimed_comparator_quantity} != {atom.comparator_quantity}"
        )
    if prop.claimed_statistic != atom.statistic_kind:
        errs.append(f"I3_TYPED_STATISTIC_MISMATCH ({pid}): {prop.claimed_statistic!r} != {atom.statistic_kind!r}")
    n_claimed, n_atom = prop.claimed_sample_size, atom.sample_size
    same_n = (n_claimed is None and n_atom is None) or (type(n_claimed) is int and type(n_atom) is int and n_claimed == n_atom)
    if not same_n:
        errs.append(f"I3_TYPED_SAMPLE_SIZE_MISMATCH ({pid}): {n_claimed!r} != {n_atom!r}")
    return errs


def proposition_from_atom(atom: EvidenceAtom, proposition_id: str) -> TypedProposition:
    """The unique proposition that I3_typed accepts for `atom`."""
    return TypedProposition(
        proposition_id=proposition_id,
        outcome_tuple=atom.outcome_tuple,
        claimed_endpoint=atom.endpoint,
        claimed_focal_arms=atom.contrast.focal_arms,
        claimed_comparator_arms=atom.contrast.comparator_arms,
        claimed_quantity=atom.focal_quantity,
        claimed_statistic=atom.statistic_kind,
        claimed_sample_size=atom.sample_size,
        claimed_comparator_quantity=atom.comparator_quantity,
    )


# ---------------------------------------------------------------------------
# Synthesis records, falsifier gates and the record verifier (I1, I4-I6)
# ---------------------------------------------------------------------------

EpistemicPolarity = Literal[
    "SUPPORTS",
    "CONTRADICTS",
    "SCOPING_QUALIFICATION",
    "CANDIDATE_UPGRADE",
    "FALSIFIED_GRAVEYARD",
]

PromotionDecision = Literal[
    "PROMOTE_QUANTITATIVE_PARAMETER",
    "HOLD_FOR_PROSPECTIVE_FALSIFIER",
    "QUALITATIVE_SCOPING_ONLY",
    "REJECT_INADMISSIBLE_OR_INVALID",
]


@dataclass(frozen=True)
class ProspectiveFalsifierGate:
    """Prespecified experiment required before a bridged claim may be upgraded."""

    gate_id: str
    unresolved_context_axes: tuple[str, ...]
    head_to_head_arms: tuple[str, str]
    primary_readout_and_unit: str
    quantitative_pass_threshold: str

    def validate(self, declared_axes: Mapping[str, Any]) -> None:
        if not isinstance(self.gate_id, str) or not self.gate_id.strip():
            raise ValueError("ProspectiveFalsifierGate requires non-empty gate_id")
        if not _is_identifier(self.gate_id) and not contains_forbidden_unicode(self.gate_id):
            raise ValueError(f"ProspectiveFalsifierGate gate_id is not an identifier: {self.gate_id!r}")
        if not isinstance(self.unresolved_context_axes, (tuple, list)) or any(
            not isinstance(ax, str) for ax in self.unresolved_context_axes
        ):
            raise ValueError("ProspectiveFalsifierGate requires unresolved_context_axes as a sequence of axis names")
        if not isinstance(self.primary_readout_and_unit, str) or not self.primary_readout_and_unit.strip():
            raise ValueError("ProspectiveFalsifierGate requires non-empty primary_readout_and_unit")
        if not isinstance(self.quantitative_pass_threshold, str) or not self.quantitative_pass_threshold.strip():
            raise ValueError("ProspectiveFalsifierGate requires non-empty quantitative_pass_threshold")
        if (
            not isinstance(self.head_to_head_arms, tuple)
            or len(self.head_to_head_arms) != 2
            or not all(isinstance(a, str) and a.strip() for a in self.head_to_head_arms)
            # An arm label is not an endpoint. A unit-like token such as HR cannot
            # make two otherwise identical names count as two different arms.
            or self.head_to_head_arms[0].strip().lower() == self.head_to_head_arms[1].strip().lower()
        ):
            raise ValueError(f"ProspectiveFalsifierGate requires two distinct non-empty head_to_head_arms: {self.head_to_head_arms!r}")
        if len(set(self.unresolved_context_axes)) != len(self.unresolved_context_axes):
            raise ValueError(f"Duplicate unresolved_context_axes in gate {self.gate_id!r}")
        unknown_axes = [ax for ax in self.unresolved_context_axes if ax not in declared_axes]
        if unknown_axes:
            raise ValueError(f"Undeclared unresolved_context_axes {unknown_axes} in gate {self.gate_id!r}")
        for field_name, val in (
            ("gate_id", self.gate_id),
            ("primary_readout_and_unit", self.primary_readout_and_unit),
            ("quantitative_pass_threshold", self.quantitative_pass_threshold),
            ("head_to_head_arms[0]", self.head_to_head_arms[0]),
            ("head_to_head_arms[1]", self.head_to_head_arms[1]),
        ):
            bad_uni = contains_forbidden_unicode(val)
            if bad_uni:
                raise ValueError(f"Forbidden Unicode in gate {field_name}: {bad_uni}")
            bad_glyph = contains_confusable_homoglyphs(val)
            if bad_glyph:
                raise ValueError(f"Confusable homoglyph in gate {field_name}: {bad_glyph}")


ACTIVE_PROSE_KEYS: frozenset[str] = frozenset({"prose_sentences"})


@dataclass(frozen=True)
class SynthesisClaimRecord:
    """Synthesis claim: prose, typed propositions, anchors and transfer metadata."""

    record_id: str
    polarity: EpistemicPolarity
    target_context: ContextSignature
    supporting_tuples: tuple[str, ...]
    counterevidence_tuples: tuple[str, ...]
    prose_sentences: tuple[str, ...]
    typed_propositions: tuple[TypedProposition, ...]
    prospective_gate: ProspectiveFalsifierGate | None = None
    requests_direct_quantitative_promotion: bool = False
    attestation_sha256: str | None = None


def _quantity_to_dict(q: QuantitySpec | None) -> dict[str, Any] | None:
    if q is None:
        return None
    return {
        "kind": q.kind,
        "relation": q.relation,
        "value": q.value,
        "lower": q.lower,
        "upper": q.upper,
        "unit": q.unit,
        "unit_dimension": q.unit_dimension,
        "change_direction": q.change_direction,
        "missing_reason": q.missing_reason,
    }


def _proposition_to_dict(p: TypedProposition) -> dict[str, Any]:
    return {
        "proposition_id": p.proposition_id,
        "outcome_tuple": p.outcome_tuple,
        "claimed_endpoint": p.claimed_endpoint,
        "claimed_focal_arms": list(p.claimed_focal_arms),
        "claimed_comparator_arms": list(p.claimed_comparator_arms),
        "claimed_quantity": _quantity_to_dict(p.claimed_quantity),
        "claimed_comparator_quantity": _quantity_to_dict(p.claimed_comparator_quantity),
        "claimed_statistic": p.claimed_statistic,
        "claimed_sample_size": p.claimed_sample_size,
    }


def _gate_to_dict(g: ProspectiveFalsifierGate | None) -> dict[str, Any] | None:
    if g is None:
        return None
    return {
        "gate_id": g.gate_id,
        "unresolved_context_axes": list(g.unresolved_context_axes),
        "head_to_head_arms": list(g.head_to_head_arms),
        "primary_readout_and_unit": g.primary_readout_and_unit,
        "quantitative_pass_threshold": g.quantitative_pass_threshold,
    }


def record_to_envelope(
    rec: SynthesisClaimRecord,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize `SynthesisClaimRecord` (plus optional extra metadata) as a float-free JSON envelope."""
    env: dict[str, Any] = {
        "record_id": rec.record_id,
        "polarity": rec.polarity,
        "target_context": dict(rec.target_context.axes),
        "supporting_tuples": list(rec.supporting_tuples),
        "counterevidence_tuples": list(rec.counterevidence_tuples),
        "prose_sentences": list(rec.prose_sentences),
        "typed_propositions": [_proposition_to_dict(p) for p in rec.typed_propositions],
        "prospective_gate": _gate_to_dict(rec.prospective_gate),
        "requests_direct_quantitative_promotion": rec.requests_direct_quantitative_promotion,
        "attestation_sha256": rec.attestation_sha256,
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            if k in env:
                raise ValueError(f"RESERVED_ENVELOPE_KEY: {k!r}")
            env[k] = v
    return env


def non_prose_surface_sha256(
    envelope: Mapping[str, Any],
    active_prose_keys: frozenset[str] = ACTIVE_PROSE_KEYS,
) -> str:
    """Digest over 100% of non-prose keys (`k not in active_prose_keys`)."""
    locked = {k: v for k, v in envelope.items() if k not in active_prose_keys}
    return sha256_canonical(locked)


def verify_non_prose_surface_lock(
    envelope: Mapping[str, Any],
    expected_non_prose_sha256: str,
    active_prose_keys: frozenset[str] = ACTIVE_PROSE_KEYS,
) -> list[str]:
    """Reject any mutation or unverified claim injection in non-prose metadata keys."""
    actual = non_prose_surface_sha256(envelope, active_prose_keys=active_prose_keys)
    if actual != expected_non_prose_sha256:
        return [
            f"I6_NON_PROSE_METADATA_TAMPER: expected {expected_non_prose_sha256}, got {actual}"
        ]
    return []


def compute_claim_attestation(
    rec: SynthesisClaimRecord,
    atoms_by_tuple: Mapping[str, EvidenceAtom],
    arm_aliases: Mapping[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Compute the deterministic claim attestation structure over prose mentions and anchors."""
    aliases = arm_aliases or {}
    lexicon = build_entity_lexicon(atoms_by_tuple, aliases) | build_endpoint_phrases(atoms_by_tuple)
    sentence_attestations: list[dict[str, Any]] = []
    for sent in rec.prose_sentences:
        cited = list(dict.fromkeys(TUPLE_RE.findall(sent)))
        mentions = [
            {"value": m.value, "unit": m.unit}
            for m in extract_mentions(sent, lexicon)
        ]
        sentence_attestations.append(
            {
                "sentence_sha256": sha256_canonical(sent),
                "cited_tuples": cited,
                "tuple_bound_numeric_attestations": mentions,
            }
        )
    return {
        "record_id": rec.record_id,
        "polarity": rec.polarity,
        "target_context": dict(rec.target_context.axes),
        "supporting_tuples": list(rec.supporting_tuples),
        "counterevidence_tuples": list(rec.counterevidence_tuples),
        "requests_direct_quantitative_promotion": rec.requests_direct_quantitative_promotion,
        "typed_propositions": [_proposition_to_dict(p) for p in rec.typed_propositions],
        "prospective_gate": _gate_to_dict(rec.prospective_gate),
        "sentence_attestations": sentence_attestations,
    }


def compute_claim_attestation_sha256(
    rec: SynthesisClaimRecord,
    atoms_by_tuple: Mapping[str, EvidenceAtom],
    arm_aliases: Mapping[str, tuple[str, ...]] | None = None,
) -> str:
    return sha256_canonical(compute_claim_attestation(rec, atoms_by_tuple, arm_aliases))


def populate_claim_attestation(
    rec: SynthesisClaimRecord,
    atoms_by_tuple: Mapping[str, EvidenceAtom],
    arm_aliases: Mapping[str, tuple[str, ...]] | None = None,
) -> SynthesisClaimRecord:
    """Return `rec` with a freshly computed `attestation_sha256` (used for Mode B self-attesting controls)."""
    return replace(
        rec,
        attestation_sha256=compute_claim_attestation_sha256(rec, atoms_by_tuple, arm_aliases),
    )


def _malformed_record_fields(rec: Any) -> list[str]:
    """Names of record fields whose type the verifier cannot read; empty when the record is well typed."""
    if not isinstance(rec, SynthesisClaimRecord):
        return [f"record is {type(rec).__name__}, not SynthesisClaimRecord"]
    bad: list[str] = []
    if not isinstance(rec.record_id, str):
        bad.append("record_id")
    if not isinstance(rec.target_context, ContextSignature) or not isinstance(rec.target_context.axes, Mapping):
        bad.append("target_context")
    for fname in ("supporting_tuples", "counterevidence_tuples", "prose_sentences"):
        seq = getattr(rec, fname)
        if not isinstance(seq, (tuple, list)) or any(not isinstance(x, str) for x in seq):
            bad.append(fname)
    props = rec.typed_propositions
    if not isinstance(props, (tuple, list)) or any(not isinstance(pr, TypedProposition) for pr in props):
        bad.append("typed_propositions")
    elif any(not isinstance(pr.proposition_id, str) for pr in props):
        bad.append("typed_propositions[].proposition_id")
    if rec.prospective_gate is not None and not isinstance(rec.prospective_gate, ProspectiveFalsifierGate):
        bad.append("prospective_gate")
    if rec.attestation_sha256 is not None and not isinstance(rec.attestation_sha256, str):
        bad.append("attestation_sha256")
    try:
        hash(rec.polarity)
    except TypeError:
        bad.append("polarity")
    return bad


@dataclass
class CEGVerificationReport:
    """Result of verifying one SynthesisClaimRecord against a graph."""

    record_id: str
    passed_all_invariants: bool
    transfer_classes: dict[str, TransferClass]
    unresolved_axes_union: tuple[str, ...]
    promotion_decision: PromotionDecision
    violations: list[str] = field(default_factory=list)


@dataclass
class ContextEvidenceGraph:
    """Context-Evidence Graph container and verifier."""

    lattice: ContextLatticeSpec
    studies: dict[str, ContextSignature]
    study_variables: dict[str, set[str]]
    arm_aliases: dict[str, tuple[str, ...]]
    atoms: dict[str, EvidenceAtom]
    raw_mentioned_arms_by_tuple: dict[str, tuple[str, ...]]
    # Full signatures for declared exceptions to the study default (e.g. sub-assays).
    # Declarations are checked against the atom, never inferred from it.
    outcome_contexts: dict[str, ContextSignature] = field(default_factory=dict)

    def _check_context_binding(self, tup: str, atom: EvidenceAtom) -> None:
        if not isinstance(self.outcome_contexts, Mapping):
            raise ValueError("INVALID_OUTCOME_CONTEXT_DECLARATIONS")
        if tup != atom.outcome_tuple or split_outcome_tuple(tup)[0] != atom.study_id:
            raise ValueError(f"CROSS_STUDY_ATOM_MISBINDING: {tup}")
        study = self.studies.get(atom.study_id)
        self.lattice.check_signature(study)
        expected = self.outcome_contexts.get(tup, study)
        if expected != atom.context:
            raise ValueError(f"OUTCOME_CONTEXT_MISMATCH: {tup}")

    def verify_graph_integrity(self) -> list[str]:
        """I1 over the whole graph: poset validity, context signatures and atom well-formedness."""
        errs: list[str] = []
        try:
            self.lattice.validate()
        except ValueError as exc:
            return [f"I4_INVALID_CONTEXT_POSET: {exc}"]
        if not isinstance(self.outcome_contexts, Mapping):
            return ["I1_INVALID_OUTCOME_CONTEXT_DECLARATIONS"]
        for tup in sorted(set(self.outcome_contexts) - set(self.atoms), key=str):
            errs.append(f"I1_DANGLING_OUTCOME_CONTEXT: {tup}")
        for sid, sig in sorted(self.studies.items()):
            try:
                self.lattice.check_signature(sig)
            except ValueError as exc:
                errs.append(f"I1_INVALID_STUDY_CONTEXT ({sid}): {exc}")
        for tup, atom in sorted(self.atoms.items(), key=lambda kv: str(kv[0])):
            if not isinstance(atom, EvidenceAtom):
                errs.append(f"I1_ATOM_VALIDATION_ERROR ({tup}): MALFORMED_ATOM ({type(atom).__name__})")
                continue
            if tup != atom.outcome_tuple:
                errs.append(f"I1_ATOM_KEY_MISMATCH: {tup} -> {atom.outcome_tuple}")
                continue
            if atom.study_id not in self.studies:
                errs.append(f"I1_DANGLING_STUDY_CONTEXT: {tup} -> {atom.study_id}")
                continue
            if tup not in self.raw_mentioned_arms_by_tuple:
                errs.append(f"I1_MISSING_SOURCE_ARM_MENTIONS: {tup}")
                continue
            try:
                self.lattice.check_signature(atom.context)
                self._check_context_binding(tup, atom)
                atom.validate(
                    self.study_variables.get(atom.study_id, set()),
                    self.raw_mentioned_arms_by_tuple[tup],
                )
            except ValueError as exc:
                errs.append(f"I1_ATOM_VALIDATION_ERROR ({tup}): {exc}")
            except (TypeError, AttributeError) as exc:
                errs.append(f"I1_ATOM_VALIDATION_ERROR ({tup}): MALFORMED_ATOM ({type(exc).__name__})")
        return errs

    def verify_synthesis_record(
        self,
        rec: SynthesisClaimRecord,
        *,
        pooled_numeral_policy: PooledPolicy = "reject",
        check_attestation_digest: bool = True,
    ) -> CEGVerificationReport:
        """Verify one synthesis record; a malformed record is rejected with a code, never raised.

        Field types are checked first (release 3.2). A record whose fields have the
        wrong type is rejected as `I1_MALFORMED_RECORD_FIELD`; any type error met
        later is likewise turned into a rejection.
        """
        malformed = _malformed_record_fields(rec)
        rid = getattr(rec, "record_id", None)
        rid_text = rid if isinstance(rid, str) else repr(rid)
        if not malformed:
            try:
                return self._verify_well_typed_record(
                    rec,
                    pooled_numeral_policy=pooled_numeral_policy,
                    check_attestation_digest=check_attestation_digest,
                )
            except (TypeError, AttributeError) as exc:
                malformed = [f"unreadable content ({type(exc).__name__})"]
        return CEGVerificationReport(
            record_id=rid_text,
            passed_all_invariants=False,
            transfer_classes={},
            unresolved_axes_union=(),
            promotion_decision="REJECT_INADMISSIBLE_OR_INVALID",
            violations=[f"I1_MALFORMED_RECORD_FIELD ({rid_text}): {malformed}"],
        )

    def _verify_well_typed_record(
        self,
        rec: SynthesisClaimRecord,
        *,
        pooled_numeral_policy: PooledPolicy = "reject",
        check_attestation_digest: bool = True,
    ) -> CEGVerificationReport:
        """Verify I1, I3_tok, I3_clause, I3_typed, I4, I5 and I6 on a synthesis record.

        When `check_attestation_digest=True` and `rec.attestation_sha256` is populated,
        a stale attestation adds `I6_STALE_CLAIM_ATTESTATION` without short-circuiting
        semantic checks, so Mode A reports both stale-attestation and semantic errors
        while Mode B (self-attesting adversary) is tested purely on semantic grounding.
        """
        violations: list[str] = []
        # The promotion flag must be a genuine boolean; any other type is refused and never requests promotion.
        prom = rec.requests_direct_quantitative_promotion is True
        if type(rec.requests_direct_quantitative_promotion) is not bool:
            violations.append(
                f"I1_INVALID_PROMOTION_BOOLEAN ({rec.record_id}): requests_direct_quantitative_promotion must be a bool, "
                f"got {type(rec.requests_direct_quantitative_promotion).__name__}"
            )
        if check_attestation_digest and rec.attestation_sha256 is not None:
            try:
                expected_att = compute_claim_attestation_sha256(rec, self.atoms, self.arm_aliases)
            except ValueError as exc:
                # A malformed in-memory record must be rejected even before JSON loading.
                violations.append(f"I1_MALFORMED_RECORD_FIELD ({rec.record_id}): {exc}")
                expected_att = None
            if expected_att is not None and rec.attestation_sha256 != expected_att:
                violations.append(
                    f"I6_STALE_CLAIM_ATTESTATION ({rec.record_id}): expected {expected_att}, got {rec.attestation_sha256}"
                )
        if rec.polarity not in EPISTEMIC_ROLES:
            violations.append(f"I1_UNKNOWN_EPISTEMIC_ROLE: {rec.polarity!r}")
        # Record and proposition identifiers are screened for forbidden code points (release 3.1).
        # Identifiers are identifiers, not free text (release 3.2): a sentence cannot ride in a record or proposition id.
        if contains_forbidden_unicode(rec.record_id):
            violations.append(f"I1_FORBIDDEN_UNICODE_IN_RECORD_ID: {rec.record_id!r}")
        elif not _is_identifier(rec.record_id):
            violations.append(f"I1_INVALID_IDENTIFIER_SYNTAX (record_id): {rec.record_id!r}")
        if len({p.proposition_id for p in rec.typed_propositions}) != len(rec.typed_propositions):
            violations.append(f"I1_DUPLICATE_PROPOSITION_ID ({rec.record_id})")
        for prop in rec.typed_propositions:
            if contains_forbidden_unicode(prop.proposition_id):
                violations.append(f"I1_FORBIDDEN_UNICODE_IN_PROPOSITION_ID: {prop.proposition_id!r}")
            elif not _is_identifier(prop.proposition_id):
                violations.append(f"I1_INVALID_IDENTIFIER_SYNTAX (proposition_id): {prop.proposition_id!r}")
        for label, tuples in (("supporting_tuples", rec.supporting_tuples), ("counterevidence_tuples", rec.counterevidence_tuples)):
            if len(set(tuples)) != len(tuples):
                violations.append(f"I1_DUPLICATE_ANCHOR_TUPLE ({label})")

        # A standalone record must not elevate an invalid referenced atom.
        for key in dict.fromkeys(rec.supporting_tuples + rec.counterevidence_tuples):
            if key not in self.atoms:
                continue
            a = self.atoms[key]
            try:
                self._check_context_binding(key, a)
                a.validate(self.study_variables.get(a.study_id, set()), self.raw_mentioned_arms_by_tuple[key])
            except (ValueError, TypeError, AttributeError, KeyError) as exc:
                violations.append(f"I1_ATOM_VALIDATION_ERROR ({key}): {exc}")
        # I6: non-vacuity, polarity-role compatibility, and support/counter-evidence disjointness
        if not rec.supporting_tuples and not rec.counterevidence_tuples:
            violations.append("I6_VACUOUS_SYNTHESIS_RECORD_NO_ANCHORS")
        if rec.polarity in ("SUPPORTS", "CANDIDATE_UPGRADE") and not rec.supporting_tuples:
            violations.append(f"I6_MISSING_SUPPORTING_ANCHORS_FOR_POSITIVE_CLAIM: polarity={rec.polarity!r}")
        if prom and rec.polarity != "SUPPORTS":
            violations.append(f"I6_INCOMPATIBLE_POLARITY_FOR_PROMOTION: polarity={rec.polarity!r}")
        overlap = sorted(set(rec.supporting_tuples) & set(rec.counterevidence_tuples))
        if overlap:
            violations.append(f"I6_SUPPORT_COUNTEREVIDENCE_OVERLAP: {overlap}")

        all_anchors = list(dict.fromkeys(list(rec.supporting_tuples) + list(rec.counterevidence_tuples)))
        for t in all_anchors:
            if t not in self.atoms:
                violations.append(f"I1_DANGLING_ANCHOR_TUPLE: {t}")

        # I3_tok + I3_clause on every prose sentence, plus anchor-scope containment
        anchor_set = set(all_anchors)
        lexicon = build_entity_lexicon(self.atoms, self.arm_aliases)
        for sent in rec.prose_sentences:
            for cited_t in TUPLE_RE.findall(sent):
                if cited_t not in anchor_set:
                    violations.append(f"I1_UNDECLARED_PROSE_TUPLE: {cited_t} not in record anchors")
            violations.extend(
                verify_prose_sentence(
                    sent,
                    self.atoms,
                    self.arm_aliases,
                    pooled_numeral_policy=pooled_numeral_policy,
                    lexicon=lexicon,
                    study_variables=self.study_variables,
                )
            )

        # I3_typed on every structured proposition
        for prop in rec.typed_propositions:
            if prop.outcome_tuple not in anchor_set:
                violations.append(f"I1_UNDECLARED_PROPOSITION_TUPLE: {prop.outcome_tuple}")
            violations.extend(verify_typed_proposition_homomorphism(prop, self.atoms))

        # Promotion needs a typed proposition for every supporting tuple
        if prom:
            if not rec.typed_propositions:
                violations.append("I3_TYPED_MISSING_FOR_QUANTITATIVE_PROMOTION")
            else:
                covered = {p.outcome_tuple for p in rec.typed_propositions}
                uncovered = [t for t in rec.supporting_tuples if t not in covered]
                if uncovered:
                    violations.append(f"I3_TYPED_PROMOTION_COVERAGE_GAP: no typed proposition for {uncovered}")

        # I4 (target context well-formedness and context transfer) and I5 (primary source and figure digitization)
        target_context_valid = True
        try:
            self.lattice.check_signature(rec.target_context)
        except ValueError as exc:
            target_context_valid = False
            violations.append(f"I4_TARGET_CONTEXT_INVALID: {exc}")

        transfer_map: dict[str, TransferClass] = {}
        unresolved_union: set[str] = set()
        any_unverified_or_undigitized = False

        for t in all_anchors:
            if t not in self.atoms:
                continue
            atom = self.atoms[t]
            supporting = t in rec.supporting_tuples
            # Direct record callers need the same ownership and slot checks as packages.
            try:
                self._check_context_binding(t, atom)
                atom._check_comparator_slot()
            except ValueError as exc:
                violations.append(f"I1_ATOM_VALIDATION_ERROR ({t}): {exc}")
            if (
                type(atom.provenance.requires_figure_digitization) is not bool
                or type(atom.provenance.primary_pdf_verified) is not bool
            ):
                any_unverified_or_undigitized |= supporting
                violations.append(
                    f"I1_INVALID_PROVENANCE_BOOLEAN ({t}): "
                    f"requires_figure_digitization={atom.provenance.requires_figure_digitization!r}, "
                    f"primary_pdf_verified={atom.provenance.primary_pdf_verified!r}"
                )
            elif atom.provenance.requires_figure_digitization or not atom.provenance.primary_pdf_verified:
                any_unverified_or_undigitized |= supporting
            # A counter citation cannot create support or hide a transfer gap.
            if not target_context_valid:
                continue
            try:
                t_cls, unres = self.lattice.evaluate_transfer(atom.context, rec.target_context)
            except ValueError as exc:
                violations.append(f"I4_CONTEXT_SIGNATURE_INVALID ({t}): {exc}")
                continue
            transfer_map[t] = t_cls
            unresolved_union.update(unres)

        if rec.prospective_gate is not None:
            try:
                rec.prospective_gate.validate(self.lattice.axis_posets)
            except ValueError as exc:
                violations.append(f"I4_INVALID_PROSPECTIVE_FALSIFIER_GATE: {exc}")

        if prom:
            if any(v != "DIRECT_MATCH" for v in transfer_map.values()) or not transfer_map:
                violations.append(
                    f"I4_ILLEGAL_QUANTITATIVE_PROMOTION_ACROSS_CONTEXT_GAP: transfers={transfer_map}, unresolved={sorted(unresolved_union)}"
                )
            if any_unverified_or_undigitized:
                violations.append("I5_ILLEGAL_QUANTITATIVE_PROMOTION_WITHOUT_PRIMARY_OR_DIGITIZED_SOURCE")
            # A quantitative promotion needs a quantity on every supporting atom's focal slot (release 3.2).
            # Release 3.1 asked only that one supporting atom hold a number in either slot.
            missing_focal = [t for t in transfer_map if t in rec.supporting_tuples and self.atoms[t].focal_quantity.kind == "missing_numeric"]
            if missing_focal:
                violations.append(f"I5_ILLEGAL_QUANTITATIVE_PROMOTION_OF_MISSING_NUMERIC: {missing_focal}")

        if rec.polarity in ("SUPPORTS", "CANDIDATE_UPGRADE") and any(
            v == "INADMISSIBLE_TRANSFER" for v in transfer_map.values()
        ):
            violations.append(f"I4_INADMISSIBLE_CONTEXT_TRANSFER: transfers={transfer_map}")

        if unresolved_union:
            if rec.polarity == "CANDIDATE_UPGRADE" and rec.prospective_gate is None:
                violations.append(f"I4_MISSING_PROSPECTIVE_FALSIFIER_GATE: unresolved_axes={sorted(unresolved_union)}")
            elif rec.prospective_gate is not None:
                uncovered_axes = sorted(unresolved_union - set(rec.prospective_gate.unresolved_context_axes))
                if uncovered_axes:
                    violations.append(f"I4_INCOMPLETE_PROSPECTIVE_FALSIFIER_AXES: uncovered={uncovered_axes}")

        passed = len(violations) == 0
        if not passed:
            decision: PromotionDecision = "REJECT_INADMISSIBLE_OR_INVALID"
        elif prom:
            decision = "PROMOTE_QUANTITATIVE_PARAMETER"
        elif "INADMISSIBLE_TRANSFER" in transfer_map.values():
            # A gate does not turn inadmissible support into a bounded bridge.
            decision = "QUALITATIVE_SCOPING_ONLY"
        elif unresolved_union or any_unverified_or_undigitized:
            decision = (
                "HOLD_FOR_PROSPECTIVE_FALSIFIER"
                if rec.polarity == "CANDIDATE_UPGRADE" and rec.prospective_gate is not None and unresolved_union
                else "QUALITATIVE_SCOPING_ONLY"
            )
        else:
            decision = "QUALITATIVE_SCOPING_ONLY"

        return CEGVerificationReport(
            record_id=rec.record_id,
            passed_all_invariants=passed,
            transfer_classes=transfer_map,
            unresolved_axes_union=tuple(sorted(unresolved_union)),
            promotion_decision=decision,
            violations=violations,
        )


# ---------------------------------------------------------------------------
# Atom-to-corpus binding (I1): atoms must agree with the settled corpus D_m
# ---------------------------------------------------------------------------

# An optional inequality or approximation prefix, then the literal, with nothing skipped:
# no whitespace is tolerated and "=" is never embedded (it is the default relation).
_RELATION_PREFIX_RE = re.compile(r"(>=|<=|>|<|≈)?(.*)", re.DOTALL)
_ALLOWED_CORPUS_OUTCOME_KEYS = frozenset(
    {
        "outcome_id",
        "endpoint",
        "unit",
        "comparator_unit",
        "unit_dimension",
        "quantity_kind",
        "kind",
        "comparator_kind",
        "focal_value",
        "value",
        "relation",
        "lower",
        "focal_lower",
        "upper",
        "focal_upper",
        "change_direction",
        "missing_reason",
        "comparator_value",
        "comparator",
        "comparator_relation",
        "comparator_lower",
        "comparator_upper",
        "statistic_kind",
        "statistic",
        "requires_figure_digitization",
        "primary_pdf_verified",
        "document_id",
        "source_id",
        "section_pointer",
        "page_or_table_pin",
        "verbatim_quote",
        "verbatim_span",
        "comparator_arms",
        "focal_arms",
        "sample_size",
        "context",
        "contrast_kind",
        "polarity",
        "p_value_or_interval",
        "comparator_unit_dimension",
        "comparator_change_direction",
        "comparator_missing_reason",
    }
)
# Every corpus outcome record must carry every atom field (release 3.2). A field
# that does not apply is written as an explicit null. Each entry lists the
# canonical key first, then any accepted alias.
_REQUIRED_CORPUS_OUTCOME_FIELDS: tuple[tuple[str, ...], ...] = (
    ("endpoint",),
    ("context",),
    ("contrast_kind",),
    ("focal_arms",),
    ("comparator_arms",),
    ("quantity_kind", "kind"),
    ("relation",),
    ("focal_value", "value"),
    ("focal_lower", "lower"),
    ("focal_upper", "upper"),
    ("unit",),
    ("unit_dimension",),
    ("change_direction",),
    ("missing_reason",),
    ("comparator_kind",),
    ("comparator_relation",),
    ("comparator_value", "comparator"),
    ("comparator_lower",),
    ("comparator_upper",),
    ("comparator_unit",),
    ("comparator_unit_dimension",),
    ("comparator_change_direction",),
    ("comparator_missing_reason",),
    ("statistic_kind", "statistic"),
    ("sample_size",),
    ("p_value_or_interval",),
    ("polarity",),
    ("document_id", "source_id"),
    ("section_pointer", "page_or_table_pin"),
    ("verbatim_quote", "verbatim_span"),
    ("requires_figure_digitization",),
    ("primary_pdf_verified",),
)


def corpus_outcome_from_atom(atom: EvidenceAtom) -> dict[str, Any]:
    """The complete corpus outcome record that binds to `atom`: every field, nulls explicit."""
    fq, cq = atom.focal_quantity, atom.comparator_quantity
    return {
        "outcome_id": split_outcome_tuple(atom.outcome_tuple)[1],
        "endpoint": atom.endpoint,
        "context": dict(atom.context.axes),
        "contrast_kind": atom.contrast.contrast_kind,
        "focal_arms": list(atom.contrast.focal_arms),
        "comparator_arms": list(atom.contrast.comparator_arms),
        "quantity_kind": fq.kind,
        "relation": fq.relation,
        "focal_value": fq.value,
        "focal_lower": fq.lower,
        "focal_upper": fq.upper,
        "unit": fq.unit,
        "unit_dimension": fq.unit_dimension,
        "change_direction": fq.change_direction,
        "missing_reason": fq.missing_reason,
        "comparator_kind": cq.kind if cq is not None else None,
        "comparator_relation": cq.relation if cq is not None else None,
        "comparator_value": cq.value if cq is not None else None,
        "comparator_lower": cq.lower if cq is not None else None,
        "comparator_upper": cq.upper if cq is not None else None,
        "comparator_unit": cq.unit if cq is not None else None,
        "comparator_unit_dimension": cq.unit_dimension if cq is not None else None,
        "comparator_change_direction": cq.change_direction if cq is not None else None,
        "comparator_missing_reason": cq.missing_reason if cq is not None else None,
        "statistic_kind": atom.statistic_kind,
        "sample_size": atom.sample_size,
        "p_value_or_interval": atom.p_value_or_interval,
        "polarity": atom.polarity,
        "document_id": atom.provenance.document_id,
        "section_pointer": atom.provenance.section_pointer,
        "verbatim_quote": atom.provenance.verbatim_quote,
        "requires_figure_digitization": atom.provenance.requires_figure_digitization,
        "primary_pdf_verified": atom.provenance.primary_pdf_verified,
    }


def settled_corpus_from_graph(
    graph: "ContextEvidenceGraph",
    corpus_id: str,
    study_metadata: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """A complete settled corpus for `graph`: one study entry per study, one full record per atom.

    Studies and outcomes are written in sorted order. `study_metadata` may add
    further study-level members (a title, a registry number); `study_id`,
    `context` and `outcomes` are reserved.
    """
    meta = study_metadata or {}
    by_study: dict[str, list[dict[str, Any]]] = {sid: [] for sid in graph.studies}
    for tup in sorted(graph.atoms):
        atom = graph.atoms[tup]
        by_study.setdefault(atom.study_id, []).append(corpus_outcome_from_atom(atom))
    studies: list[dict[str, Any]] = []
    for sid in sorted(by_study):
        entry: dict[str, Any] = {"study_id": sid}
        for k, v in dict(meta.get(sid, {})).items():
            if k in ("study_id", "context", "outcomes"):
                raise ValueError(f"RESERVED_CORPUS_STUDY_KEY: {k!r}")
            entry[k] = v
        entry["context"] = dict(graph.studies[sid].axes) if sid in graph.studies else None
        entry["outcomes"] = by_study[sid]
        studies.append(entry)
    return {"corpus_id": corpus_id, "studies": studies}


def verify_atoms_bound_to_corpus(graph: ContextEvidenceGraph, settled_corpus: Mapping[str, Any]) -> list[str]:
    """Field-wise agreement between every atom and its record in the settled corpus.

    I2 certifies the path D_0 -> D_m; this check ties the atoms the synthesis is
    verified against to D_m. Every corpus outcome needs a unique atom and every
    atom a unique corpus outcome; every field carried by the corpus outcome record
    must be recognized and equal the atom's field without type coercion.

    Release 3.2 makes the binding complete. Every corpus outcome record must carry
    every atom field (`_REQUIRED_CORPUS_OUTCOME_FIELDS`, nulls explicit), including
    the context signature, the atom polarity, the reported interval or p-value and
    the comparator's unit dimension, direction and missing reason; every corpus
    study entry must carry the study's context signature. An atom field that the
    corpus does not state is therefore an error, not a field left unchecked.
    """

    def same(a: Any, b: Any) -> bool:
        try:
            return _json_equal(a, b)
        except (ValueError, TypeError):
            return False

    errs: list[str] = []
    seen: set[str] = set()
    seen_studies: set[str] = set()
    # The settled corpus is what atoms are bound to and what a reader inspects: none of its
    # strings or member names may hold a forbidden code point (release 3.2).
    bad_path = _first_forbidden_unicode_path(settled_corpus)
    if bad_path is not None:
        errs.append(f"I1_FORBIDDEN_UNICODE_IN_CORPUS_STRING: {bad_path}")
    studies = settled_corpus.get("studies", []) if isinstance(settled_corpus, Mapping) else None
    if not isinstance(studies, list):
        return errs + ["I1_INVALID_CORPUS_STUDIES_CONTAINER"]

    for st in studies:
        if not isinstance(st, Mapping) or not isinstance(st.get("study_id"), str):
            errs.append(f"I1_INVALID_CORPUS_STUDY_ENTRY: {st!r}")
            continue
        sid = st["study_id"]
        if sid in seen_studies:
            errs.append(f"I1_DUPLICATE_CORPUS_STUDY: {sid}")
        seen_studies.add(sid)
        if "context" not in st:
            errs.append(f"I1_MISSING_REQUIRED_CORPUS_FIELD ({sid}): ['context']")
        elif sid in graph.studies and not same(st["context"], dict(graph.studies[sid].axes)):
            errs.append(
                f"I1_STUDY_CORPUS_CONTEXT_MISMATCH ({sid}): corpus {st['context']!r} != graph {dict(graph.studies[sid].axes)!r}"
            )
        outcomes = st.get("outcomes", [])
        if not isinstance(outcomes, list):
            errs.append(f"I1_INVALID_CORPUS_OUTCOMES_CONTAINER: {sid}")
            continue
        for oc in outcomes:
            if not isinstance(oc, Mapping) or not isinstance(oc.get("outcome_id"), str):
                errs.append(f"I1_INVALID_CORPUS_OUTCOME_ENTRY ({sid}): {oc!r}")
                continue
            if ":" in oc["outcome_id"]:
                # An outcome identifier never holds a colon, so `<study_id>:<outcome_id>` splits one way only.
                errs.append(f"I1_COLON_IN_IDENTIFIER ({sid}): outcome_id {oc['outcome_id']!r}")
                continue
            tup = f"{sid}:{oc['outcome_id']}"
            if tup in seen:
                errs.append(f"I1_DUPLICATE_CORPUS_OUTCOME: {tup}")
                continue
            seen.add(tup)
            atom = graph.atoms.get(tup)
            if atom is None:
                errs.append(f"I1_CORPUS_OUTCOME_WITHOUT_ATOM: {tup}")
                continue
            if atom.study_id != sid:
                errs.append(f"I1_ATOM_CORPUS_STUDY_MISMATCH ({tup}): atom study {atom.study_id!r} != corpus study {sid!r}")
            unknown_keys = sorted(str(k) for k in set(oc.keys()) - _ALLOWED_CORPUS_OUTCOME_KEYS)
            if unknown_keys:
                errs.append(f"I1_UNRECOGNIZED_CORPUS_OUTCOME_FIELD ({tup}): {unknown_keys}")
            missing_fields = [g[0] for g in _REQUIRED_CORPUS_OUTCOME_FIELDS if not any(k in oc for k in g)]
            if missing_fields:
                errs.append(f"I1_MISSING_REQUIRED_CORPUS_FIELD ({tup}): {missing_fields}")

            fq, cq = atom.focal_quantity, atom.comparator_quantity

            def differ(field_name: str, corpus_val: Any, atom_val: Any) -> None:
                if not same(corpus_val, atom_val):
                    errs.append(f"I1_ATOM_CORPUS_FIELD_MISMATCH ({tup}.{field_name}): corpus {corpus_val!r} != atom {atom_val!r}")

            if "context" in oc:
                differ("context", oc["context"], dict(atom.context.axes))
            if "contrast_kind" in oc:
                differ("contrast_kind", oc["contrast_kind"], atom.contrast.contrast_kind)
            if "polarity" in oc:
                differ("polarity", oc["polarity"], atom.polarity)
            if "p_value_or_interval" in oc:
                differ("p_value_or_interval", oc["p_value_or_interval"], atom.p_value_or_interval)
            for ckey, cattr in (
                ("comparator_unit_dimension", "unit_dimension"),
                ("comparator_change_direction", "change_direction"),
                ("comparator_missing_reason", "missing_reason"),
            ):
                if ckey in oc:
                    differ(ckey, oc[ckey], getattr(cq, cattr) if cq is not None else None)

            if "endpoint" in oc:
                differ("endpoint", oc["endpoint"], atom.endpoint)
            if "unit" in oc:
                differ("unit", oc["unit"], fq.unit)
                if cq is not None and cq.unit is not None and "comparator_unit" not in oc:
                    differ("unit (comparator)", oc["unit"], cq.unit)
            if "comparator_unit" in oc:
                differ("comparator_unit", oc["comparator_unit"], cq.unit if cq is not None else None)
            if "unit_dimension" in oc:
                differ("unit_dimension", oc["unit_dimension"], fq.unit_dimension)
            for key in ("quantity_kind", "kind"):
                if key in oc:
                    differ(key, oc[key], fq.kind)
            if "comparator_kind" in oc:
                differ("comparator_kind", oc["comparator_kind"], cq.kind if cq is not None else None)
            for key in ("focal_value", "value"):
                if key in oc:
                    raw_v = oc[key]
                    if raw_v is None and fq.value is None:
                        differ(key, None, fq.value)
                    elif not isinstance(raw_v, str):
                        errs.append(f"I1_ATOM_CORPUS_FIELD_MISMATCH ({tup}.{key}): non-string corpus value {raw_v!r}")
                    else:
                        m = _RELATION_PREFIX_RE.fullmatch(raw_v)
                        relation, literal = (m.group(1), m.group(2)) if m else (None, raw_v)
                        differ(key, literal, fq.value)
                        if "relation" not in oc:
                            differ(f"{key}.relation", relation or "=", fq.relation)
                        elif relation is not None:
                            differ(f"{key}.relation", relation, fq.relation)
            if "relation" in oc:
                differ("relation", oc["relation"], fq.relation)
            for key in ("lower", "focal_lower"):
                if key in oc:
                    differ(key, oc[key], fq.lower)
            for key in ("upper", "focal_upper"):
                if key in oc:
                    differ(key, oc[key], fq.upper)
            if "change_direction" in oc:
                differ("change_direction", oc["change_direction"], fq.change_direction)
            if "missing_reason" in oc:
                differ("missing_reason", oc["missing_reason"], fq.missing_reason)
            for key in ("comparator_value", "comparator"):
                if key in oc:
                    raw_cv = oc[key]
                    if cq is None:
                        differ(key, raw_cv, None)
                    elif raw_cv is None and cq.value is None:
                        differ(key, None, cq.value)
                    elif not isinstance(raw_cv, str):
                        errs.append(f"I1_ATOM_CORPUS_FIELD_MISMATCH ({tup}.{key}): non-string corpus value {raw_cv!r}")
                    else:
                        m = _RELATION_PREFIX_RE.fullmatch(raw_cv)
                        relation, literal = (m.group(1), m.group(2)) if m else (None, raw_cv)
                        differ(key, literal, cq.value)
                        if "comparator_relation" not in oc:
                            differ(f"{key}.relation", relation or "=", cq.relation)
                        elif relation is not None:
                            differ(f"{key}.relation", relation, cq.relation)
            if "comparator_relation" in oc:
                differ("comparator_relation", oc["comparator_relation"], cq.relation if cq is not None else None)
            if "comparator_lower" in oc:
                differ("comparator_lower", oc["comparator_lower"], cq.lower if cq is not None else None)
            if "comparator_upper" in oc:
                differ("comparator_upper", oc["comparator_upper"], cq.upper if cq is not None else None)
            for key in ("statistic_kind", "statistic"):
                if key in oc:
                    differ(key, oc[key], atom.statistic_kind)
            for bkey in ("requires_figure_digitization", "primary_pdf_verified"):
                if bkey in oc:
                    if type(oc[bkey]) is not bool:
                        errs.append(f"I1_ATOM_CORPUS_FIELD_MISMATCH ({tup}.{bkey}): non-bool {oc[bkey]!r}")
                    else:
                        differ(bkey, oc[bkey], getattr(atom.provenance, bkey))
            for key in ("document_id", "source_id"):
                if key in oc:
                    differ(key, oc[key], atom.provenance.document_id)
            for key in ("section_pointer", "page_or_table_pin"):
                if key in oc:
                    differ(key, oc[key], atom.provenance.section_pointer)
            for key in ("verbatim_quote", "verbatim_span"):
                if key in oc:
                    differ(key, oc[key], atom.provenance.verbatim_quote)
            if "comparator_arms" in oc:
                if not isinstance(oc["comparator_arms"], list):
                    errs.append(f"I1_ATOM_CORPUS_FIELD_MISMATCH ({tup}.comparator_arms): non-list {oc['comparator_arms']!r}")
                else:
                    differ("comparator_arms", oc["comparator_arms"], list(atom.contrast.comparator_arms))
            if "focal_arms" in oc:
                if not isinstance(oc["focal_arms"], list):
                    errs.append(f"I1_ATOM_CORPUS_FIELD_MISMATCH ({tup}.focal_arms): non-list {oc['focal_arms']!r}")
                else:
                    differ("focal_arms", oc["focal_arms"], list(atom.contrast.focal_arms))
            if "sample_size" in oc:
                if oc["sample_size"] is not None and type(oc["sample_size"]) is not int:
                    errs.append(f"I1_ATOM_CORPUS_FIELD_MISMATCH ({tup}.sample_size): non-int {oc['sample_size']!r}")
                else:
                    differ("sample_size", oc["sample_size"], atom.sample_size)
    for sid in sorted(graph.studies):
        if sid not in seen_studies:
            errs.append(f"I1_STUDY_WITHOUT_CORPUS_RECORD: {sid}")
    for sid in sorted(seen_studies):
        if sid not in graph.studies:
            errs.append(f"I1_CORPUS_STUDY_WITHOUT_GRAPH_RECORD: {sid}")
    for tup in sorted(graph.atoms):
        if tup not in seen:
            errs.append(f"I1_ATOM_WITHOUT_CORPUS_RECORD: {tup}")
    return errs


# ---------------------------------------------------------------------------
# Two-layer CEG package verification: structure-only vs digest-locked
# ---------------------------------------------------------------------------

def _atom_to_dict(atom: EvidenceAtom) -> dict[str, Any]:
    return {
        "atom_id": atom.atom_id,
        "outcome_tuple": atom.outcome_tuple,
        "study_id": atom.study_id,
        "endpoint": atom.endpoint,
        "context": dict(atom.context.axes),
        "contrast": {
            "focal_arms": list(atom.contrast.focal_arms),
            "comparator_arms": list(atom.contrast.comparator_arms),
            "contrast_kind": atom.contrast.contrast_kind,
        },
        "focal_quantity": _quantity_to_dict(atom.focal_quantity),
        "comparator_quantity": _quantity_to_dict(atom.comparator_quantity),
        "statistic_kind": atom.statistic_kind,
        "sample_size": atom.sample_size,
        "p_value_or_interval": atom.p_value_or_interval,
        "polarity": atom.polarity,
        "provenance": {
            "document_id": atom.provenance.document_id,
            "section_pointer": atom.provenance.section_pointer,
            "verbatim_quote": atom.provenance.verbatim_quote,
            "requires_figure_digitization": atom.provenance.requires_figure_digitization,
            "primary_pdf_verified": atom.provenance.primary_pdf_verified,
        },
    }


_CORE_NON_DIGEST_ENVELOPE_KEYS: tuple[str, ...] = (
    "record_id",
    "polarity",
    "target_context",
    "supporting_tuples",
    "counterevidence_tuples",
    "prose_sentences",
    "typed_propositions",
    "prospective_gate",
    "requests_direct_quantitative_promotion",
)


def verify_envelopes_bound_to_records(
    records: Sequence[SynthesisClaimRecord],
    record_envelopes: Sequence[Mapping[str, Any]],
    *,
    check_attestation_digest: bool = True,
) -> list[str]:
    """Verify bijective, order-preserving core-field equality between `records` and `record_envelopes`."""
    errs: list[str] = []
    if len(record_envelopes) != len(records):
        errs.append(
            f"I6_ENVELOPE_RECORD_COUNT_MISMATCH: expected {len(records)} envelopes, got {len(record_envelopes)}"
        )
    required_keys = (
        _CORE_NON_DIGEST_ENVELOPE_KEYS + ("attestation_sha256",)
        if check_attestation_digest
        else _CORE_NON_DIGEST_ENVELOPE_KEYS
    )
    for idx, (rec, env) in enumerate(zip(records, record_envelopes)):
        if not isinstance(env, Mapping):
            errs.append(f"I6_INVALID_RECORD_ENVELOPE ({idx}): expected mapping, got {type(env).__name__}")
            continue
        canonical_env = record_to_envelope(rec)
        for key in required_keys:
            if key not in env or not _json_equal(env[key], canonical_env[key]):
                errs.append(
                    f"I6_ENVELOPE_RECORD_MISMATCH ({rec.record_id}.{key}): "
                    f"envelope {env.get(key)!r} != record {canonical_env[key]!r}"
                )
    return errs


def compute_ceg_section_digests(
    graph: ContextEvidenceGraph,
    initial_corpus: Mapping[str, Any],
    settled_corpus: Mapping[str, Any],
    patch_events: Sequence[ReversiblePatchEvent],
    records: Sequence[SynthesisClaimRecord],
    *,
    record_envelopes: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, str]:
    """Compute independent cryptographic section digests for Layer-2 digest locks."""
    if record_envelopes is not None:
        env_errs = verify_envelopes_bound_to_records(
            records, record_envelopes, check_attestation_digest=True
        )
        if env_errs:
            raise ValueError(env_errs[0])
        envelopes = list(record_envelopes)
    else:
        envelopes = [record_to_envelope(r) for r in records]
    return {
        "initial_corpus_sha256": sha256_canonical(dict(initial_corpus)),
        "settled_corpus_sha256": sha256_canonical(dict(settled_corpus)),
        "ledger_sha256": ledger_sha256(patch_events),
        "graph_sha256": compute_graph_digest(graph),
        "atoms_sha256": sha256_canonical({t: _atom_to_dict(a) for t, a in sorted(graph.atoms.items())}),
        "records_non_prose_sha256": sha256_canonical([non_prose_surface_sha256(env) for env in envelopes]),
    }


def _observation_display(atom: EvidenceAtom, role: str, transfer: str) -> dict[str, Any]:
    """A labelled projection. Never copy a claim sentence, source quote or rationale."""
    # Free statistical annotations may mix multiple estimates. Keep only an
    # isolated decimal p-expression and never infer its target or significance.
    note = atom.p_value_or_interval or ""
    p = (_scalar_p_pair(note) if re.fullmatch(
        r"\s*p\s*(?:=|<|>|<=|>=|≤|≥|≈)\s*[01](?:\.\d+)?\s*", note, re.I) else None)
    src = atom.provenance
    pending = []
    simulated = src.section_pointer.startswith("[ASSUMED FOR BENCHMARK] ")
    if simulated:
        pending.append("SIMULATED_SOURCE_CREDENTIAL")
    if not src.primary_pdf_verified or src.requires_figure_digitization:
        pending.append("SOURCE_OR_DIGITIZATION")
    if not src.document_id.strip() or not src.section_pointer.strip():
        pending.append("SOURCE_LOCATOR")
    if not atom.endpoint.strip() or atom.focal_quantity.kind=="missing_numeric":
        pending.append("ENDPOINT_OR_QUANTITY")
    if atom.comparator_quantity is not None and atom.comparator_quantity.kind == "missing_numeric":
        pending.append("COMPARATOR_QUANTITY")
    if atom.sample_size is None:
        pending.append("SAMPLE_SIZE")
    if note and p is None:
        pending.append("STATISTICAL_ANNOTATION")
    def side(arms, q):
        fields = _quantity_to_dict(q)
        if fields is not None:
            # A missingness reason is open text. Keep it in the source record.
            fields.pop("missing_reason")
        return {"arm_ids": list(arms), "quantity": fields}
    return {
        "tuple": atom.outcome_tuple, "role": role, "transfer": transfer,
        "outcome": atom.endpoint, "statistic": atom.statistic_kind, "recorded_polarity": atom.polarity,
        "source_context": dict(atom.context.axes),
        "contrast": atom.contrast.contrast_kind,
        "focal": side(atom.contrast.focal_arms, atom.focal_quantity),
        "comparator": side(atom.contrast.comparator_arms, atom.comparator_quantity),
        "recorded_sample_size": atom.sample_size,
        "reported_p_target_unverified": {"value":p[0], "relation":p[1]} if p else None,
        "annotation_digest": sha256_canonical(note) if note else None,
        "source": {"document": src.document_id, "locator": src.section_pointer,
                   "primary_verified_as_declared":src.primary_pdf_verified and not simulated,
                   "simulated_source_credential":simulated,
                   "needs_digitization":src.requires_figure_digitization},
        "atom_sha256": sha256_canonical(_atom_to_dict(atom)),
        "review_flags": pending,
    }


def _display_line(row: Mapping[str, Any]) -> str:
    """Label each slot explicitly. No biological interpretation or inferred denominator."""
    def label(value):
        return json.dumps(value, ensure_ascii=False)
    def quantity(q):
        if not q:
            return "no separate value"
        if q["kind"]=="missing_numeric":
            return "not quantified"
        if q["kind"]=="interval_bound":
            magnitude = f"{q['lower']} to {q['upper']}"
        else:
            magnitude = f"{q['relation'] or '='} {q['value']}"
        return " ".join(str(v) for v in (q['kind'], q['change_direction'], magnitude, q['unit']) if v)
    fields = [row['role'], label(row['outcome']), row['statistic']]
    for k in ("focal","comparator"):
        slot = row[k]
        fields.append(f"{k} {label(slot['arm_ids'])} {quantity(slot['quantity'])}")
    n = row['recorded_sample_size']
    fields.append("recorded n "+(str(n) if n is not None else "unknown"))
    fields.append("recorded polarity "+row["recorded_polarity"])
    fields.append("transfer "+row["transfer"])
    return " | ".join(fields)


def _decision_view(graph, records, reports, sections):
    """Rebuild on each verification. Atom text labels remain source assertions."""
    items = []
    for rec, report in zip(records,reports,strict=True):
        rows = [_observation_display(graph.atoms[t],role,report.transfer_classes[t])
                for role, keys in (("support",rec.supporting_tuples),
                                   ("counterevidence",rec.counterevidence_tuples)) for t in keys]
        for row in rows:
            row["display"] = _display_line(row)
        items.append({"record_id": rec.record_id, "declared_role": rec.polarity,
                      "target_context": dict(rec.target_context.axes),
                      "unresolved_axes": list(report.unresolved_axes_union),
                      "structural_decision": report.promotion_decision,
                      "observations": rows, "commentary_count":len(rec.prose_sentences),
                      "commentary_status": "WITHHELD_FOR_REVIEW" if rec.prose_sentences else "ABSENT"})
    view = {"schema":"ceg-evidence-view-2", "version":REFERENCE_VERSION,
            "status":"STRUCTURED_FIELDS_ONLY", "release_authorized":False,
            "source_review_required":True, "section_digests":dict(sections), "claims":items}
    return {"view":view, "sha256":sha256_canonical(view)}


def verify_ceg_package(
    graph: ContextEvidenceGraph,
    initial_corpus: dict[str, Any],
    settled_corpus: dict[str, Any],
    patch_events: Sequence[ReversiblePatchEvent],
    records: Sequence[SynthesisClaimRecord],
    *,
    section_digests: Mapping[str, str] | None = None,
    record_envelopes: Sequence[Mapping[str, Any]] | None = None,
    check_top_digests: bool = True,
    pooled_numeral_policy: PooledPolicy = "reject",
) -> dict[str, Any]:
    """Verify a full CEG package in either structure-only (`check_top_digests=False`) or two-layer mode.

    Layer 1 (`check_top_digests=False`) enforces structural projection closure
    from first principles: poset axioms, study/outcome catalogue counts, node/edge
    referential closure, interval bounds, atom-to-corpus field equality, forward
    and inverse value-transition patch replay, and `I1`/`I3`/`I4`/`I5`/`I6` over
    every synthesis record — with precomputed section and step digests disabled.
    Layer 2 (`check_top_digests=True`) adds independent cryptographic section,
    per-step study, per-claim attestation, and non-prose metadata digest locks.
    A supplied section manifest must contain all six digests and each record
    must carry a matching attestation. The non-prose digest covers that field,
    which commits to each sentence hash in order. An absent attestation alone
    is enough to invalidate a package under a supplied manifest.
    When it is omitted, no section digest is compared, and the result says so
    in `section_digests_checked`.
    """
    if type(check_top_digests) is not bool or pooled_numeral_policy not in ("reject", "permit"):
        raise ValueError("INVALID_CALLER_POLICY")
    violations: list[str] = []
    violations.extend(graph.verify_graph_integrity())
    try:
        verify_bijective_patch_replay(
            initial_corpus,
            settled_corpus,
            patch_events,
            check_step_digests=check_top_digests,
        )
    except ValueError as exc:
        violations.append(str(exc))
    violations.extend(verify_atoms_bound_to_corpus(graph, settled_corpus))

    reports: list[CEGVerificationReport] = []
    seen_record_ids: set[str] = set()
    for rec in records:
        rid_raw = getattr(rec, "record_id", None)
        rid = rid_raw if isinstance(rid_raw, str) else repr(rid_raw)
        if rid in seen_record_ids:
            violations.append(f"I1_DUPLICATE_RECORD_ID: {rid}")
        seen_record_ids.add(rid)
        rep = graph.verify_synthesis_record(
            rec,
            pooled_numeral_policy=pooled_numeral_policy,
            check_attestation_digest=check_top_digests,
        )
        if check_top_digests and section_digests is not None and getattr(rec, "attestation_sha256", None) is None:
            # Without this field the non-prose section would not commit to prose.
            rep.violations.append("I6_MISSING_CLAIM_ATTESTATION")
        reports.append(rep)
        for v in rep.violations:
            violations.append(f"{rid}: {v}")

    env_errs: list[str] = []
    if record_envelopes is not None:
        try:
            env_errs = verify_envelopes_bound_to_records(
                records,
                record_envelopes,
                check_attestation_digest=check_top_digests,
            )
        except (ValueError, TypeError, AttributeError) as exc:
            env_errs = [f"I6_INVALID_RECORD_ENVELOPE: unreadable ({type(exc).__name__})"]
        violations.extend(env_errs)

    if check_top_digests and section_digests is not None:
        try:
            actual = compute_ceg_section_digests(
                graph,
                initial_corpus,
                settled_corpus,
                patch_events,
                records,
                record_envelopes=record_envelopes if not env_errs else None,
            )
        except (ValueError, TypeError, AttributeError) as exc:
            # A package whose sections cannot be serialized has no digests to compare: refuse it.
            violations.append(f"DIGEST_LOCK_UNCOMPUTABLE: {type(exc).__name__}")
            actual = {}
        if set(section_digests) != set(actual):
            violations.append(
                "DIGEST_LOCK_INCOMPLETE_KEYSET: "
                f"missing {sorted(set(actual) - set(section_digests))}, "
                f"unknown {sorted(str(k) for k in set(section_digests) - set(actual))}"
            )
        for key, expected_val in sorted(section_digests.items(), key=lambda kv: str(kv[0])):
            if actual.get(key) != expected_val:
                violations.append(
                    f"DIGEST_LOCK_MISMATCH ({key}): expected {expected_val}, got {actual.get(key)}"
                )

    if violations:
        for report in reports:
            if report.passed_all_invariants:
                report.passed_all_invariants = False
                report.promotion_decision = "REJECT_INADMISSIBLE_OR_INVALID"
                report.violations.append("PACKAGE_REJECTED")
    view = None
    if not violations and check_top_digests and section_digests is not None and pooled_numeral_policy == "reject":
        view = _decision_view(graph, records, reports, section_digests)
    return {
        "decision_evidence": view,
        "commentary_verified": False,
        "release_authorized": False,
        "review_required": True,
        "passed": len(violations) == 0,
        "check_top_digests": check_top_digests,
        "pooled_numeral_policy": pooled_numeral_policy,
        # False when no published section digests were supplied: nothing was compared against them.
        "section_digests_checked": bool(check_top_digests and section_digests is not None),
        "studies_verified": len(graph.studies),
        "atoms_verified": len(graph.atoms),
        "events_verified": len(patch_events),
        "records_verified": len(records),
        "violations": violations,
        "record_reports": reports,
    }


# ---------------------------------------------------------------------------
# Standalone JSON CEG package loader and CLI verifier
# ---------------------------------------------------------------------------

class CEGPackageSchemaError(ValueError):
    """Raised when a standalone CEG JSON package is unreadable or violates the package schema."""


_TOP_LEVEL_PACKAGE_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "description",
        "corpus_id",
        "lattice",
        "graph",
        "studies",
        "study_variables",
        "arm_aliases",
        "atoms",
        "raw_mentioned_arms_by_tuple",
        "outcome_contexts",
        "initial_corpus",
        "settled_corpus",
        "patch_events",
        "patches",
        "claims",
        "records",
        "section_digests",
        "record_envelopes",
        "check_top_digests",
        "pooled_numeral_policy",
    }
)
_GRAPH_SECTION_KEYS: frozenset[str] = frozenset(
    {
        "lattice",
        "studies",
        "study_variables",
        "arm_aliases",
        "atoms",
        "raw_mentioned_arms_by_tuple",
        "outcome_contexts",
    }
)
_LATTICE_KEYS: frozenset[str] = frozenset({"axis_posets", "bridge_floor"})
_STUDY_OBJECT_KEYS: frozenset[str] = frozenset({"context", "variables", "study_variables", "arm_aliases"})
_QUANTITY_KEYS: frozenset[str] = frozenset(
    {
        "kind",
        "relation",
        "value",
        "lower",
        "upper",
        "unit",
        "unit_dimension",
        "change_direction",
        "missing_reason",
    }
)
_CONTRAST_KEYS: frozenset[str] = frozenset({"focal_arms", "comparator_arms", "contrast_kind"})
_PROVENANCE_KEYS: frozenset[str] = frozenset(
    {
        "document_id",
        "section_pointer",
        "verbatim_quote",
        "requires_figure_digitization",
        "primary_pdf_verified",
    }
)
_ATOM_KEYS: frozenset[str] = frozenset(
    {
        "atom_id",
        "outcome_tuple",
        "study_id",
        "endpoint",
        "context",
        "contrast",
        "focal_quantity",
        "comparator_quantity",
        "statistic_kind",
        "sample_size",
        "p_value_or_interval",
        "polarity",
        "provenance",
        "raw_mentioned_arms",
    }
)
_PATCH_EVENT_KEYS: frozenset[str] = frozenset(
    {
        "event_id",
        "study_id",
        "json_pointer",
        "old_value",
        "new_value",
        "rationale",
        "study_sha256_before",
        "study_sha256_after",
    }
)
_TYPED_PROP_KEYS: frozenset[str] = frozenset(
    {
        "proposition_id",
        "outcome_tuple",
        "claimed_endpoint",
        "claimed_focal_arms",
        "claimed_comparator_arms",
        "claimed_quantity",
        "claimed_statistic",
        "claimed_sample_size",
        "claimed_comparator_quantity",
    }
)
_GATE_KEYS: frozenset[str] = frozenset(
    {
        "gate_id",
        "unresolved_context_axes",
        "head_to_head_arms",
        "primary_readout_and_unit",
        "quantitative_pass_threshold",
    }
)
_CLAIM_KEYS: frozenset[str] = frozenset(
    {
        "record_id",
        "polarity",
        "target_context",
        "supporting_tuples",
        "counterevidence_tuples",
        "prose_sentences",
        "typed_propositions",
        "prospective_gate",
        "requests_direct_quantitative_promotion",
        "attestation_sha256",
    }
)


def _reject_json_floats(node: Any, path: str = "") -> None:
    if isinstance(node, float):
        raise CEGPackageSchemaError(
            f"JSON float at {path or '/'} is forbidden by CEG's float-free RFC 8785 subset; "
            "encode non-integer numbers as decimal strings"
        )
    if type(node) is int and abs(node) > _MAX_SAFE_INTEGER:
        raise CEGPackageSchemaError(
            f"JSON integer out of RFC 8785 safe range at {path or '/'}: {node}"
        )
    if isinstance(node, str):
        for ch in node:
            cp = ord(ch)
            if 0xD800 <= cp <= 0xDFFF:
                raise CEGPackageSchemaError(f"JSON lone surrogate at {path or '/'}")
    elif isinstance(node, Mapping):
        for k, v in node.items():
            if not isinstance(k, str):
                raise CEGPackageSchemaError(f"Non-string JSON object key at {path or '/'}: {k!r}")
            _reject_json_floats(k, f"{path}/<key>")
            _reject_json_floats(v, f"{path}/{k}")
    elif isinstance(node, (list, tuple)):
        for i, item in enumerate(node):
            _reject_json_floats(item, f"{path}/{i}")


def _schema_mapping(obj: Any, ctx: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise CEGPackageSchemaError(f"{ctx}: expected JSON object, got {type(obj).__name__}")
    return obj


def _schema_list(obj: Any, ctx: str) -> list[Any]:
    if not isinstance(obj, list):
        raise CEGPackageSchemaError(f"{ctx}: expected JSON array, got {type(obj).__name__}")
    return obj


def _schema_str(obj: Any, ctx: str) -> str:
    if not isinstance(obj, str):
        raise CEGPackageSchemaError(f"{ctx}: expected string, got {type(obj).__name__}")
    return obj


def _schema_optional_str(obj: Any, ctx: str) -> str | None:
    if obj is None:
        return None
    return _schema_str(obj, ctx)


def _schema_bool(obj: Any, ctx: str) -> bool:
    if type(obj) is not bool:
        raise CEGPackageSchemaError(f"{ctx}: expected boolean, got {type(obj).__name__}")
    return obj


def _schema_optional_int(obj: Any, ctx: str) -> int | None:
    if obj is None:
        return None
    if type(obj) is not int:
        raise CEGPackageSchemaError(f"{ctx}: expected integer or null, got {type(obj).__name__}")
    return obj


def _schema_str_tuple(obj: Any, ctx: str) -> tuple[str, ...]:
    items = _schema_list(obj, ctx)
    return tuple(_schema_str(x, f"{ctx}[{i}]") for i, x in enumerate(items))


def _schema_check_keys(
    mapping: Mapping[str, Any],
    allowed: frozenset[str],
    ctx: str,
    required: Sequence[str] = (),
) -> None:
    unknown = sorted(set(mapping.keys()) - allowed)
    if unknown:
        raise CEGPackageSchemaError(f"{ctx}: unknown key(s) {unknown}")
    missing = [k for k in required if k not in mapping]
    if missing:
        raise CEGPackageSchemaError(f"{ctx}: missing required key(s) {missing}")


def _schema_context_signature(obj: Any, ctx: str) -> ContextSignature:
    raw = _schema_mapping(obj, ctx)
    axes: dict[str, str] = {}
    for k, v in raw.items():
        axes[_schema_str(k, f"{ctx} key")] = _schema_str(v, f"{ctx}.{k}")
    return ContextSignature(axes=axes)


def _parse_lattice_json(raw: Any, ctx: str = "lattice") -> ContextLatticeSpec:
    lat = _schema_mapping(raw, ctx)
    _schema_check_keys(lat, _LATTICE_KEYS, ctx, required=("axis_posets",))
    raw_posets = _schema_mapping(lat["axis_posets"], f"{ctx}.axis_posets")
    axis_posets: dict[str, ContextAxisPoset] = {}
    for ax_name, raw_poset in raw_posets.items():
        ax_key = _schema_str(ax_name, f"{ctx}.axis_posets key")
        p_map = _schema_mapping(raw_poset, f"{ctx}.axis_posets.{ax_key}")
        if (
            "dominates" in p_map
            and isinstance(p_map["dominates"], Mapping)
            and set(p_map.keys()) <= {"name", "dominates"}
        ):
            poset_name = _schema_str(p_map.get("name", ax_key), f"{ctx}.axis_posets.{ax_key}.name")
            raw_dom = p_map["dominates"]
            dom_ctx = f"{ctx}.axis_posets.{ax_key}.dominates"
        else:
            poset_name = ax_key
            raw_dom = p_map
            dom_ctx = f"{ctx}.axis_posets.{ax_key}"
        dominates: dict[str, frozenset[str]] = {}
        for elem, down in raw_dom.items():
            elem_s = _schema_str(elem, f"{dom_ctx} key")
            dominates[elem_s] = frozenset(_schema_str_tuple(down, f"{dom_ctx}.{elem_s}"))
        axis_posets[ax_key] = ContextAxisPoset(name=poset_name, dominates=dominates)

    bridge_floor: dict[str, str] = {}
    if "bridge_floor" in lat and lat["bridge_floor"] is not None:
        raw_floor = _schema_mapping(lat["bridge_floor"], f"{ctx}.bridge_floor")
        for ax, floor_val in raw_floor.items():
            bridge_floor[_schema_str(ax, f"{ctx}.bridge_floor key")] = _schema_str(
                floor_val, f"{ctx}.bridge_floor.{ax}"
            )
    return ContextLatticeSpec(axis_posets=axis_posets, bridge_floor=bridge_floor)


def _parse_quantity_json(raw: Any, ctx: str) -> QuantitySpec:
    q = _schema_mapping(raw, ctx)
    _schema_check_keys(q, _QUANTITY_KEYS, ctx, required=("kind",))
    return QuantitySpec(
        kind=_schema_str(q["kind"], f"{ctx}.kind"),  # type: ignore[arg-type]
        relation=_schema_optional_str(q.get("relation"), f"{ctx}.relation"),  # type: ignore[arg-type]
        value=_schema_optional_str(q.get("value"), f"{ctx}.value"),
        lower=_schema_optional_str(q.get("lower"), f"{ctx}.lower"),
        upper=_schema_optional_str(q.get("upper"), f"{ctx}.upper"),
        unit=_schema_optional_str(q.get("unit"), f"{ctx}.unit"),
        unit_dimension=_schema_optional_str(q.get("unit_dimension"), f"{ctx}.unit_dimension"),
        change_direction=_schema_optional_str(q.get("change_direction"), f"{ctx}.change_direction"),  # type: ignore[arg-type]
        missing_reason=_schema_optional_str(q.get("missing_reason"), f"{ctx}.missing_reason"),
    )


def _parse_atom_json(raw: Any, ctx: str, *, key_tuple: str | None = None) -> tuple[str, EvidenceAtom, tuple[str, ...]]:
    a = _schema_mapping(raw, ctx)
    req_fields = ["endpoint", "context", "contrast", "focal_quantity", "statistic_kind", "polarity", "provenance"]
    if key_tuple is None:
        req_fields.append("outcome_tuple")
    _schema_check_keys(a, _ATOM_KEYS, ctx, required=req_fields)

    outcome_tuple = (
        _schema_str(a["outcome_tuple"], f"{ctx}.outcome_tuple")
        if "outcome_tuple" in a
        else str(key_tuple)
    )
    map_key = key_tuple if key_tuple is not None else outcome_tuple
    atom_id = (
        _schema_str(a["atom_id"], f"{ctx}.atom_id")
        if "atom_id" in a
        else f"ATOM:{outcome_tuple}"
    )
    if "study_id" in a:
        study_id = _schema_str(a["study_id"], f"{ctx}.study_id")
    elif ":" in outcome_tuple:
        study_id = outcome_tuple.rsplit(":", 1)[0]
    else:
        raise CEGPackageSchemaError(f"{ctx}: missing required key 'study_id'")

    raw_contrast = _schema_mapping(a["contrast"], f"{ctx}.contrast")
    _schema_check_keys(raw_contrast, _CONTRAST_KEYS, f"{ctx}.contrast", required=("focal_arms", "contrast_kind"))
    contrast = MultiArmContrast(
        focal_arms=_schema_str_tuple(raw_contrast["focal_arms"], f"{ctx}.contrast.focal_arms"),
        comparator_arms=_schema_str_tuple(
            raw_contrast.get("comparator_arms", []), f"{ctx}.contrast.comparator_arms"
        ),
        contrast_kind=_schema_str(raw_contrast["contrast_kind"], f"{ctx}.contrast.contrast_kind"),  # type: ignore[arg-type]
    )

    focal_q = _parse_quantity_json(a["focal_quantity"], f"{ctx}.focal_quantity")
    comp_raw = a.get("comparator_quantity")
    comp_q = None if comp_raw is None else _parse_quantity_json(comp_raw, f"{ctx}.comparator_quantity")

    raw_prov = _schema_mapping(a["provenance"], f"{ctx}.provenance")
    _schema_check_keys(
        raw_prov,
        _PROVENANCE_KEYS,
        f"{ctx}.provenance",
        required=(
            "document_id",
            "section_pointer",
            "verbatim_quote",
            "requires_figure_digitization",
            "primary_pdf_verified",
        ),
    )
    provenance = ProvenancePin(
        document_id=_schema_str(raw_prov["document_id"], f"{ctx}.provenance.document_id"),
        section_pointer=_schema_str(raw_prov["section_pointer"], f"{ctx}.provenance.section_pointer"),
        verbatim_quote=_schema_str(raw_prov["verbatim_quote"], f"{ctx}.provenance.verbatim_quote"),
        requires_figure_digitization=_schema_bool(
            raw_prov["requires_figure_digitization"], f"{ctx}.provenance.requires_figure_digitization"
        ),
        primary_pdf_verified=_schema_bool(
            raw_prov["primary_pdf_verified"], f"{ctx}.provenance.primary_pdf_verified"
        ),
    )

    atom = EvidenceAtom(
        atom_id=atom_id,
        outcome_tuple=outcome_tuple,
        study_id=study_id,
        endpoint=_schema_str(a["endpoint"], f"{ctx}.endpoint"),
        context=_schema_context_signature(a["context"], f"{ctx}.context"),
        contrast=contrast,
        focal_quantity=focal_q,
        comparator_quantity=comp_q,
        statistic_kind=_schema_str(a["statistic_kind"], f"{ctx}.statistic_kind"),  # type: ignore[arg-type]
        sample_size=_schema_optional_int(a.get("sample_size"), f"{ctx}.sample_size"),
        p_value_or_interval=_schema_optional_str(a.get("p_value_or_interval"), f"{ctx}.p_value_or_interval"),
        polarity=_schema_str(a["polarity"], f"{ctx}.polarity"),  # type: ignore[arg-type]
        provenance=provenance,
    )
    if "raw_mentioned_arms" in a and a["raw_mentioned_arms"] is not None:
        mentioned = _schema_str_tuple(a["raw_mentioned_arms"], f"{ctx}.raw_mentioned_arms")
    else:
        mentioned = contrast.focal_arms + contrast.comparator_arms
    return map_key, atom, mentioned


def _parse_patch_event_json(raw: Any, ctx: str) -> ReversiblePatchEvent:
    ev = _schema_mapping(raw, ctx)
    _schema_check_keys(
        ev,
        _PATCH_EVENT_KEYS,
        ctx,
        required=(
            "event_id",
            "study_id",
            "json_pointer",
            "old_value",
            "new_value",
            "rationale",
            "study_sha256_before",
            "study_sha256_after",
        ),
    )
    return ReversiblePatchEvent(
        event_id=_schema_str(ev["event_id"], f"{ctx}.event_id"),
        study_id=_schema_str(ev["study_id"], f"{ctx}.study_id"),
        json_pointer=_schema_str(ev["json_pointer"], f"{ctx}.json_pointer"),
        old_value=_json_clone(ev["old_value"]),
        new_value=_json_clone(ev["new_value"]),
        rationale=_schema_str(ev["rationale"], f"{ctx}.rationale"),
        study_sha256_before=_schema_str(ev["study_sha256_before"], f"{ctx}.study_sha256_before"),
        study_sha256_after=_schema_str(ev["study_sha256_after"], f"{ctx}.study_sha256_after"),
    )


def _parse_claim_json(raw: Any, ctx: str) -> SynthesisClaimRecord:
    rec = _schema_mapping(raw, ctx)
    _schema_check_keys(
        rec,
        _CLAIM_KEYS,
        ctx,
        required=("record_id", "polarity", "target_context"),
    )
    raw_props = _schema_list(rec.get("typed_propositions", []), f"{ctx}.typed_propositions")
    props: list[TypedProposition] = []
    for idx, rp in enumerate(raw_props):
        p_ctx = f"{ctx}.typed_propositions[{idx}]"
        pm = _schema_mapping(rp, p_ctx)
        _schema_check_keys(
            pm,
            _TYPED_PROP_KEYS,
            p_ctx,
            required=(
                "proposition_id",
                "outcome_tuple",
                "claimed_endpoint",
                "claimed_focal_arms",
                "claimed_quantity",
                "claimed_statistic",
            ),
        )
        comp_q_raw = pm.get("claimed_comparator_quantity")
        props.append(
            TypedProposition(
                proposition_id=_schema_str(pm["proposition_id"], f"{p_ctx}.proposition_id"),
                outcome_tuple=_schema_str(pm["outcome_tuple"], f"{p_ctx}.outcome_tuple"),
                claimed_endpoint=_schema_str(pm["claimed_endpoint"], f"{p_ctx}.claimed_endpoint"),
                claimed_focal_arms=_schema_str_tuple(pm["claimed_focal_arms"], f"{p_ctx}.claimed_focal_arms"),
                claimed_comparator_arms=_schema_str_tuple(
                    pm.get("claimed_comparator_arms", []), f"{p_ctx}.claimed_comparator_arms"
                ),
                claimed_quantity=_parse_quantity_json(pm["claimed_quantity"], f"{p_ctx}.claimed_quantity"),
                claimed_statistic=_schema_str(pm["claimed_statistic"], f"{p_ctx}.claimed_statistic"),
                claimed_sample_size=_schema_optional_int(
                    pm.get("claimed_sample_size"), f"{p_ctx}.claimed_sample_size"
                ),
                claimed_comparator_quantity=(
                    None
                    if comp_q_raw is None
                    else _parse_quantity_json(comp_q_raw, f"{p_ctx}.claimed_comparator_quantity")
                ),
            )
        )

    gate_raw = rec.get("prospective_gate")
    gate: ProspectiveFalsifierGate | None = None
    if gate_raw is not None:
        g_ctx = f"{ctx}.prospective_gate"
        gm = _schema_mapping(gate_raw, g_ctx)
        _schema_check_keys(
            gm,
            _GATE_KEYS,
            g_ctx,
            required=(
                "gate_id",
                "unresolved_context_axes",
                "head_to_head_arms",
                "primary_readout_and_unit",
                "quantitative_pass_threshold",
            ),
        )
        arms = _schema_str_tuple(gm["head_to_head_arms"], f"{g_ctx}.head_to_head_arms")
        gate = ProspectiveFalsifierGate(
            gate_id=_schema_str(gm["gate_id"], f"{g_ctx}.gate_id"),
            unresolved_context_axes=_schema_str_tuple(
                gm["unresolved_context_axes"], f"{g_ctx}.unresolved_context_axes"
            ),
            head_to_head_arms=arms,  # type: ignore[arg-type]
            primary_readout_and_unit=_schema_str(
                gm["primary_readout_and_unit"], f"{g_ctx}.primary_readout_and_unit"
            ),
            quantitative_pass_threshold=_schema_str(
                gm["quantitative_pass_threshold"], f"{g_ctx}.quantitative_pass_threshold"
            ),
        )

    return SynthesisClaimRecord(
        record_id=_schema_str(rec["record_id"], f"{ctx}.record_id"),
        polarity=_schema_str(rec["polarity"], f"{ctx}.polarity"),  # type: ignore[arg-type]
        target_context=_schema_context_signature(rec["target_context"], f"{ctx}.target_context"),
        supporting_tuples=_schema_str_tuple(rec.get("supporting_tuples", []), f"{ctx}.supporting_tuples"),
        counterevidence_tuples=_schema_str_tuple(
            rec.get("counterevidence_tuples", []), f"{ctx}.counterevidence_tuples"
        ),
        prose_sentences=_schema_str_tuple(rec.get("prose_sentences", []), f"{ctx}.prose_sentences"),
        typed_propositions=tuple(props),
        prospective_gate=gate,
        requests_direct_quantitative_promotion=_schema_bool(
            rec.get("requests_direct_quantitative_promotion", False),
            f"{ctx}.requests_direct_quantitative_promotion",
        ),
        attestation_sha256=_schema_optional_str(rec.get("attestation_sha256"), f"{ctx}.attestation_sha256"),
    )


def compute_graph_digest(graph: ContextEvidenceGraph) -> str:
    """Compute a deterministic RFC 8785 SHA-256 digest of a ContextEvidenceGraph."""
    payload = {
        "lattice": {
            "axis_posets": {
                ax: {elem: sorted(down) for elem, down in sorted(poset.dominates.items())}
                for ax, poset in sorted(graph.lattice.axis_posets.items())
            },
            "bridge_floor": dict(sorted(graph.lattice.bridge_floor.items())),
        },
        "studies": {sid: dict(sig.axes) for sid, sig in sorted(graph.studies.items())},
        "study_variables": {sid: sorted(vs) for sid, vs in sorted(graph.study_variables.items())},
        "arm_aliases": {arm: list(aliases) for arm, aliases in sorted(graph.arm_aliases.items())},
        "atoms": {tup: _atom_to_dict(atom) for tup, atom in sorted(graph.atoms.items())},
        "raw_mentioned_arms_by_tuple": {
            tup: list(arms) for tup, arms in sorted(graph.raw_mentioned_arms_by_tuple.items())
        },
    }
    if graph.outcome_contexts:
        payload["outcome_contexts"] = {
            tup: dict(context.axes) for tup, context in sorted(graph.outcome_contexts.items())
        }
    return sha256_canonical(payload)


def load_ceg_package_from_json(
    path_or_dict: str | Path | Mapping[str, Any], *, expected_sha256: str | None = None
) -> dict[str, Any]:
    """Load a standalone CEG JSON package into keyword arguments for `verify_ceg_package`.

    Accepts either a file path (`str` or `Path`, read via `load_json_single_read`)
    or an already-parsed mapping. Raises `CEGPackageSchemaError` on unreadable files,
    malformed JSON, duplicate keys, non-finite constants, raw JSON floats, or schema
    violations; semantic invariant failures are left to `verify_ceg_package`.
    """
    if isinstance(path_or_dict, (str, Path)):
        try:
            raw_obj, _, _ = load_json_single_read(path_or_dict, expected_sha256=expected_sha256)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise CEGPackageSchemaError(f"Failed to load CEG JSON package {str(path_or_dict)!r}: {exc}") from exc
    elif isinstance(path_or_dict, Mapping):
        if expected_sha256 is not None:
            raise CEGPackageSchemaError("An external file digest requires the original file bytes")
        raw_obj = path_or_dict
    else:
        raise CEGPackageSchemaError(
            f"Expected file path or JSON object mapping, got {type(path_or_dict).__name__}"
        )

    pkg = _schema_mapping(raw_obj, "package")
    _reject_json_floats(pkg)
    _schema_check_keys(pkg, _TOP_LEVEL_PACKAGE_KEYS, "package")

    if "schema_version" in pkg and pkg["schema_version"] is not None:
        _schema_str(pkg["schema_version"], "package.schema_version")
    if "description" in pkg and pkg["description"] is not None:
        _schema_str(pkg["description"], "package.description")
    corpus_id = _schema_str(pkg.get("corpus_id", "ceg_package"), "package.corpus_id")

    graph_section: Mapping[str, Any]
    graph_ctx: str
    if "graph" in pkg:
        top_graph_keys = sorted(
            k for k in _GRAPH_SECTION_KEYS if k != "lattice" and k in pkg
        )
        if top_graph_keys:
            raise CEGPackageSchemaError(
                f"package: specify graph fields either under 'graph' or at top level, not both ({top_graph_keys})"
            )
        graph_section = _schema_mapping(pkg["graph"], "package.graph")
        _schema_check_keys(graph_section, _GRAPH_SECTION_KEYS, "package.graph")
        graph_ctx = "package.graph"
    else:
        graph_section = pkg
        graph_ctx = "package"

    if "lattice" in pkg and "graph" in pkg and "lattice" in graph_section:
        raise CEGPackageSchemaError("package: specify 'lattice' either at top level or under 'graph', not both")
    if "lattice" in pkg:
        lattice = _parse_lattice_json(pkg["lattice"], "package.lattice")
    elif "lattice" in graph_section:
        lattice = _parse_lattice_json(graph_section["lattice"], "package.graph.lattice")
    else:
        raise CEGPackageSchemaError("package: missing required key 'lattice'")

    if "studies" not in graph_section:
        raise CEGPackageSchemaError(f"{graph_ctx}: missing required key 'studies'")
    if "atoms" not in graph_section:
        raise CEGPackageSchemaError(f"{graph_ctx}: missing required key 'atoms'")

    raw_studies = _schema_mapping(graph_section["studies"], f"{graph_ctx}.studies")
    studies: dict[str, ContextSignature] = {}
    study_variables: dict[str, set[str]] = {}
    arm_aliases: dict[str, tuple[str, ...]] = {}

    def declare_arms(sid: str, value: Any, ctx: str) -> None:
        arms = _schema_str_tuple(value, ctx)
        if not arms or len(set(arms)) != len(arms) or any(not _is_identifier(k) for k in arms):
            raise CEGPackageSchemaError(f"{ctx}: expected distinct, non-empty arm identifiers")
        if sid in study_variables and study_variables[sid] != set(arms):
            raise CEGPackageSchemaError(f"{ctx}: conflicting arm registries")
        study_variables[sid] = set(arms)

    def declare_aliases(var_id: str, aliases: Any, ctx: str) -> None:
        key = _schema_str(var_id, ctx)
        values = _schema_str_tuple(aliases, ctx)
        if key in arm_aliases and arm_aliases[key] != values:
            raise CEGPackageSchemaError(f"{ctx}: conflicting aliases for {key!r}")
        arm_aliases[key] = values

    local_aliases: dict[str, set[str]] = {}
    for sid_raw, raw_study in raw_studies.items():
        sid = _schema_str(sid_raw, f"{graph_ctx}.studies key")
        s_ctx = f"{graph_ctx}.studies.{sid}"
        s_map = _schema_mapping(raw_study, s_ctx)
        if "context" in s_map and isinstance(s_map["context"], Mapping):
            _schema_check_keys(s_map, _STUDY_OBJECT_KEYS, s_ctx, required=("context",))
            if "variables" in s_map and "study_variables" in s_map:
                raise CEGPackageSchemaError(f"{s_ctx}: specify 'variables' or 'study_variables', not both")
            studies[sid] = _schema_context_signature(s_map["context"], f"{s_ctx}.context")
            vars_key = "variables" if "variables" in s_map else "study_variables"
            if vars_key in s_map:
                declare_arms(sid, s_map[vars_key], f"{s_ctx}.{vars_key}")
            if "arm_aliases" in s_map and s_map["arm_aliases"] is not None:
                raw_sa = _schema_mapping(s_map["arm_aliases"], f"{s_ctx}.arm_aliases")
                local_aliases[sid] = set(raw_sa)
                for var_id, aliases in raw_sa.items():
                    declare_aliases(var_id, aliases, f"{s_ctx}.arm_aliases.{var_id}")
        else:
            studies[sid] = _schema_context_signature(s_map, s_ctx)

    if "study_variables" in graph_section and graph_section["study_variables"] is not None:
        raw_sv = _schema_mapping(graph_section["study_variables"], f"{graph_ctx}.study_variables")
        for sid_raw, var_list in raw_sv.items():
            sid = _schema_str(sid_raw, f"{graph_ctx}.study_variables key")
            if sid not in studies:
                raise CEGPackageSchemaError(f"{graph_ctx}.study_variables: undeclared study {sid!r}")
            declare_arms(sid, var_list, f"{graph_ctx}.study_variables.{sid}")

    for sid in studies:
        registered = study_variables.setdefault(sid, set())
        if local_aliases.get(sid, set()) - registered:
            raise CEGPackageSchemaError(f"{graph_ctx}.studies.{sid}: alias for an undeclared arm")

    if "arm_aliases" in graph_section and graph_section["arm_aliases"] is not None:
        raw_aa = _schema_mapping(graph_section["arm_aliases"], f"{graph_ctx}.arm_aliases")
        for var_id, aliases in raw_aa.items():
            declare_aliases(var_id, aliases, f"{graph_ctx}.arm_aliases.{var_id}")
    if set(arm_aliases).difference(*study_variables.values()):
        raise CEGPackageSchemaError(f"{graph_ctx}.arm_aliases: undeclared arm")

    raw_mentioned_arms: dict[str, tuple[str, ...]] = {}
    if "raw_mentioned_arms_by_tuple" in graph_section and graph_section["raw_mentioned_arms_by_tuple"] is not None:
        raw_rma = _schema_mapping(
            graph_section["raw_mentioned_arms_by_tuple"], f"{graph_ctx}.raw_mentioned_arms_by_tuple"
        )
        for tup, arms in raw_rma.items():
            raw_mentioned_arms[_schema_str(tup, f"{graph_ctx}.raw_mentioned_arms_by_tuple key")] = _schema_str_tuple(
                arms, f"{graph_ctx}.raw_mentioned_arms_by_tuple.{tup}"
            )

    def register_mentions(key: str, raw_atom: Any, default: tuple[str, ...]) -> None:
        explicit = "raw_mentioned_arms" in raw_atom
        if explicit and raw_atom["raw_mentioned_arms"] is None:
            raise CEGPackageSchemaError(f"{key}: null source-arm declaration")
        if key in raw_mentioned_arms and explicit and set(raw_mentioned_arms[key]) != set(default):
            raise CEGPackageSchemaError(f"{key}: conflicting source-arm declarations")
        arms = raw_mentioned_arms.setdefault(key, default)
        if not arms or len(set(arms)) != len(arms) or len(set(default)) != len(default):
            raise CEGPackageSchemaError(f"{key}: empty or duplicate source-arm declaration")

    atoms: dict[str, EvidenceAtom] = {}
    raw_atoms = graph_section["atoms"]
    if isinstance(raw_atoms, list):
        for idx, raw_atom in enumerate(raw_atoms):
            key, atom, default_mentioned = _parse_atom_json(raw_atom, f"{graph_ctx}.atoms[{idx}]")
            if key in atoms:
                raise CEGPackageSchemaError(f"{graph_ctx}.atoms[{idx}]: duplicate outcome_tuple {key!r}")
            atoms[key] = atom
            register_mentions(key, raw_atom, default_mentioned)
    elif isinstance(raw_atoms, Mapping):
        for tup_raw, raw_atom in raw_atoms.items():
            tup_key = _schema_str(tup_raw, f"{graph_ctx}.atoms key")
            key, atom, default_mentioned = _parse_atom_json(
                raw_atom, f"{graph_ctx}.atoms.{tup_key}", key_tuple=tup_key
            )
            atoms[key] = atom
            register_mentions(key, raw_atom, default_mentioned)
    else:
        raise CEGPackageSchemaError(
            f"{graph_ctx}.atoms: expected JSON array or object, got {type(raw_atoms).__name__}"
        )

    if set(raw_mentioned_arms) - set(atoms):
        raise CEGPackageSchemaError(f"{graph_ctx}: arm declaration for undeclared outcome")
    context_key = f"{graph_ctx}.outcome_contexts"
    raw_contexts = _schema_mapping(graph_section.get("outcome_contexts", {}), context_key)
    outcome_contexts = {
        _schema_str(tup, f"{context_key} key"): _schema_context_signature(sig, f"{context_key}.{tup}")
        for tup, sig in raw_contexts.items()
    }
    graph = ContextEvidenceGraph(
        lattice=lattice,
        outcome_contexts=outcome_contexts,
        studies=studies,
        study_variables=study_variables,
        arm_aliases=arm_aliases,
        atoms=atoms,
        raw_mentioned_arms_by_tuple=raw_mentioned_arms,
    )

    if "patch_events" in pkg and "patches" in pkg:
        raise CEGPackageSchemaError("package: specify 'patch_events' or 'patches', not both")
    raw_patches_val = pkg.get("patch_events", pkg.get("patches", []))
    patch_events = [
        _parse_patch_event_json(ev, f"package.patch_events[{i}]")
        for i, ev in enumerate(_schema_list(raw_patches_val, "package.patch_events"))
    ]

    if "claims" in pkg and "records" in pkg:
        raise CEGPackageSchemaError("package: specify 'claims' or 'records', not both")
    raw_claims_val = pkg.get("claims", pkg.get("records", []))
    records = [
        _parse_claim_json(rec, f"package.claims[{i}]")
        for i, rec in enumerate(_schema_list(raw_claims_val, "package.claims"))
    ]

    has_initial = "initial_corpus" in pkg and pkg["initial_corpus"] is not None
    has_settled = "settled_corpus" in pkg and pkg["settled_corpus"] is not None
    if has_initial and not has_settled:
        raise CEGPackageSchemaError("package: 'initial_corpus' requires 'settled_corpus'")
    if patch_events and (not has_initial or not has_settled):
        raise CEGPackageSchemaError("package: non-empty 'patch_events' requires both 'initial_corpus' and 'settled_corpus'")

    if has_settled:
        settled_corpus = _json_clone(_schema_mapping(pkg["settled_corpus"], "package.settled_corpus"))
        initial_corpus = (
            _json_clone(_schema_mapping(pkg["initial_corpus"], "package.initial_corpus"))
            if has_initial
            else _json_clone(settled_corpus)
        )
    else:
        try:
            settled_corpus = settled_corpus_from_graph(graph, corpus_id)
        except ValueError:
            # An atom with a malformed outcome_tuple cannot project into a corpus outcome;
            # leave corpus projection minimal so verify_ceg_package reports the exact I1_* code.
            settled_corpus = {
                "corpus_id": corpus_id,
                "studies": [
                    {"study_id": sid, "context": dict(graph.studies[sid].axes), "outcomes": []}
                    for sid in sorted(graph.studies)
                ],
            }
        initial_corpus = _json_clone(settled_corpus)

    section_digests: dict[str, str] | None = None
    if "section_digests" in pkg and pkg["section_digests"] is not None:
        raw_sd = _schema_mapping(pkg["section_digests"], "package.section_digests")
        section_digests = {
            _schema_str(k, "package.section_digests key"): _schema_str(v, f"package.section_digests.{k}")
            for k, v in raw_sd.items()
        }

    record_envelopes: list[dict[str, Any]] | None = None
    if "record_envelopes" in pkg and pkg["record_envelopes"] is not None:
        raw_envs = _schema_list(pkg["record_envelopes"], "package.record_envelopes")
        record_envelopes = [
            _json_clone(_schema_mapping(env, f"package.record_envelopes[{i}]"))
            for i, env in enumerate(raw_envs)
        ]

    # Validate legacy settings for compatibility, but never grant the package
    # authority to relax the caller's verification policy.
    _schema_bool(pkg.get("check_top_digests", True), "package.check_top_digests")
    pooled_policy_raw = _schema_str(pkg.get("pooled_numeral_policy", "reject"), "package.pooled_numeral_policy")
    if pooled_policy_raw not in ("reject", "permit"):
        raise CEGPackageSchemaError(
            f"package.pooled_numeral_policy: expected 'reject' or 'permit', got {pooled_policy_raw!r}"
        )

    return {
        "graph": graph,
        "initial_corpus": initial_corpus,
        "settled_corpus": settled_corpus,
        "patch_events": patch_events,
        "records": records,
        "section_digests": section_digests,
        "record_envelopes": record_envelopes,
        "check_top_digests": True,
        "pooled_numeral_policy": "reject",
    }


def verify_ceg_package_json(
    path_or_dict: str | Path | Mapping[str, Any],
    *,
    check_top_digests: bool | None = None,
    pooled_numeral_policy: PooledPolicy | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Load a JSON CEG package, run `verify_ceg_package`, and return a JSON-serializable decision."""
    pkg = load_ceg_package_from_json(path_or_dict, expected_sha256=expected_sha256)
    if check_top_digests is not None:
        pkg["check_top_digests"] = check_top_digests
    if pooled_numeral_policy is not None:
        pkg["pooled_numeral_policy"] = pooled_numeral_policy
    res = verify_ceg_package(**pkg)
    claim_decisions = [
        {
            "record_id": rep.record_id,
            "passed_all_invariants": rep.passed_all_invariants,
            "promotion_decision": rep.promotion_decision,
            "transfer_classes": dict(sorted(rep.transfer_classes.items())),
            "unresolved_axes": list(rep.unresolved_axes_union),
            "violations": list(rep.violations),
        }
        for rep in res["record_reports"]
    ]
    return {
        "reference_version": REFERENCE_VERSION,
        "external_file_digest_checked": expected_sha256 is not None,
        "decision_evidence": res["decision_evidence"],
        "commentary_verified": False,
        "review_required": True,
        "release_authorized": False,
        "passed": bool(res["passed"]),
        "violation_count": len(res["violations"]),
        "violations": list(res["violations"]),
        "claim_decisions": claim_decisions,
        "graph_digest": compute_graph_digest(pkg["graph"]),
        "studies_verified": res["studies_verified"],
        "atoms_verified": res["atoms_verified"],
        "events_verified": res["events_verified"],
        "records_verified": res["records_verified"],
        "check_top_digests": res["check_top_digests"],
        "pooled_numeral_policy": res["pooled_numeral_policy"],
        "section_digests_checked": res["section_digests_checked"],
    }


def export_decision_evidence(path: str | Path, *, expected_sha256: str) -> dict[str, Any]:
    """Read once against a supplied file lock and emit only a strict, regenerated projection.

    The caller must independently obtain the digest. It cannot establish source accuracy.
    Refuse missing verification inputs, unverified sources and partial projections.
    """
    if not isinstance(expected_sha256, str) or not re.fullmatch("[0-9a-f]{64}", expected_sha256):
        raise CEGPackageSchemaError("EXPECTED_EXTERNAL_FILE_DIGEST")
    result = verify_ceg_package_json(path, expected_sha256=expected_sha256)
    item = result["decision_evidence"]
    if not result["passed"] or item is None or not item["view"]["claims"]:
        raise CEGPackageSchemaError("HOLD_INCOMPLETE_OR_REJECTED_PACKAGE")
    for claim in item["view"]["claims"]:
        if not claim["observations"] or any(row["review_flags"] for row in claim["observations"]):
            raise CEGPackageSchemaError("HOLD_INCOMPLETE_OBSERVATION")
    return item


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ceg_reference.py",
        usage=(
            "ceg_reference.py verify <package.json> [--expected-sha256 HEX] [--evidence-only] [--structure-only] [--pooled-policy {reject,permit}] [--compact]\n"
            "       ceg_reference.py <package.json> [--expected-sha256 HEX] [--evidence-only] [--structure-only] [--pooled-policy {reject,permit}] [--compact]"
        ),
        description=(
            f"Context-Evidence Graph (CEG) reference verifier (v{REFERENCE_VERSION}). "
            "Verify a standalone JSON CEG package against invariants I1-I6 and print a structured JSON decision."
        ),
        epilog=(
            "Exit codes:\n"
            "  0  Package passed all CEG verification invariants.\n"
            "  1  Package is well-formed JSON but failed one or more CEG invariants.\n"
            "  2  CLI usage error, unreadable file, malformed JSON, or invalid package schema."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "package",
        metavar="package.json",
        help="Path to a standalone CEG JSON package (with or without leading 'verify' subcommand).",
    )
    parser.add_argument(
        "--expected-sha256",
        help="Require an external SHA-256 of the exact package file (lowercase hex).",
    )
    parser.add_argument(
        "--structure-only",
        action="store_true",
        help="Run Layer-1 structural verification only (sets check_top_digests=False).",
    )
    parser.add_argument(
        "--pooled-policy",
        choices=("reject", "permit"),
        default=None,
        help="Caller-owned pooled-citation policy (default 'reject').",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact single-line JSON instead of indented JSON.",
    )
    parser.add_argument("--evidence-only", action="store_true",
                        help="Emit only the regenerated fields, requiring --expected-sha256 and strict section locks.")
    return parser


def _cli_main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    # Accept both `ceg_reference.py verify <file.json> ...` and shorthand `ceg_reference.py <file.json> ...`.
    if args_list and args_list[0] == "verify" and (len(args_list) > 1 or not Path("verify").is_file()):
        args_list = args_list[1:]
    parser = _build_cli_parser()
    try:
        ns = parser.parse_args(args_list)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2
    try:
        if ns.evidence_only:
            if ns.structure_only or ns.pooled_policy=="permit" or not ns.expected_sha256:
                raise CEGPackageSchemaError("EVIDENCE_EXPORT_REQUIRES_EXTERNAL_DIGEST_AND_STRICT_POLICY")
            item = export_decision_evidence(ns.package, expected_sha256=ns.expected_sha256)
            print(canonical_json_bytes(item).decode("utf-8"))
            return 0
        decision = verify_ceg_package_json(
            ns.package,
            check_top_digests=False if ns.structure_only else None,
            pooled_numeral_policy=ns.pooled_policy,
            expected_sha256=ns.expected_sha256,
        )
    except CEGPackageSchemaError as exc:
        print(f"CEG_PACKAGE_SCHEMA_ERROR: {exc}", file=sys.stderr)
        return 2
    if ns.compact:
        print(json.dumps(decision, ensure_ascii=False, separators=(",", ":")))
    else:
        print(json.dumps(decision, indent=2, ensure_ascii=False))
    return 0 if decision["passed"] else 1


if __name__ == "__main__":
    sys.exit(_cli_main())
