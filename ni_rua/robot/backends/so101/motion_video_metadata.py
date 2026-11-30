"""Read-only run metadata, SQLite evidence, and multi-backend usage/cost resolution for SO-101 videos.

All readers are strictly observer-only and sidecar-free (sealed WAL archives are
opened through ``open_read_store``). Missing metadata stays ``None`` and is never
guessed or fabricated.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile

BACKEND_LABELS = {
    "opencode": "OpenCode",
    "codex": "Codex",
    "claude_code": "CC",
    "cc": "CC",
    "external": "External",
}
MODEL_TOKEN_LABELS = {
    "deepseek": "DeepSeek",
    "glm": "GLM",
    "gemini": "Gemini",
    "kimi": "Kimi",
    "qwen": "Qwen",
    "gpt": "GPT",
    "claude": "Claude",
}

_RUN_MARKERS = ("effective_config.json", "events.sqlite", "agent-raw.jsonl", "summary.json", "runtime.json")


def _finite_nonneg_float(value) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str) and value.strip():
        try:
            parsed = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return parsed if math.isfinite(parsed) and parsed >= 0.0 else None


def _nonneg_int(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _read_json_dict(path: Path) -> dict | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _is_run_root(candidate: Path) -> bool:
    if not candidate.is_dir():
        return False
    for name in _RUN_MARKERS:
        marker = candidate / name
        if marker.is_file() and not marker.is_symlink():
            return True
    manifest = _read_json_dict(candidate / "manifest.json")
    return bool(manifest and ("run_id" in manifest or "episode_id" in manifest or "effective_config" in manifest))


def find_run_root(directory: Path | None) -> Path | None:
    """Locate the enclosing NI-RUA run directory for a recording directory.

    Checks bounded ancestors ``directory.parents[1:5]`` covering:
    ``<run>/videos/<id>``, ``<run>/robot/videos/<id>``, and
    ``<run>/private/robot/videos/<id>``.
    """
    if directory is None:
        return None
    for ancestor in directory.parents[1:5]:
        if _is_run_root(ancestor):
            return ancestor
    return None


def _file_sig(path: Path) -> tuple[int, int, int]:
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_size)


def _decode_sqlite_snapshot(conn: sqlite3.Connection) -> tuple[list[dict], dict[str, dict]]:
    events: list[dict] = []
    runtime_state: dict[str, dict] = {}
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

    if "events" in tables:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(events)").fetchall()}
        if "body" in columns:
            order = " ORDER BY seq" if "seq" in columns else ""
            for (body,) in conn.execute(f"SELECT body FROM events{order}").fetchall():
                if not isinstance(body, str) or not body:
                    continue
                try:
                    parsed = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    events.append(parsed)
        elif {"type", "occurred_at"} <= columns:
            extra = ", payload" if "payload" in columns else ""
            for row in conn.execute(f"SELECT type, occurred_at{extra} FROM events").fetchall():
                payload = {}
                if len(row) > 2 and isinstance(row[2], str) and row[2]:
                    try:
                        loaded = json.loads(row[2])
                        if isinstance(loaded, dict):
                            payload = loaded
                    except json.JSONDecodeError:
                        pass
                events.append({"type": row[0], "occurred_at": row[1], "payload": payload})

    if "state" in tables:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(state)").fetchall()}
        if {"kind", "id", "body"} <= columns:
            rows = conn.execute(
                "SELECT id, body FROM state WHERE kind='runtime' AND id IN ('token_accounting', 'token_usage')"
            ).fetchall()
            for state_id, body in rows:
                if not isinstance(body, str) or not body:
                    continue
                try:
                    parsed = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    runtime_state[str(state_id)] = parsed

    return events, runtime_state


def read_sqlite_snapshot(run_root: Path | None) -> tuple[list[dict], dict[str, dict]]:
    """Read ``(events, runtime_state)`` from ``<run_root>/events.sqlite`` strictly read-only without sidecars."""
    if run_root is None:
        return [], {}
    database = run_root / "events.sqlite"
    wal = run_root / "events.sqlite-wal"
    if not database.is_file() or database.is_symlink() or wal.is_symlink():
        return [], {}
    try:
        from ni_rua.core.storage.store import open_read_store
    except Exception:
        open_read_store = None

    if open_read_store is not None:
        for _ in range(3):
            try:
                with open_read_store(run_root) as store:
                    return _decode_sqlite_snapshot(store.db)
            except ValueError as err:
                if str(err) == "archived_database_changed_during_snapshot":
                    continue
                break
            except (sqlite3.Error, OSError):
                break
        return [], {}

    # Sidecar-free read-only fallback for standalone SQLite fixtures.
    if wal.exists():
        for _ in range(3):
            try:
                before = {path: _file_sig(path) for path in (database, wal)}
                with tempfile.TemporaryDirectory(prefix="ni-rua-video-events-") as temp_dir:
                    copy_root = Path(temp_dir)
                    for path in before:
                        shutil.copyfile(path, copy_root / path.name)
                    if {path: _file_sig(path) for path in (database, wal)} != before:
                        continue
                    uri = (copy_root / "events.sqlite").resolve().as_uri() + "?mode=ro"
                    conn = sqlite3.connect(uri, uri=True, timeout=2.0)
                    try:
                        conn.execute("PRAGMA query_only=ON")
                        return _decode_sqlite_snapshot(conn)
                    finally:
                        conn.close()
            except (sqlite3.Error, OSError):
                break
        return [], {}

    uri = database.resolve().as_uri() + "?mode=ro&immutable=1"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        try:
            conn.execute("PRAGMA query_only=ON")
            return _decode_sqlite_snapshot(conn)
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        return [], {}


def backend_label(backend: str) -> str:
    cleaned = str(backend).strip()
    return BACKEND_LABELS.get(cleaned.lower(), cleaned)


def model_label(model: str) -> str:
    """Prettify a raw model id, e.g. ``deepseek-v4.1-flash`` -> ``DeepSeek 4.1 Flash``."""
    raw = str(model).strip()
    if "/" in raw:
        raw = raw.rsplit("/", 1)[-1].strip()
    words: list[str] = []
    for token in raw.split("-"):
        if not token:
            continue
        low = token.lower()
        if len(low) > 1 and low[0] == "v" and low[1].isdigit():
            words.append(low[1:])
            continue
        prefix = next((k for k in MODEL_TOKEN_LABELS if low.startswith(k)), None)
        if prefix is not None:
            words.append(MODEL_TOKEN_LABELS[prefix] + low[len(prefix):])
        elif low[:1].isdigit():
            words.append(low)
        else:
            words.append(low[:1].upper() + low[1:])
    return " ".join(words) or raw


def _extract_identity_from_config(config: dict, source: str) -> tuple[str | None, str | None, str | None, str | None]:
    model_cfg = config.get("model") if isinstance(config.get("model"), dict) else {}
    agent_cfg = config.get("agent") if isinstance(config.get("agent"), dict) else {}
    model_name = model_cfg.get("name")
    if isinstance(model_name, str) and model_name.strip():
        # Config.to_dict() omits ``agent`` when it equals default AgentConfig(backend="codex").
        raw_backend = agent_cfg.get("backend")
        backend = raw_backend.strip() if isinstance(raw_backend, str) and raw_backend.strip() else "codex"
        raw_effort = model_cfg.get("effort")
        effort = raw_effort.strip() if isinstance(raw_effort, str) and raw_effort.strip() else None
        return backend, model_name.strip(), effort, source
    return None, None, None, None


def _config_identity(
    run_root: Path | None,
    *,
    config_dict: dict | None = None,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Return ``(backend, model_name, effort, source)`` from ``effective_config.json``, ``manifest.json``, or ``config_dict``."""
    if run_root is not None:
        config = _read_json_dict(run_root / "effective_config.json")
        if config is not None:
            found = _extract_identity_from_config(config, "effective_config.json")
            if found[1] is not None:
                return found

        manifest = _read_json_dict(run_root / "manifest.json")
        if manifest is not None:
            embedded = manifest.get("effective_config") if isinstance(manifest.get("effective_config"), dict) else {}
            model_cfg = embedded.get("model") if isinstance(embedded.get("model"), dict) else {}
            agent_cfg = embedded.get("agent") if isinstance(embedded.get("agent"), dict) else {}
            model_name = model_cfg.get("name") or manifest.get("model")
            if isinstance(model_name, str) and model_name.strip():
                raw_backend = agent_cfg.get("backend") or manifest.get("agent_backend")
                backend = raw_backend.strip() if isinstance(raw_backend, str) and raw_backend.strip() else "codex"
                raw_effort = model_cfg.get("effort") or manifest.get("effort")
                effort = raw_effort.strip() if isinstance(raw_effort, str) and raw_effort.strip() else None
                return backend, model_name.strip(), effort, "manifest.json"

    if isinstance(config_dict, dict):
        found = _extract_identity_from_config(config_dict, "runtime_config")
        if found[1] is not None:
            return found

    return None, None, None, None


def resolve_run_label(
    run_root: Path | None,
    *,
    model_override: str | None = None,
    label_override: str | None = None,
    config_dict: dict | None = None,
) -> dict | None:
    """Resolve the header left label ``Backend-Model-Effort`` and its source fields."""
    backend, model_name, effort, source = _config_identity(run_root, config_dict=config_dict)
    if model_name is None and run_root is not None:
        for reader, reader_source in (
            (_usage_from_agent_raw, "agent_raw.external_mcp_usage"),
            (_usage_from_driver_log, "driver_log"),
        ):
            ext = reader(run_root)
            if ext.get("model"):
                model_name = ext["model"]
                effort = effort or ext.get("effort")
                if backend is None:
                    cfg = _read_json_dict(run_root / "effective_config.json") or {}
                    raw_b = (cfg.get("agent") or {}).get("backend") if isinstance(cfg.get("agent"), dict) else None
                    backend = _clean_str(raw_b) or "external"
                source = reader_source
                break
    if label_override is not None and str(label_override).strip():
        return {
            "label": str(label_override).strip(),
            "backend": backend,
            "model": model_name,
            "effort": effort,
            "source": "explicit_label_override",
        }
    clean_model_override = str(model_override).strip() if isinstance(model_override, str) and model_override.strip() else None
    if model_name is None and clean_model_override is None:
        return None
    parts: list[str] = []
    if backend:
        parts.append(backend_label(backend))
    parts.append(clean_model_override or model_label(model_name or ""))
    if effort:
        parts.append(effort)
    return {
        "label": "-".join(parts),
        "backend": backend,
        "model": model_name,
        "effort": effort,
        "source": source or "explicit_model_override",
    }


_DRIVER_HEADER_MODEL_RE = re.compile(r"\bmodel:\s*(\S+)")
_DRIVER_HEADER_PROVIDER_RE = re.compile(r"\bprovider:\s*(\S+)")
_DRIVER_HEADER_EFFORT_RE = re.compile(r"\beffort:\s*(\S+)")
_DRIVER_REPLY_LINE_RE = re.compile(r"^\[\d+\]\s+model reply\b(.*)$")
_DRIVER_KV_RE = re.compile(r"\b([a-z_]+)=([0-9]+(?:\.[0-9]+)?)\b")


def _clean_str(value) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _build_token_breakdown(
    *,
    input_tokens: int | None = None,
    cached_input_tokens: int | None = None,
    cache_write_input_tokens: int | None = None,
    output_tokens: int | None = None,
    reasoning_output_tokens: int | None = None,
    total_tokens: int | None = None,
    max_request_input_tokens: int | None = None,
) -> dict | None:
    uncached = (
        input_tokens - cached_input_tokens
        if input_tokens is not None and cached_input_tokens is not None and cached_input_tokens <= input_tokens
        else None
    )
    hit_rate = (
        round(cached_input_tokens / input_tokens, 6)
        if input_tokens and uncached is not None
        else None
    )
    breakdown = {
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "cache_write_input_tokens": cache_write_input_tokens,
        "uncached_input_tokens": uncached,
        "output_tokens": output_tokens,
        "reasoning_output_tokens": reasoning_output_tokens,
        "total_tokens": total_tokens,
        "max_request_input_tokens": max_request_input_tokens,
        "cache_hit_rate": hit_rate,
    }
    return breakdown if any(v is not None for v in breakdown.values()) else None


def _normalize_external_usage_entry(raw: dict) -> dict | None:
    if not isinstance(raw, dict):
        return None
    inp = _nonneg_int(raw.get("input_tokens"))
    cached = _nonneg_int(raw.get("cached_input_tokens", raw.get("cached_tokens")))
    cw = _nonneg_int(raw.get("cache_write_input_tokens", raw.get("cache_write_tokens")))
    out = _nonneg_int(raw.get("output_tokens"))
    reas = _nonneg_int(raw.get("reasoning_output_tokens", raw.get("reasoning_tokens")))
    tot = _nonneg_int(raw.get("total_tokens"))
    if tot is None and inp is not None and out is not None:
        tot = inp + out
    max_req = _nonneg_int(raw.get("max_request_input_tokens"))
    cost = _finite_nonneg_float(raw.get("cost_usd", raw.get("cost")))
    currency = _clean_str(raw.get("currency")) or ("USD" if cost is not None else None)
    model = _clean_str(raw.get("model"))
    provider = _clean_str(raw.get("provider"))
    effort = _clean_str(raw.get("effort"))
    scope = _clean_str(raw.get("scope"))
    if scope not in ("turn", "cumulative"):
        scope = "turn"
    if all(v is None for v in (inp, cached, cw, out, reas, tot, cost, model, provider, effort)):
        return None
    return {
        "scope": scope,
        "model": model,
        "provider": provider,
        "effort": effort,
        "input_tokens": inp,
        "cached_input_tokens": cached,
        "cache_write_input_tokens": cw,
        "output_tokens": out,
        "reasoning_output_tokens": reas,
        "total_tokens": tot,
        "max_request_input_tokens": max_req,
        "cost_usd": cost,
        "currency": currency,
    }


def _aggregate_external_usage_entries(entries: list[dict], *, source_label: str) -> dict:
    empty = dict(
        total_tokens=None,
        cost_usd=None,
        currency=None,
        tokens_source=None,
        cost_source=None,
        model=None,
        provider=None,
        effort=None,
        token_breakdown=None,
    )
    if not entries:
        return empty

    model = None
    provider = None
    effort = None
    for entry in entries:
        if entry.get("model"):
            model = entry["model"]
        if entry.get("provider"):
            provider = entry["provider"]
        if entry.get("effort"):
            effort = entry["effort"]

    cumulative = [e for e in entries if e.get("scope") == "cumulative"]
    if cumulative:
        last = cumulative[-1]
        max_req = last.get("max_request_input_tokens")
        if max_req is None:
            turn_inputs = [e["input_tokens"] for e in entries if e.get("scope") == "turn" and e.get("input_tokens") is not None]
            if turn_inputs:
                max_req = max(turn_inputs)
        breakdown = _build_token_breakdown(
            input_tokens=last.get("input_tokens"),
            cached_input_tokens=last.get("cached_input_tokens"),
            cache_write_input_tokens=last.get("cache_write_input_tokens"),
            output_tokens=last.get("output_tokens"),
            reasoning_output_tokens=last.get("reasoning_output_tokens"),
            total_tokens=last.get("total_tokens"),
            max_request_input_tokens=max_req,
        )
        total_tokens = last.get("total_tokens")
        cost_usd = last.get("cost_usd")
        currency = last.get("currency") if cost_usd is not None else None
        return {
            "total_tokens": total_tokens,
            "cost_usd": cost_usd,
            "currency": currency,
            "tokens_source": source_label if total_tokens is not None else None,
            "cost_source": source_label if cost_usd is not None else None,
            "model": model,
            "provider": provider,
            "effort": effort,
            "token_breakdown": breakdown,
        }

    def sum_strict(key: str) -> int | None:
        vals = [e.get(key) for e in entries]
        return sum(vals) if vals and all(v is not None for v in vals) else None

    inp = sum_strict("input_tokens")
    cached = sum_strict("cached_input_tokens")
    cw = sum_strict("cache_write_input_tokens")
    out = sum_strict("output_tokens")
    reas = sum_strict("reasoning_output_tokens")
    tot = sum_strict("total_tokens")
    if tot is None and inp is not None and out is not None:
        tot = inp + out
    req_inputs = [e["input_tokens"] for e in entries if e.get("input_tokens") is not None]
    max_req = max(req_inputs) if len(req_inputs) == len(entries) and req_inputs else None
    costs = [e.get("cost_usd") for e in entries]
    cost_usd = sum(costs) if costs and all(v is not None for v in costs) else None
    currencies = {e.get("currency") or "USD" for e in entries if e.get("cost_usd") is not None}
    if len(currencies) > 1:
        cost_usd = None
        currency = None
    else:
        currency = next(iter(currencies), "USD") if cost_usd is not None else None

    breakdown = _build_token_breakdown(
        input_tokens=inp,
        cached_input_tokens=cached,
        cache_write_input_tokens=cw,
        output_tokens=out,
        reasoning_output_tokens=reas,
        total_tokens=tot,
        max_request_input_tokens=max_req,
    )
    return {
        "total_tokens": tot,
        "cost_usd": cost_usd,
        "currency": currency,
        "tokens_source": source_label if tot is not None else None,
        "cost_source": source_label if cost_usd is not None else None,
        "model": model,
        "provider": provider,
        "effort": effort,
        "token_breakdown": breakdown,
    }


def _usage_from_driver_log(run_root: Path | None) -> dict:
    """Extract cumulative tokens, cache stats, model identity, and optional cost from ``driver.log``."""
    empty = dict(
        total_tokens=None,
        cost_usd=None,
        currency=None,
        tokens_source=None,
        cost_source=None,
        model=None,
        provider=None,
        effort=None,
        token_breakdown=None,
    )
    if run_root is None:
        return empty
    log_path = run_root / "driver.log"
    if not log_path.is_file() or log_path.is_symlink():
        return empty

    model = None
    provider = None
    effort = None
    entries: list[dict] = []
    try:
        with log_path.open(encoding="utf-8", errors="replace") as handle:
            for idx, line in enumerate(handle):
                stripped = line.strip()
                if idx < 5 and stripped.startswith("model:"):
                    m_mod = _DRIVER_HEADER_MODEL_RE.search(stripped)
                    m_prov = _DRIVER_HEADER_PROVIDER_RE.search(stripped)
                    m_eff = _DRIVER_HEADER_EFFORT_RE.search(stripped)
                    if m_mod:
                        model = m_mod.group(1)
                    if m_prov:
                        provider = m_prov.group(1)
                    if m_eff:
                        effort = m_eff.group(1)
                    continue
                m_reply = _DRIVER_REPLY_LINE_RE.match(stripped)
                if not m_reply:
                    continue
                kv: dict[str, int | float] = {}
                for key, val in _DRIVER_KV_RE.findall(m_reply.group(1)):
                    kv[key] = float(val) if "." in val else int(val)
                if not kv:
                    continue
                entry = _normalize_external_usage_entry({
                    "scope": "turn",
                    "model": model,
                    "provider": provider,
                    "effort": effort,
                    **kv,
                })
                if entry is not None:
                    entries.append(entry)
    except OSError:
        return empty

    if not entries:
        return {**empty, "model": model, "provider": provider, "effort": effort}
    return _aggregate_external_usage_entries(entries, source_label="driver_log")


def _usage_from_agent_raw(run_root: Path | None) -> dict:
    """Extract cumulative tokens & provider-reported cost from ``agent-raw.jsonl`` (OpenCode / Claude Code / MCP)."""
    empty = dict(
        total_tokens=None,
        cost_usd=None,
        currency=None,
        tokens_source=None,
        cost_source=None,
        model=None,
        provider=None,
        effort=None,
        token_breakdown=None,
    )
    if run_root is None:
        return empty
    raw_path = run_root / "agent-raw.jsonl"
    if not raw_path.is_file() or raw_path.is_symlink():
        return empty

    opencode_sessions: dict[str, dict] = {}
    claude_results: dict[str, dict] = {}
    mcp_usage_entries: list[dict] = []
    try:
        with raw_path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                # Fast substring pre-check skips megabytes of base64 MCP tool results without JSON parsing.
                has_opencode = '"session.usage.updated"' in line
                has_claude = '"ResultMessage"' in line
                has_mcp_usage = '"notifications/ni_rua/usage"' in line or '"ni_rua/usage"' in line
                if not has_opencode and not has_claude and not has_mcp_usage:
                    continue
                try:
                    outer = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(outer, dict):
                    continue
                message = outer.get("message")
                if not isinstance(message, dict):
                    continue
                if has_opencode and message.get("type") == "session.usage.updated":
                    data = message.get("data")
                    if isinstance(data, dict):
                        sid = str(data.get("sessionID") or "__default__")
                        opencode_sessions[sid] = data
                elif has_claude and message.get("_type") == "ResultMessage":
                    sid = str(message.get("session_id") or "__default__")
                    claude_results[sid] = message
                elif has_mcp_usage:
                    method = message.get("method")
                    params = message.get("params") if isinstance(message.get("params"), dict) else None
                    raw_usage = None
                    if method == "notifications/ni_rua/usage" and params is not None:
                        raw_usage = params
                    elif method == "tools/call" and params is not None:
                        meta = params.get("_meta")
                        if isinstance(meta, dict) and isinstance(meta.get("ni_rua/usage"), dict):
                            raw_usage = meta["ni_rua/usage"]
                    entry = _normalize_external_usage_entry(raw_usage) if raw_usage is not None else None
                    if entry is not None:
                        mcp_usage_entries.append(entry)
    except OSError:
        return empty

    if opencode_sessions:
        total_tokens = 0
        tokens_known = True
        cost_total = 0.0
        cost_known = True
        inp_sum = 0
        cached_sum = 0
        cw_sum = 0
        out_sum = 0
        reas_sum = 0
        for data in opencode_sessions.values():
            tokens = data.get("tokens")
            if not isinstance(tokens, dict):
                tokens_known = False
            else:
                cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}
                fields = (
                    tokens.get("input"),
                    tokens.get("output"),
                    tokens.get("reasoning"),
                    cache.get("read"),
                    cache.get("write"),
                )
                if any(v is not None and _nonneg_int(v) is None for v in fields):
                    tokens_known = False
                else:
                    in_v, out_v, reas_v, cr_v, cw_v = (int(v or 0) for v in fields)
                    total_tokens += in_v + out_v + reas_v + cr_v + cw_v
                    inp_sum += in_v + cr_v + cw_v
                    cached_sum += cr_v
                    cw_sum += cw_v
                    out_sum += out_v + reas_v
                    reas_sum += reas_v
            parsed_cost = _finite_nonneg_float(data.get("cost"))
            if parsed_cost is not None:
                cost_total += parsed_cost
            else:
                cost_known = False
        breakdown = (
            _build_token_breakdown(
                input_tokens=inp_sum,
                cached_input_tokens=cached_sum,
                cache_write_input_tokens=cw_sum,
                output_tokens=out_sum,
                reasoning_output_tokens=reas_sum,
                total_tokens=total_tokens,
            )
            if tokens_known
            else None
        )
        return {
            **empty,
            "total_tokens": total_tokens if tokens_known else None,
            "cost_usd": cost_total if cost_known else None,
            "currency": "USD" if cost_known else None,
            "tokens_source": "agent_raw.opencode_session_usage" if tokens_known else None,
            "cost_source": "agent_raw.opencode_session_usage" if cost_known else None,
            "token_breakdown": breakdown,
        }

    if claude_results:
        total_tokens = 0
        tokens_known = True
        cost_total = 0.0
        cost_known = True
        inp_sum = 0
        cached_sum = 0
        cw_sum = 0
        out_sum = 0
        for message in claude_results.values():
            parsed_cost = _finite_nonneg_float(message.get("total_cost_usd"))
            if parsed_cost is not None:
                cost_total += parsed_cost
            else:
                cost_known = False
            model_usage = message.get("model_usage")
            if isinstance(model_usage, dict) and model_usage:
                for entry in model_usage.values():
                    if not isinstance(entry, dict):
                        tokens_known = False
                        continue
                    fields = (
                        entry.get("inputTokens"),
                        entry.get("outputTokens"),
                        entry.get("cacheReadInputTokens"),
                        entry.get("cacheCreationInputTokens"),
                    )
                    if any(v is not None and _nonneg_int(v) is None for v in fields):
                        tokens_known = False
                    else:
                        in_v, out_v, cr_v, cw_v = (int(v or 0) for v in fields)
                        total_tokens += in_v + out_v + cr_v + cw_v
                        inp_sum += in_v + cr_v + cw_v
                        cached_sum += cr_v
                        cw_sum += cw_v
                        out_sum += out_v
            else:
                tokens_known = False
        breakdown = (
            _build_token_breakdown(
                input_tokens=inp_sum,
                cached_input_tokens=cached_sum,
                cache_write_input_tokens=cw_sum,
                output_tokens=out_sum,
                total_tokens=total_tokens,
            )
            if tokens_known
            else None
        )
        return {
            **empty,
            "total_tokens": total_tokens if tokens_known else None,
            "cost_usd": cost_total if cost_known else None,
            "currency": "USD" if cost_known else None,
            "tokens_source": "agent_raw.claude_result_message" if tokens_known else None,
            "cost_source": "agent_raw.claude_result_message" if cost_known else None,
            "token_breakdown": breakdown,
        }

    if mcp_usage_entries:
        return _aggregate_external_usage_entries(mcp_usage_entries, source_label="agent_raw.external_mcp_usage")

    return empty


def _extract_accounting_record(
    token_accounting: dict | None,
    token_usage: dict | None,
    *,
    source_prefix: str,
) -> dict:
    total_tokens = None
    tokens_source = None
    cost_value = None
    currency = None
    cost_source = None
    cost_from_provider = False
    token_breakdown = None

    if isinstance(token_accounting, dict):
        tokens = token_accounting.get("tokens")
        if isinstance(tokens, dict):
            parsed_total = _nonneg_int(tokens.get("total_tokens"))
            if parsed_total is not None:
                total_tokens = parsed_total
                tokens_source = f"{source_prefix}.token_accounting"
            token_breakdown = _build_token_breakdown(
                input_tokens=_nonneg_int(tokens.get("input_tokens")),
                cached_input_tokens=_nonneg_int(tokens.get("cached_input_tokens")),
                cache_write_input_tokens=_nonneg_int(tokens.get("cache_write_input_tokens")),
                output_tokens=_nonneg_int(tokens.get("output_tokens")),
                reasoning_output_tokens=_nonneg_int(tokens.get("reasoning_output_tokens")),
                total_tokens=parsed_total,
            )
        provider_reported = token_accounting.get("provider_reported")
        if isinstance(provider_reported, dict) and provider_reported.get("status") == "complete":
            parsed_cost = _finite_nonneg_float(provider_reported.get("amount"))
            if parsed_cost is not None:
                cost_value = parsed_cost
                raw_cur = provider_reported.get("currency")
                currency = raw_cur.strip() if isinstance(raw_cur, str) and raw_cur.strip() else "USD"
                cost_source = f"{source_prefix}.provider_reported"
                cost_from_provider = True
        if cost_value is None:
            estimate = token_accounting.get("rate_card_estimate")
            if isinstance(estimate, dict) and estimate.get("status") == "complete":
                parsed_cost = _finite_nonneg_float(estimate.get("total"))
                if parsed_cost is not None:
                    cost_value = parsed_cost
                    raw_cur = estimate.get("currency")
                    currency = raw_cur.strip() if isinstance(raw_cur, str) and raw_cur.strip() else "USD"
                    cost_source = f"{source_prefix}.rate_card_estimate"

    if total_tokens is None and isinstance(token_usage, dict):
        total_block = token_usage.get("total")
        if isinstance(total_block, dict):
            parsed_total = _nonneg_int(total_block.get("total_tokens"))
            if parsed_total is not None:
                total_tokens = parsed_total
                tokens_source = f"{source_prefix}.token_usage"
            if token_breakdown is None:
                token_breakdown = _build_token_breakdown(
                    input_tokens=_nonneg_int(total_block.get("input_tokens")),
                    cached_input_tokens=_nonneg_int(total_block.get("cached_input_tokens")),
                    cache_write_input_tokens=_nonneg_int(total_block.get("cache_write_input_tokens")),
                    output_tokens=_nonneg_int(total_block.get("output_tokens")),
                    reasoning_output_tokens=_nonneg_int(total_block.get("reasoning_output_tokens")),
                    total_tokens=parsed_total,
                    max_request_input_tokens=_nonneg_int(token_usage.get("max_request_input_tokens")),
                )

    return {
        "total_tokens": total_tokens,
        "cost_usd": cost_value,
        "currency": currency,
        "tokens_source": tokens_source,
        "cost_source": cost_source,
        "cost_from_provider": cost_from_provider,
        "token_breakdown": token_breakdown,
    }


def _usage_from_external_events(events: list[dict] | None) -> dict:
    empty = dict(
        total_tokens=None,
        cost_usd=None,
        currency=None,
        tokens_source=None,
        cost_source=None,
        model=None,
        provider=None,
        effort=None,
        token_breakdown=None,
    )
    if not events:
        return empty
    entries: list[dict] = []
    for event in events:
        if not isinstance(event, dict) or event.get("type") != "agent.external_usage_reported":
            continue
        payload = event.get("payload")
        entry = _normalize_external_usage_entry(payload) if isinstance(payload, dict) else None
        if entry is not None:
            entries.append(entry)
    if not entries:
        return empty
    return _aggregate_external_usage_entries(entries, source_label="events_sqlite.external_usage_reported")


def _estimate_cost_from_price_card(
    *,
    state: dict[str, dict],
    summary: dict | None,
    events: list[dict] | None,
    model_hint: str | None,
    extra_usage: dict | None = None,
    price_card=None,
    use_fallback_price_card: bool = True,
) -> tuple[float | None, str | None, str | None]:
    """Compute reference cost using an explicit or locally defined fallback price card when API billing is absent."""
    if price_card is None and not use_fallback_price_card:
        return None, None, None
    from ni_rua.core.usage import (
        account_usage,
        discover_fallback_price_card,
        observed_max_request_input_tokens,
    )

    card, source_kind = discover_fallback_price_card(
        explicit=price_card,
        strict_local=False,
    )
    if card is None or source_kind is None:
        return None, None, None

    candidates: list[tuple[dict | None, dict | None]] = [
        (state.get("token_accounting"), state.get("token_usage")),
        (
            summary.get("token_accounting") if isinstance(summary, dict) else None,
            summary.get("token_usage") if isinstance(summary, dict) else None,
        ),
    ]
    if isinstance(extra_usage, dict) and isinstance(extra_usage.get("token_breakdown"), dict):
        tb = dict(extra_usage["token_breakdown"])
        # OpenAI-compatible APIs do not charge/report separate cache-write tokens; when cached_input_tokens
        # is explicitly reported and cache_write_input_tokens was omitted, treat writes as 0 for reference pricing.
        if tb.get("cached_input_tokens") is not None and tb.get("cache_write_input_tokens") is None:
            tb["cache_write_input_tokens"] = 0
        candidates.append((
            {"model": extra_usage.get("model"), "provider": extra_usage.get("provider"), "tokens": tb},
            {"total": tb, "max_request_input_tokens": tb.get("max_request_input_tokens")},
        ))

    for accounting, token_usage in candidates:
        tokens = None
        if isinstance(accounting, dict) and isinstance(accounting.get("tokens"), dict):
            tokens = accounting["tokens"]
        elif isinstance(token_usage, dict) and isinstance(token_usage.get("total"), dict):
            tokens = token_usage["total"]
        if not isinstance(tokens, dict):
            continue
        model = (accounting.get("model") if isinstance(accounting, dict) else None) or model_hint
        provider = accounting.get("provider") if isinstance(accounting, dict) else None
        thread_id = (
            (accounting.get("thread_id") if isinstance(accounting, dict) else None)
            or (token_usage.get("thread_id") if isinstance(token_usage, dict) else None)
        )
        mcw = (
            (accounting.get("model_context_window") if isinstance(accounting, dict) else None)
            or (token_usage.get("model_context_window") if isinstance(token_usage, dict) else None)
        )
        max_req_in = token_usage.get("max_request_input_tokens") if isinstance(token_usage, dict) else None
        if max_req_in is None and events:
            max_req_in = observed_max_request_input_tokens(events, thread_id=thread_id)
        snapshot = {
            "total": tokens,
            "model_context_window": mcw,
            "max_request_input_tokens": max_req_in,
            "thread_id": thread_id,
        }
        estimated = account_usage(snapshot, model=model, provider=provider, price_card=card).get("rate_card_estimate")
        if isinstance(estimated, dict) and estimated.get("status") == "complete":
            parsed_cost = _finite_nonneg_float(estimated.get("total"))
            if parsed_cost is not None:
                raw_cur = estimated.get("currency")
                currency = raw_cur.strip() if isinstance(raw_cur, str) and raw_cur.strip() else "USD"
                version = card.get("version")
                label = f"{source_kind}:{version}" if isinstance(version, str) and version.strip() else source_kind
                return parsed_cost, currency, label
    return None, None, None


def resolve_run_usage(
    run_root: Path | None,
    *,
    runtime_state: dict[str, dict] | None = None,
    events: list[dict] | None = None,
    model_hint: str | None = None,
    price_card=None,
    use_fallback_price_card: bool = True,
) -> dict:
    """Resolve cumulative ``(total_tokens, cost_usd, currency)`` and cache stats across all backends.

    Works both while a gateway run is still live (using ``agent-raw.jsonl``,
    ``events.sqlite`` runtime state / external usage events, or ``driver.log``
    before ``summary.json`` exists) and offline on sealed archives (also
    consulting ``summary.json``). Never sums across different accounting sources
    and never guesses missing values. When native API/CLI billing feedback is
    absent, an explicit ``price_card``, ``NI_RUA_PRICE_CARD``, a local override
    (``configs/pricing/price-card.local.json`` or ``~/.config/ni-rua/price-card.json``),
    or the repository default ``configs/pricing/price-card.json`` provides a
    labelled reference estimate.
    """
    raw_usage = _usage_from_agent_raw(run_root)
    if raw_usage["total_tokens"] is not None and raw_usage["cost_usd"] is not None:
        return {
            "total_tokens": raw_usage["total_tokens"],
            "cost_usd": raw_usage["cost_usd"],
            "currency": raw_usage["currency"],
            "tokens_source": raw_usage["tokens_source"],
            "cost_source": raw_usage["cost_source"],
            "token_breakdown": raw_usage.get("token_breakdown"),
        }

    state = runtime_state
    loaded_events = events
    if (state is None or loaded_events is None) and run_root is not None:
        snap_events, snap_state = read_sqlite_snapshot(run_root)
        if state is None:
            state = snap_state
        if loaded_events is None:
            loaded_events = snap_events
    state = state or {}

    sqlite_usage = _extract_accounting_record(
        state.get("token_accounting"),
        state.get("token_usage"),
        source_prefix="events_sqlite",
    )
    ext_event_usage = _usage_from_external_events(loaded_events)

    summary = _read_json_dict(run_root / "summary.json") if run_root is not None else None
    summary_usage = (
        _extract_accounting_record(
            summary.get("token_accounting"),
            summary.get("token_usage"),
            source_prefix="summary",
        )
        if summary is not None
        else dict(
            total_tokens=None,
            cost_usd=None,
            currency=None,
            tokens_source=None,
            cost_source=None,
            cost_from_provider=False,
            token_breakdown=None,
        )
    )

    driver_usage = _usage_from_driver_log(run_root)

    tokens = raw_usage["total_tokens"]
    tokens_source = raw_usage["tokens_source"]
    token_breakdown = raw_usage.get("token_breakdown")
    extra_for_pricing = raw_usage if raw_usage.get("token_breakdown") is not None else None

    if tokens is None:
        if sqlite_usage["total_tokens"] is not None:
            tokens, tokens_source = sqlite_usage["total_tokens"], sqlite_usage["tokens_source"]
            token_breakdown = sqlite_usage.get("token_breakdown")
        elif summary_usage["total_tokens"] is not None:
            tokens, tokens_source = summary_usage["total_tokens"], summary_usage["tokens_source"]
            token_breakdown = summary_usage.get("token_breakdown")
        elif ext_event_usage["total_tokens"] is not None:
            tokens, tokens_source = ext_event_usage["total_tokens"], ext_event_usage["tokens_source"]
            token_breakdown = ext_event_usage.get("token_breakdown")
            extra_for_pricing = ext_event_usage
        elif driver_usage["total_tokens"] is not None:
            tokens, tokens_source = driver_usage["total_tokens"], driver_usage["tokens_source"]
            token_breakdown = driver_usage.get("token_breakdown")
            extra_for_pricing = driver_usage

    cost = raw_usage["cost_usd"]
    currency = raw_usage["currency"]
    cost_source = raw_usage["cost_source"]
    has_provider_cost = cost is not None

    if cost is None:
        if sqlite_usage["cost_usd"] is not None and (price_card is None or sqlite_usage["cost_from_provider"]):
            cost, currency, cost_source = (
                sqlite_usage["cost_usd"],
                sqlite_usage["currency"],
                sqlite_usage["cost_source"],
            )
            has_provider_cost = sqlite_usage["cost_from_provider"]
        elif summary_usage["cost_usd"] is not None and (price_card is None or summary_usage["cost_from_provider"]):
            cost, currency, cost_source = (
                summary_usage["cost_usd"],
                summary_usage["currency"],
                summary_usage["cost_source"],
            )
            has_provider_cost = summary_usage["cost_from_provider"]
        elif ext_event_usage["cost_usd"] is not None:
            cost, currency, cost_source = (
                ext_event_usage["cost_usd"],
                ext_event_usage["currency"],
                ext_event_usage["cost_source"],
            )
            has_provider_cost = True
        elif driver_usage["cost_usd"] is not None:
            cost, currency, cost_source = (
                driver_usage["cost_usd"],
                driver_usage["currency"],
                driver_usage["cost_source"],
            )
            has_provider_cost = True

    if not has_provider_cost and (price_card is not None or (cost is None and use_fallback_price_card)):
        est_cost, est_currency, est_source = _estimate_cost_from_price_card(
            state=state,
            summary=summary,
            events=loaded_events,
            model_hint=model_hint,
            extra_usage=extra_for_pricing,
            price_card=price_card,
            use_fallback_price_card=use_fallback_price_card,
        )
        if est_cost is not None:
            cost, currency, cost_source = est_cost, est_currency, est_source

    return {
        "total_tokens": tokens,
        "cost_usd": cost,
        "currency": currency,
        "tokens_source": tokens_source,
        "cost_source": cost_source,
        "token_breakdown": token_breakdown,
    }


def resolve_header_metadata(
    directory: Path | None,
    *,
    run_dir: Path | None = None,
    model_override: str | None = None,
    label_override: str | None = None,
    tokens_override: int | None = None,
    cost_override: float | None = None,
    currency_override: str | None = None,
    include_header: bool = True,
    runtime_state: dict[str, dict] | None = None,
    events: list[dict] | None = None,
    config_dict: dict | None = None,
    price_card=None,
    use_fallback_price_card: bool = True,
) -> dict | None:
    """Resolve complete header band metadata for one recording, or ``None`` when unavailable/disabled."""
    if not include_header:
        return None
    resolved_run_root = Path(run_dir).expanduser() if run_dir is not None else find_run_root(directory)
    label_info = resolve_run_label(
        resolved_run_root,
        model_override=model_override,
        label_override=label_override,
        config_dict=config_dict,
    )
    usage_info = resolve_run_usage(
        resolved_run_root,
        runtime_state=runtime_state,
        events=events,
        model_hint=label_info["model"] if label_info is not None else None,
        price_card=price_card,
        use_fallback_price_card=use_fallback_price_card,
    )
    total_tokens = usage_info["total_tokens"]
    tokens_source = usage_info["tokens_source"]
    parsed_tok_ov = _nonneg_int(tokens_override)
    if parsed_tok_ov is not None:
        total_tokens = parsed_tok_ov
        tokens_source = "explicit_override"

    cost_usd = usage_info["cost_usd"]
    currency = usage_info["currency"]
    cost_source = usage_info["cost_source"]
    parsed_cost_ov = _finite_nonneg_float(cost_override)
    if parsed_cost_ov is not None:
        cost_usd = parsed_cost_ov
        currency = _clean_str(currency_override) or currency or "USD"
        cost_source = "explicit_override"

    if (
        label_info is None
        and total_tokens is None
        and cost_usd is None
    ):
        return None
    summary = {
        "label": label_info["label"] if label_info is not None else "NI-RUA",
        "backend": label_info["backend"] if label_info is not None else None,
        "model": label_info["model"] if label_info is not None else None,
        "effort": label_info["effort"] if label_info is not None else None,
        "total_tokens": total_tokens,
        "cost_usd": cost_usd,
        "currency": currency,
        "tokens_source": tokens_source,
        "cost_source": cost_source,
    }
    breakdown = usage_info.get("token_breakdown")
    if isinstance(breakdown, dict):
        if breakdown.get("cached_input_tokens") is not None:
            summary["cached_input_tokens"] = breakdown["cached_input_tokens"]
        if breakdown.get("uncached_input_tokens") is not None:
            summary["uncached_input_tokens"] = breakdown["uncached_input_tokens"]
        if breakdown.get("cache_hit_rate") is not None:
            summary["cache_hit_rate"] = breakdown["cache_hit_rate"]
    return summary
