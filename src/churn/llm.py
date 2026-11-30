"""LLM access for the retention layer: plain requests, a Claude Code client, a versioned cache.

A request is plain data: system prompt, user prompt, JSON schema of the answer and model.
The cache stores the answer of each request under a hash of that data, as sorted JSON lines
committed to the repository. The whole pipeline therefore replays without any login or API
key: in CI, in the online demo and for anyone who clones the repository (decision D-023).

The only live client runs the unmodified Claude Code CLI in print mode with the account
holder's own Claude subscription (``claude -p --json-schema``), on their own machine.
Another provider would be another class with a ``complete`` method.
"""

import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "low"
# What the model receives besides our prompts, part of the cache key. Claude Code always adds
# the account's email address; user settings (and so ~/.claude/CLAUDE.md) are left out.
GENERATION_CONTEXT = "claude-code print mode, --setting-sources=project,local, empty cwd"


@dataclass(frozen=True, eq=False)
class LLMRequest:
    system: str
    user: str
    schema: dict
    model: str = DEFAULT_MODEL
    effort: str = DEFAULT_EFFORT
    # Labels for humans reading the cache (customer, cutoff, attempt): not part of the key.
    tag: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        """Hash of everything that can change the answer."""
        payload = {"model": self.model, "effort": self.effort, "context": GENERATION_CONTEXT}
        payload |= {"system": self.system, "user": self.user, "schema": self.schema}
        text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LLMResponse:
    text: str  # the JSON answer
    model: str
    usage: dict = field(default_factory=dict)
    cached: bool = False


class LLMError(RuntimeError):
    """The model gave no usable answer (CLI missing, not logged in, refusal, timeout...)."""


class CacheMiss(LLMError):
    """Replay-only mode and the request is not in the cache."""


class LLMClient(Protocol):
    def complete(self, request: LLMRequest) -> LLMResponse: ...


@dataclass
class ClaudeCodeClient:
    """Runs ``claude -p`` with the user's own Claude login (no API key).

    No built-in tools, MCP servers, slash commands or saved session; no user settings, and
    an empty temporary working directory, so that no CLAUDE.md reaches the prompt (see
    GENERATION_CONTEXT). The answer is the ``structured_output`` field, validated against
    the schema.
    """

    timeout_s: float = 300.0
    attempts: int = 3
    executable: str = "claude"

    def command(self, request: LLMRequest) -> list[str]:
        return [
            self.executable,
            "-p",
            "--output-format",
            "json",
            "--model",
            request.model,
            "--effort",
            request.effort,
            "--system-prompt",
            request.system,
            "--json-schema",
            json.dumps(request.schema),
            "--tools",
            "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--setting-sources=project,local",
        ]

    def complete(self, request: LLMRequest) -> LLMResponse:
        # The CLI refuses to start when CLAUDECODE says it runs inside another of its sessions.
        env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
        error = "no attempt"
        for attempt in range(self.attempts):
            if attempt:
                time.sleep(10 * attempt)  # rate limits and transient errors
            with tempfile.TemporaryDirectory() as empty_dir:
                try:
                    done = subprocess.run(
                        self.command(request),
                        input=request.user,  # the prompt goes through stdin
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_s,
                        cwd=empty_dir,
                        env=env,
                        check=False,
                    )
                except FileNotFoundError as exc:
                    raise LLMError(f"Claude Code CLI not found: {self.executable}") from exc
                except subprocess.TimeoutExpired:
                    error = f"timeout after {self.timeout_s:.0f} s"
                    continue
            try:
                payload = json.loads(done.stdout)
            except json.JSONDecodeError:
                error = f"exit {done.returncode}: {(done.stderr or done.stdout).strip()[:300]}"
                continue
            if payload.get("is_error") or "structured_output" not in payload:
                error = f"{payload.get('subtype')}: {str(payload.get('result'))[:300]}"
                continue
            usage = payload.get("usage") or {}
            return LLMResponse(
                text=json.dumps(payload["structured_output"], ensure_ascii=False),
                model=request.model,
                usage={
                    "input_tokens": sum(
                        usage.get(k, 0)
                        for k in (
                            "input_tokens",
                            "cache_creation_input_tokens",
                            "cache_read_input_tokens",
                        )
                    ),
                    "output_tokens": usage.get("output_tokens", 0),
                    "duration_ms": payload.get("duration_ms"),
                },
            )
        raise LLMError(error)


class ResponseCache:
    """Answers keyed by request hash, saved as JSON lines in a stable order (readable diffs)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self._entries[entry["key"]] = entry

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> dict | None:
        with self._lock:
            return self._entries.get(key)

    def put(self, request: LLMRequest, response: LLMResponse) -> None:
        entry = {
            "key": request.key,
            **request.tag,
            "model": response.model,
            "effort": request.effort,
            "answer": json.loads(response.text),
            "usage": response.usage,
        }
        with self._lock:
            self._entries[request.key] = entry

    def archive_unused(self, keys: set[str], archive: Path) -> int:
        """Move the answers no request asked for (e.g. after a prompt change) to ``archive``.

        Kept, not deleted, so that earlier prompt versions stay auditable. Returns how many.
        """
        with self._lock:
            stale = [self._entries.pop(k) for k in sorted(set(self._entries) - keys)]
        if stale:
            old = ResponseCache(archive)
            for entry in stale:
                old._entries[entry["key"]] = entry
            old.save()
        return len(stale)

    def save(self) -> Path:
        with self._lock:
            entries = sorted(
                self._entries.values(),
                key=lambda e: (
                    str(e.get("cutoff_date", "")),
                    int(e.get("customer_id", 0)),
                    int(e.get("attempt", 0)),
                    e["key"],
                ),
            )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Key order kept as received: a retry prompt quotes the previous answer verbatim,
            # so re-ordering its keys would change the retry's hash and break the replay.
            lines = [json.dumps(e, ensure_ascii=False) for e in entries]
            self.path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return self.path


@dataclass
class CachedClient:
    """Answers from the cache; asks ``live`` only for missing requests (if there is one)."""

    cache: ResponseCache
    live: LLMClient | None = None  # None: replay only, no login or key needed
    used: set[str] = field(default_factory=set)  # keys asked for, hit or miss

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.used.add(request.key)
        entry = self.cache.get(request.key)
        if entry is not None:
            text = json.dumps(entry["answer"], ensure_ascii=False)
            return LLMResponse(text, entry["model"], entry.get("usage", {}), cached=True)
        if self.live is None:
            raise CacheMiss(f"not in the LLM cache: {request.key[:12]}")
        response = self.live.complete(request)
        self.cache.put(request, response)
        return response
