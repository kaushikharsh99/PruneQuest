"""
Local hashed API key store for PruneQuest Studio's OpenAI-compatible serving
endpoints (#235). Raw `sk-pq-...` tokens are returned exactly once on creation
or rotation and only SHA-256 hashes are persisted on disk.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

API_KEY_PREFIX = "sk-pq-"
_DEFAULT_STORE_FILENAME = ".studio-api-keys.json"


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _public_record(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "key_id": record["key_id"],
        "name": record["name"],
        "prefix": record["prefix"],
        "created_at": record["created_at"],
        "last_used_at": record.get("last_used_at"),
        "revoked_at": record.get("revoked_at"),
        "active": record.get("revoked_at") is None,
    }


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ApiKeyStore:
    """Thread-safe JSON-backed store of SHA-256 hashed local serving API keys."""

    def __init__(self, store_path: Path):
        self.store_path = Path(store_path)
        self._lock = threading.Lock()

    @classmethod
    def for_runs_root(cls, runs_root: str) -> "ApiKeyStore":
        root = Path(runs_root).expanduser().resolve()
        return cls(root / _DEFAULT_STORE_FILENAME)

    def _load_locked(self) -> List[Dict[str, Any]]:
        if not self.store_path.is_file():
            return []
        try:
            payload = json.loads(self.store_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        keys = payload.get("keys")
        return keys if isinstance(keys, list) else []

    def _save_locked(self, records: List[Dict[str, Any]]) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.store_path.with_name(f".{self.store_path.name}.{uuid.uuid4().hex}.tmp")
        tmp_path.write_text(json.dumps({"schema_version": 1, "keys": records}, indent=2), encoding="utf-8")
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        os.replace(tmp_path, self.store_path)
        try:
            os.chmod(self.store_path, 0o600)
        except OSError:
            pass

    def list_keys(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [_public_record(r) for r in self._load_locked()]

    def create_key(self, name: str) -> tuple[Dict[str, Any], str]:
        clean_name = name.strip()[:80] or "Local API Key"
        raw_token = f"{API_KEY_PREFIX}{secrets.token_urlsafe(32)}"
        record: Dict[str, Any] = {
            "key_id": f"key_{uuid.uuid4().hex[:10]}",
            "name": clean_name,
            "prefix": f"{raw_token[:12]}...",
            "token_hash": _hash_token(raw_token),
            "created_at": _now_iso(),
            "last_used_at": None,
            "revoked_at": None,
        }
        with self._lock:
            records = self._load_locked()
            records.append(record)
            self._save_locked(records)
        return _public_record(record), raw_token

    def revoke_key(self, key_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            records = self._load_locked()
            for record in records:
                if record.get("key_id") == key_id:
                    if record.get("revoked_at") is None:
                        record["revoked_at"] = _now_iso()
                        self._save_locked(records)
                    return _public_record(record)
        return None

    def rotate_key(self, key_id: str) -> Optional[tuple[Dict[str, Any], str]]:
        with self._lock:
            records = self._load_locked()
            target_name: Optional[str] = None
            for record in records:
                if record.get("key_id") == key_id:
                    target_name = str(record.get("name", "Local API Key"))
                    if record.get("revoked_at") is None:
                        record["revoked_at"] = _now_iso()
                    break
            if target_name is None:
                return None

            raw_token = f"{API_KEY_PREFIX}{secrets.token_urlsafe(32)}"
            new_record: Dict[str, Any] = {
                "key_id": f"key_{uuid.uuid4().hex[:10]}",
                "name": target_name,
                "prefix": f"{raw_token[:12]}...",
                "token_hash": _hash_token(raw_token),
                "created_at": _now_iso(),
                "last_used_at": None,
                "revoked_at": None,
            }
            records.append(new_record)
            self._save_locked(records)
            return _public_record(new_record), raw_token

    def verify_bearer(self, authorization_header: Optional[str]) -> Optional[Dict[str, Any]]:
        """Validates `Authorization: Bearer sk-pq-...` in constant time."""
        if not authorization_header:
            return None
        parts = authorization_header.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None
        token = parts[1].strip()
        if not token.startswith(API_KEY_PREFIX):
            return None

        candidate_hash = _hash_token(token)
        with self._lock:
            records = self._load_locked()
            matched: Optional[Dict[str, Any]] = None
            for record in records:
                if record.get("revoked_at") is not None:
                    continue
                stored_hash = str(record.get("token_hash", ""))
                if stored_hash and hmac.compare_digest(stored_hash, candidate_hash):
                    matched = record
            if matched is None:
                return None
            matched["last_used_at"] = _now_iso()
            self._save_locked(records)
            return _public_record(matched)
