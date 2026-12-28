"""Deterministic SHA-256 Merkle tree evidence manifest generator and verifier."""
from __future__ import annotations
import hashlib
import json
from typing import Any


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def merkle_root(leaf_hashes: list[str]) -> str:
    if not leaf_hashes:
        return sha256_hex(b"")
    level = list(leaf_hashes)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level: list[str] = []
        for i in range(0, len(level), 2):
            combined = (level[i] + level[i + 1]).encode("ascii")
            next_level.append(sha256_hex(combined))
        level = next_level
    return level[0]


def build_manifest(records: list[dict[str, Any]], metadata: dict[str, Any]) -> dict[str, Any]:
    leaves = [
        {"index": i, "record_id": str(r.get("id", i)), "sha256": sha256_hex(canonical_json(r))}
        for i, r in enumerate(records)
    ]
    root = merkle_root([l["sha256"] for l in leaves])
    payload = {
        "schema": "axioreth.merkle.manifest.v1",
        "issuer": "AXIORETH LTD (UK Co. No. 17652441)",
        "metadata": metadata,
        "leaf_count": len(leaves),
        "merkle_root": root,
        "leaves": leaves,
    }
    payload["manifest_sha256"] = sha256_hex(canonical_json({k: v for k, v in payload.items() if k != "manifest_sha256"}))
    return payload


def verify_manifest(manifest: dict[str, Any], records: list[dict[str, Any]]) -> bool:
    if manifest.get("leaf_count") != len(records):
        return False
    expected_leaves = [sha256_hex(canonical_json(r)) for r in records]
    actual_leaves = [l["sha256"] for l in manifest.get("leaves", [])]
    if expected_leaves != actual_leaves:
        return False
    if merkle_root(expected_leaves) != manifest.get("merkle_root"):
        return False
    expected_mhash = sha256_hex(canonical_json({k: v for k, v in manifest.items() if k != "manifest_sha256"}))
    return expected_mhash == manifest.get("manifest_sha256")
