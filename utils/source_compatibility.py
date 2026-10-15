"""Narrow source-fingerprint upgrade for the audited output-path migration.

An alias is allowed only against the complete, exact post-migration source
inventory. Any later change to computation, dependencies or these helpers
disables the aliases until another explicit audit is recorded. Raw archived
artifacts are never rewritten. Existing protocol/model/split checks still run.
"""

import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def migration_record():
    path = Path(__file__).resolve().parents[1] / "configs" / "output_path_compatibility.json"
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_path_only_sources(previous, current):
    record = migration_record()
    if current != record["current_sources"]:
        return previous
    upgraded = dict(previous)
    for name, old_digest in record["previous_sources"].items():
        if upgraded.get(name) == old_digest:
            upgraded[name] = current[name]
    for name in record["added_sources"]:
        if name not in upgraded:
            upgraded[name] = current[name]
    return upgraded
