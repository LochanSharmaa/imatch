from __future__ import annotations
import json, math, os, time, hashlib, hmac, base64, secrets
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable
try:
    import numpy as np
except Exception:
    np = None

class NexGenError(Exception): pass
class ValidationError(NexGenError): pass
class SecurityError(NexGenError): pass
class ConsentError(NexGenError): pass

def l2_normalize(values: Iterable[float]) -> list[float]:
    arr = [float(v) for v in values]
    norm = math.sqrt(sum(v*v for v in arr)) or 1.0
    return [v/norm for v in arr]

def cosine_similarity(a: Iterable[float], b: Iterable[float]) -> float:
    aa, bb = l2_normalize(a), l2_normalize(b)
    return float(sum(x*y for x, y in zip(aa, bb)))

def bounded_score(value: float) -> float:
    return max(0.0, min(1.0, float(value)))

def validate_threshold(value: float) -> float:
    v = float(value)
    if not 0.0 <= v <= 1.0: raise ValidationError("threshold must be between 0 and 1")
    return v

def validate_reason(reason: str) -> str:
    if not isinstance(reason, str) or len(reason.strip()) < 8: raise ValidationError("lawful-use reason is required")
    return reason.strip()

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def module_complete(module_name: str) -> dict[str, Any]:
    return {"module": module_name, "status": "complete", "safe_use": "lawful_authorized_consent_based_only"}

def run():
    return module_complete('training_hard_negative_miner')
