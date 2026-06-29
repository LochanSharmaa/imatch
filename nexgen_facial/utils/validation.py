import re
from pathlib import Path
from utils.exceptions import ValidationError
IDENTITY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{1,127}$")
def validate_identity_id(identity_id: str) -> str:
    if not isinstance(identity_id, str) or not IDENTITY_RE.fullmatch(identity_id): raise ValidationError("invalid identity_id")
    return identity_id
def validate_threshold(value: float) -> float:
    v=float(value)
    if not 0 <= v <= 1: raise ValidationError("threshold must be between 0 and 1")
    return v
def validate_request_reason(reason: str) -> str:
    if not isinstance(reason, str) or len(reason.strip()) < 8: raise ValidationError("lawful-use reason required")
    return reason.strip()
def validate_image_path(path: str) -> Path:
    p=Path(path)
    if not p.exists() or p.suffix.lower() not in {'.jpg','.jpeg','.png','.webp'}: raise ValidationError("valid image path required")
    if p.stat().st_size > 8*1024*1024: raise ValidationError("image exceeds 8MB")
    return p
