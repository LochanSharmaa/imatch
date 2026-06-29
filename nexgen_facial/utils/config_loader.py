import os, yaml
from pathlib import Path
from utils.exceptions import ValidationError
def load_yaml(path):
    p=Path(path)
    if not p.exists(): raise ValidationError(f'config not found: {path}')
    data=yaml.safe_load(p.read_text()) or {}
    if not isinstance(data, dict): raise ValidationError('config root must be mapping')
    return data
