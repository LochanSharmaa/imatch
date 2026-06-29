import hashlib, hmac
from argon2 import PasswordHasher
ph=PasswordHasher(time_cost=3,memory_cost=65536,parallelism=2)
def sha256_bytes(data: bytes): return hashlib.sha256(data).hexdigest()
def hmac_sign(data: bytes, secret: str): return hmac.new(secret.encode(),data,hashlib.sha256).hexdigest()
def hash_password(password: str): return ph.hash(password)
def verify_password(password: str, password_hash: str):
    try: return ph.verify(password_hash,password)
    except Exception: return False
