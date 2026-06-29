import pytest
from security.encryption import generate_key_b64, encrypt_bytes, decrypt_bytes
def test_encryption():
    k=generate_key_b64(); p=encrypt_bytes(b'x',k); assert decrypt_bytes(p,k)==b'x'
def test_wrong_key():
    p=encrypt_bytes(b'x',generate_key_b64())
    with pytest.raises(Exception): decrypt_bytes(p,generate_key_b64())
