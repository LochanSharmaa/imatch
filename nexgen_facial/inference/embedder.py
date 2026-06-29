import hashlib, numpy as np
from utils.tensor_ops import l2_normalize_np
class DeterministicEmbedder:
    def __init__(self, embedding_dim=512): self.embedding_dim=embedding_dim
    def extract(self, image):
        seed=int.from_bytes(hashlib.sha256(np.asarray(image).tobytes()).digest()[:8],'big'); rng=np.random.default_rng(seed)
        return l2_normalize_np(rng.normal(size=self.embedding_dim).astype('float32'))
