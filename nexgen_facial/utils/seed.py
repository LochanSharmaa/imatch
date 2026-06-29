def set_deterministic_seed(seed:int=20260629):
    import os, random, numpy as np
    random.seed(seed); np.random.seed(seed); os.environ['PYTHONHASHSEED']=str(seed)
    try:
        import torch; torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except Exception: return
