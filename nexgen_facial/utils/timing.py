from contextlib import contextmanager
import time
@contextmanager
def timer():
    result={'elapsed_ms':0.0}; start=time.perf_counter()
    try: yield result
    finally: result['elapsed_ms']=(time.perf_counter()-start)*1000
