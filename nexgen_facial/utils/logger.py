import json, logging, sys
from datetime import datetime, timezone
class JsonFormatter(logging.Formatter):
    def format(self, record): return json.dumps({'ts':datetime.now(timezone.utc).isoformat(),'level':record.levelname,'message':record.getMessage()})
def get_logger(name):
    logger=logging.getLogger(name); logger.setLevel(logging.INFO)
    if not logger.handlers:
        h=logging.StreamHandler(sys.stdout); h.setFormatter(JsonFormatter()); logger.addHandler(h)
    return logger
