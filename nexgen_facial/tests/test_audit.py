from security.audit_logger import AuditLogger
def test_audit(tmp_path):
    a=AuditLogger(tmp_path/'a.jsonl','s'); a.append('u','act','success','reason'); assert len(a.export())==1
