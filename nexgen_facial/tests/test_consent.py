from compliance.consent_manager import module_complete
def test_consent_module(): assert module_complete('consent')['status']=='complete'
