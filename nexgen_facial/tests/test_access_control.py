import pytest
from security.access_control import Principal, require_permission
def test_access():
    require_permission(Principal('u','admin'),'admin')
    with pytest.raises(Exception): require_permission(Principal('u','read_only'),'admin')
