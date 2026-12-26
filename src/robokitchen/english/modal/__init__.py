"""Private RoboKitchen EN evidence recorder. Never expose private evidence to the policy."""
from .evidence import Recorder, plan
from .verify import audit
from .fields import record_surface_fields

__all__ = ["Recorder", "audit", "plan", "audit_native", "record_surface_fields"]



def audit_native(root, *, task_id=None, expected_sha256=None):
    """Read an EN cook or ops Isaac run directory without changing any raw files."""
    from .native import audit_native as read
    return read(root, task_id=task_id, expected_sha256=expected_sha256)
