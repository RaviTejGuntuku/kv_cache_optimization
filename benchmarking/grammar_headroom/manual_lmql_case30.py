"""Handwritten terminal checks for two hard CacheManager assertions."""
import re
from .structured_generation_session import ManualConstraintDeadEnd

_EXPIRATION_TIMEOUT = re.compile(r'^((?:-?0*\d+\.)?(?:0*)(?:2[0-3]|1[0-9]|[0-9]))(?::0*([0-5]?[0-9]))?(?::0*((?:[0-5]?[0-9])(?:\.\d{0,7})?))?$')


def check_expiration30(value, path=None):
    if not isinstance(value, str) or not value or _EXPIRATION_TIMEOUT.search(value) is None:
        raise ManualConstraintDeadEnd('pattern', path or ['cacheManagers','handles','expirationTimeout'], 'expirationTimeout does not match the original pattern')


def check_handle_oneof30(value, path=None):
    p = path or ['cacheManagers','handles']
    known = value.get('knownType')
    key = value.get('key')
    key_valid = isinstance(key, str) and len(key) >= 1
    local = known in ('SystemRuntime','Dictionary','SystemWeb','MsMemory')
    remote = known in ('Redis','Couchbase','Memcached') and 'key' in value and key_valid
    custom = isinstance(value.get('type'), str) and len(value['type']) >= 1 and ('key' not in value or key_valid)
    if sum((local, remote, custom)) != 1:
        raise ManualConstraintDeadEnd('oneOf', p, 'handle must match exactly one known/known-key/unknown branch')
