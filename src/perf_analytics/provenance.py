"""File identities for fixed inputs and saved projection snapshots."""
import hashlib
import json
import os
from pathlib import Path


def file_fingerprint(path):
    path = Path(path).expanduser().resolve()
    if not path.exists():
        return dict(path=str(path), exists=False)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
        after = os.fstat(stream.fileno())
    current = path.stat()
    if ((before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)
            or (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns, current.st_ctime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
        raise ValueError(f'Artifact changed while hashing: {path}')
    return dict(path=str(path), exists=True, size=after.st_size,
                mtime_ns=after.st_mtime_ns, sha256=digest.hexdigest())


def same_file_content(expected, actual):
    """SHA256 identities ignore timestamps; older records retain their original stat checks."""
    if expected.get('exists') != actual.get('exists'):
        return False
    if not expected.get('exists'):
        return True
    if expected.get('sha256') and actual.get('sha256'):
        return (expected['sha256'], expected['size']) == (actual['sha256'], actual['size'])
    return (expected.get('size'), expected.get('mtime_ns')) == (actual.get('size'), actual.get('mtime_ns'))


_CACHE = {}


def fingerprint(path):
    """Cache streaming hashes only while the full filesystem identity matches."""
    path = Path(path).expanduser().resolve()
    stat = path.stat() if path.exists() else None
    key = None if stat is None else (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    previous = _CACHE.get(str(path))
    if previous is None or previous[0] != key:
        previous = (key, file_fingerprint(path))
        _CACHE[str(path)] = previous
    return previous[1].copy()


def resolve(path, *, expected=None):
    """Normalize a local path, optionally verifying its recorded identity.

    Embedded source paths stay unchanged. After moving inputs, configure their
    new roots and rebuild projections/analysis rather than remapping old exports.
    """
    path = Path(path).expanduser().resolve()
    if expected is not None:
        if expected.get('path') and Path(expected['path']).expanduser().resolve() != path:
            raise ValueError('Artifact path differs from its recorded identity')
        if not same_file_content(expected, fingerprint(path)):
            raise ValueError(f'Artifact content changed from its recorded fingerprint: {path}')
    return path


def equivalent(left, right):
    """Compare saved batch signatures, ignoring mtimes only for matching hashes."""
    if isinstance(left, dict) and isinstance(right, dict):
        if {'path', 'exists'} <= left.keys() and {'path', 'exists'} <= right.keys():
            return resolve(left['path']) == resolve(right['path']) and same_file_content(left, right)
        return left.keys() == right.keys() and all(equivalent(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(equivalent(a, b) for a, b in zip(left, right))
    if isinstance(left, str) and isinstance(right, str):
        # Existing signatures and ordered manifests are stored as JSON strings.
        if left.startswith(('{', '[')) and right.startswith(('{', '[')):
            try:
                return equivalent(json.loads(left), json.loads(right))
            except (ValueError, TypeError):
                return left == right
        if Path(left).is_absolute() and Path(right).is_absolute():
            return resolve(left) == resolve(right)
    return left == right
