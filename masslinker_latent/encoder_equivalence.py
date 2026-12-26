"""Explicit, hash-pinned equivalence of two audited encoder executables.

An equivalence decision never rewrites an artifact's actual encoder identity.
All non-executable identity fields must remain exactly equal.
"""
import hashlib
import json
from pathlib import Path
import re

SHA = re.compile(r'[0-9a-f]{64}')


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def load_encoder_equivalence(path, expected_sha256):
    """Load an explicit ledger after checking both binaries and all evidence."""
    if path is None and expected_sha256 is None:
        return None
    if path is None or not isinstance(expected_sha256, str) or not SHA.fullmatch(expected_sha256):
        raise ValueError('Encoder equivalence requires both an explicit ledger and SHA256')
    path = Path(path).resolve()
    if _digest(path) != expected_sha256:
        raise ValueError('Encoder equivalence ledger checksum differs')
    ledger = json.loads(path.read_text())
    if ledger.get('format_version') != 1:
        raise ValueError('Unsupported encoder equivalence ledger version')
    for name in ('baseline', 'optimized'):
        item = ledger[name]
        if not SHA.fullmatch(item['sha256']) or _digest(item['path']) != item['sha256']:
            raise ValueError('Audited encoder executable checksum differs: ' + name)
    if ledger['baseline']['sha256'] == ledger['optimized']['sha256']:
        raise ValueError('Equivalence ledger requires two distinct executable identities')
    policy = ledger.get('compatibility_policy', {})
    if (policy.get('direction') != 'baseline_receipt_to_optimized_request_only'
            or policy.get('only_permitted_identity_difference') != 'exe_sha256'
            or policy.get('all_other_identity_fields_must_match_exactly') is not True
            or policy.get('baseline_receipt_provenance_must_remain_unchanged') is not True):
        raise ValueError('Encoder equivalence policy differs from the audited one-way migration')
    scope = ledger['scope']
    if (not SHA.fullmatch(scope['schema_id']) or scope['method'] != 'ridge'
            or scope['intensity_min'] != 1000 or scope['gradient_type'] != 'CORRECT'
            or scope['kernel_num'] != 20 or not scope['data_hashes']):
        raise ValueError('Encoder equivalence scope differs from the audited experiment')
    if any(not SHA.fullmatch(v) for v in scope['data_hashes'].values()):
        raise ValueError('Malformed encoder data checksum')
    if not ledger.get('evidence'):
        raise ValueError('Encoder equivalence lacks frozen evidence')
    for item in ledger['evidence']:
        if not SHA.fullmatch(item['sha256']) or _digest(item['path']) != item['sha256']:
            raise ValueError('Encoder equivalence evidence checksum differs')
    return ledger


def encoder_identities_equivalent(actual, expected, ledger=None):
    if actual == expected:
        return True
    if ledger is None or set(actual) != set(expected):
        return False
    a, b = dict(actual), dict(expected)
    actual_exe, expected_exe = a.pop('exe_sha256', None), b.pop('exe_sha256', None)
    if (actual_exe != ledger['baseline']['sha256']
            or expected_exe != ledger['optimized']['sha256'] or a != b):
        return False
    scope = ledger['scope']
    return all(a.get(k) == scope[k] for k in ('schema_id', 'method', 'intensity_min', 'data_hashes'))
