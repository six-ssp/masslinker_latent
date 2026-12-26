"""Validate historical raw-file links without trusting download timestamps."""
import hashlib
import json
from pathlib import Path
import re

SHA = re.compile(r'[0-9a-f]{64}')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_legacy_source_bindings(path=None, expected_sha256=None):
    if path is None and expected_sha256 is None:
        return {}
    if path is None or not isinstance(expected_sha256,str) or not SHA.fullmatch(expected_sha256):
        raise ValueError('Legacy source binding requires an explicit report and SHA256')
    if digest(path) != expected_sha256:
        raise ValueError('Legacy source binding report checksum differs')
    report = json.loads(Path(path).read_text())
    if report.get('status') != 'complete':
        raise ValueError('Legacy raw-file comparisons are incomplete')
    result = {}
    for row in report['records']:
        sha = row.get('source_sha256', '')
        if (not SHA.fullmatch(sha) or row.get('local_sha256') != sha or row.get('remote_sha256') != sha
                or row.get('source_unchanged') is not True or row.get('local_unchanged') is not True):
            raise ValueError('Legacy source lacks an exact unchanged raw-byte comparison')
        key = str(Path(row['encoded_path']).resolve())
        if key in result:
            raise ValueError('Legacy source binding repeats an encoding')
        result[key] = row
    return result


def validate_complete_source(identity, encoded_path, expected_xlsx_sha256, bindings=None):
    """Check artifact/encoder identity and either preserved stat or raw-byte bridge.

    Return (complete document, verified original raw SHA or None). The returned
    encoder identity remains the actual historical executable, never relabelled.
    """
    encoded_path = Path(encoded_path)
    complete_path = encoded_path.parent.parent/'complete.json'
    complete = json.loads(complete_path.read_text())
    p = complete['provenance']
    if (complete['xlsx_sha256'] != expected_xlsx_sha256
            or any(p.get(k) != v for k,v in identity['encoder'].items())):
        raise ValueError('Complete artifact/encoder provenance differs from receipt')
    if p.get('size') != identity['size'] or p.get('polarity') != identity['polarity']:
        raise ValueError('Complete source size/polarity differs from receipt')
    if p.get('mtime_ns', -1)//1_000_000_000 == identity['source_mtime_ns']//1_000_000_000:
        return complete, None
    b = (bindings or {}).get(str(encoded_path.resolve()))
    if b is None:
        raise ValueError('Historical receipt lacks verified raw source binding')
    expected = {'remote_path':identity['remote_path'],'remote_size':identity['size'],
                'remote_mtime_ns':identity['source_mtime_ns'], 'local_source':p['source'],
                'local_size':p['size'],'local_mtime_ns':p['mtime_ns'],
                'xlsx_sha256':expected_xlsx_sha256,'complete_sha256':digest(complete_path)}
    if any(b.get(k) != v for k,v in expected.items()):
        raise ValueError('Historical raw-byte comparison belongs to another source/artifact')
    return complete, b['source_sha256']
