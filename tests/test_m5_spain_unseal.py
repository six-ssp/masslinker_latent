"""Guards for a single-read terminal scorer, using only fabricated bytes."""
import hashlib
import subprocess
import sys
import json

import pytest

from scripts.m5_spain_unseal import validated_files


def test_refuses_changed_file_and_incomplete_receipt(tmp_path):
    p = tmp_path/"a"
    p.write_bytes(b"test")
    manifest = {"files": {"a": hashlib.sha256(p.read_bytes()).hexdigest()}}
    raw = json.dumps(manifest).encode()
    (tmp_path/"receipt").write_bytes(raw)
    pin = hashlib.sha256(raw).hexdigest()
    assert validated_files(tmp_path, "receipt", pin, ["a"]) == manifest
    for expected in (["b"], ["a", "b"]):
        with pytest.raises(ValueError):
            validated_files(tmp_path, "receipt", pin, expected)
    p.write_bytes(b"changed")
    with pytest.raises(ValueError):
        validated_files(tmp_path, "receipt", pin, ["a"])


@pytest.mark.parametrize("bad_pin", [False, True])
def test_consume_once_including_failure(tmp_path, bad_pin):
    # Run C separately from the process-wide Phase A audit hook, as in production.
    probe = """
from hashlib import sha256
from pathlib import Path
import pytest
import sys
from scripts.m5_spain_unseal import once

tmp = Path(sys.argv[1])
path = tmp/"outcomes_sealed.json"
payload = b'{"dummy":1}'
path.write_bytes(payload)
expected = sha256(payload).hexdigest()
with pytest.raises(ValueError):
    once(tmp, expected, "fake")
path.chmod(0)
if sys.argv[2] == "True":
    with pytest.raises(ValueError):
        once(tmp, "wrong", "fake")
else:
    assert once(tmp, expected, "fake") == {"dummy": 1}
with pytest.raises(FileExistsError):
    once(tmp, expected, "fake")
assert path.stat().st_mode & 0o777 == 0
"""
    subprocess.run([sys.executable, "-B", "-c", probe, str(tmp_path), str(bad_pin)], check=True)
