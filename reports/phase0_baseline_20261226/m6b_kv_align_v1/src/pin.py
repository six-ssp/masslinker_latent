"""Recheck T2, both export sets and all original Qwen files without refitting."""
from pathlib import Path
import os

from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src import base, inputs

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT/'private'
IN_PIN = '9f4db1afc4ba746c6dc4fb61f09ec03ee28020f715656bea9c3c5c36969a9d24'
CARD_PIN = '8e4f17cd419acb3305aba40b31af55c20576fc5757f3dda935460950ce9fce5f'


def verify():
    os.umask(0o077)
    _, pins = inputs.frozen()
    manifest = base.read(base.require(base.INPUT/'manifest.json', IN_PIN))
    for name in ('real.npy', 'epoch0.npy', 'meta.npz'):
        base.require(base.INPUT/name, manifest['files'][name])
    base.require(base.LOCAL/'cards/manifest.json', CARD_PIN)
    model = base.verify_base()
    info = base.read(base.require(base.OLD/'base.json', base.BASE_SHA))
    for name, expected in info['files'].items():
        base.require(model/name, expected)
    return base.store(LOCAL/'source.json', dict(inputs=IN_PIN, cards=CARD_PIN, t2=pins,
                      model=base.BASE_SHA, release=base.M4_SHA, revision=info['revision']))


if __name__ == '__main__':
    print(verify())
