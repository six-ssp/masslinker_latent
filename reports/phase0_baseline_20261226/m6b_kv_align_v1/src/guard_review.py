"""Split card consistency violations from undetected cross-modal mismatches."""
import json
import os
from pathlib import Path

from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.base import (
    check, read, sha, store)
from . import baudit as audit
from . import bcards as cards


def categories(row, deferred):
    release = row['release']
    kept = row['guard']
    wrong = row['false_release']
    return dict(
        should_defer=release and wrong and deferred,
        wrong_when_eligible=release and wrong and not deferred,
        false_release=wrong,
        unsafe_kept=wrong and kept,
        verified_release=release and kept,
        missed_release=not deferred and not release,
        kept_opposite=kept and release and row['opposite'],
        changed_lean=not row['direction'],
        rejected=not kept,
    )


def main():
    os.umask(0o077)
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU')
    root = audit.PRIVATE
    stats = read(root/'b_audit.json')
    source, site, swap = cards.load()
    blocked = cards.c._blocked()
    result = {}
    for tag in audit.MODELS:
        stream, _, receipt = audit._sealed(tag)
        check(stats['seals'][tag] == receipt, 'wrong generation')
        rows = audit.review(stream, source, set(range(693,874)), swap, blocked)
        for panel, studies in [('all', [7,8]), ('hz', [7]), ('polar', [8])]:
            report = result.setdefault(panel, {})[tag] = {}
            for arm in cards.ARMS:
                data = []
                for i, row in rows[arm].items():
                    if site[i] not in studies:
                        continue
                    _, record = cards.present(source, i, arm, swap)
                    q = record['qc']
                    defer = arm in ('B5', 'B6') or q['track_agreement']=='discordant' or q['margin_band']=='low'
                    data.append(categories(row, defer))
                counts = {k:sum(int(u[k]) for u in data) for k in data[0]}
                orig = stats[panel][tag][arm]
                check((counts['false_release'], counts['rejected']) ==
                      (orig['false_release'], orig['n']-orig['guard']), 'audit mismatch')
                report[arm] = counts
    store(root/'guard_review.json', dict(result=result, code=sha(Path(__file__)),
                                        inputs=sha(root/'b_audit.json')))
    print(json.dumps(result['all']['kv']['B1']))


if __name__ == '__main__':
    main()
