#!/usr/bin/env python3
"""Compare window-level RBF fits across intensity thresholds on a local manifest."""
import base64
import xml.etree.ElementTree as ET
import zlib
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

NS = "{http://psi.hupo.org/ms/mzml}"


def parse_ms1(path, polarity):
    """iterparse mzML → [(rt_seconds, mz_array, inten_array)]，只留 MS1+指定极性。
    与 wrapper filter_ms1 同口径（显式 MS level、极性、RT，拒绝 Numpress）。"""
    numpress = {"MS:1002312", "MS:1002313", "MS:1002314", "MS:1002746", "MS:1002747", "MS:1002748"}
    pos_want = polarity == "positive"
    scans = []
    for event, elem in ET.iterparse(path, events=("end",)):
        if elem.tag != f"{NS}spectrum":
            continue
        cv = {c.get("accession"): c for c in elem.iter(f"{NS}cvParam")}
        if cv.get("MS:1000511") is None or cv.get("MS:1000511").get("value") != "1":
            elem.clear(); continue
        pos, neg = "MS:1000130" in cv, "MS:1000129" in cv
        if pos == neg or pos != pos_want:
            elem.clear(); continue
        rt_cv = cv.get("MS:1000016")
        if rt_cv is None:
            elem.clear(); continue
        rt = float(rt_cv.get("value"))
        if (rt_cv.get("unitAccession") or rt_cv.get("unitName") or "") in ("UO:0000031", "minute", "min"):
            rt *= 60.0
        mz = inten = None
        for arr in elem.iter(f"{NS}binaryDataArray"):
            accs = {c.get("accession") for c in arr.iter(f"{NS}cvParam")}
            if accs & numpress:
                raise ValueError("Numpress")
            b64 = arr.find(f"{NS}binary")
            if b64 is None or not (b64.text or "").strip():
                continue
            data = base64.b64decode(b64.text)
            if "MS:1000574" in accs:
                data = zlib.decompress(data)
            dtype = np.float64 if "MS:1000523" in accs else np.float32
            values = np.frombuffer(data, dtype=dtype)
            if "MS:1000515" in accs:
                inten = values
            elif "MS:1000514" in accs:
                mz = values
        if mz is not None and inten is not None and len(mz) == len(inten):
            scans.append((rt, mz.astype(np.float64), inten.astype(np.float64)))
        elem.clear()
    return scans



REPO = Path(__file__).resolve().parents[1]
PROTON = 1.007825  # 与 C++ 一致
THRESHOLDS = (1000.0, 100.0, 0.0)
GROUP_THRESHOLDS = {'always_signal': 1000.0, 'gained@100': 100.0, 'gained@0': 0.0}


def trace_shape(y):
    """Consecutive *recorded* scans, not peak duration or proof of signal identity."""
    nonzero = np.asarray(y) > 0
    current = longest = 0
    for present in nonzero:
        current = current + 1 if present else 0
        longest = max(longest, current)
    return int(nonzero.sum()), longest


def fit_r2(params, times, target):
    """Evaluate the RBF at the actual scan times; no intermediate plotting grid."""
    predicted = rbf_curve(params, times)
    ss_tot = float(np.square(target - target.mean()).sum())
    if ss_tot == 0:
        return None
    return 1 - float(np.square(predicted - target).sum()) / ss_tot


def unique_window_count(wins, compounds):
    return len({(lo, hi) for cid, lo, hi in wins if cid in compounds})


def load_windows(polarity, compounds):
    wins = []
    d = PROTON if polarity == 'positive' else -PROTON
    with Path(compounds).open(encoding='utf-8-sig', newline='') as fh:
        for row in csv.DictReader(fh):
            lo, hi = float(row['mz_min']), float(row['mz_max'])
            wins.append((row['id'], lo + d, hi + d))
    return wins


def extract(scans, wins, thr):
    n_win = len(wins)
    y = np.zeros((len(scans), n_win))
    for k, (rt, mz, inten) in enumerate(scans):
        order = np.argsort(mz)
        mz_s, in_s = mz[order], inten[order]
        for j, (_, lo, hi) in enumerate(wins):
            # Match the C++ strict comparisons: mz > lo and mz < hi.
            a, b = np.searchsorted(mz_s, lo, side='right'), np.searchsorted(mz_s, hi)
            if b > a:
                seg = in_s[a:b]
                y[k, j] = seg[seg > thr].sum()
    return y


def load_xlsx_params(mzml_path, enc_dir, threshold, polarity):
    for done in Path(enc_dir, 'encoded').glob('*/complete.json'):
        c = json.load(open(done))
        provenance = c['provenance']
        if Path(provenance['source']).resolve() == Path(mzml_path).resolve():
            # Old encodings without this field used the hard-coded 1000 threshold.
            if float(provenance.get('intensity_min', 1000.0)) != threshold:
                raise ValueError(f'Threshold provenance mismatch: {done}')
            if provenance['polarity'] != polarity:
                raise ValueError(f'Polarity provenance mismatch: {done}')
            from openpyxl import load_workbook
            wb = load_workbook(done.parent / 'sample/sample.xlsx', read_only=True)
            params = {}
            for sheet in wb.sheetnames:
                rows = list(wb[sheet].iter_rows(values_only=True))
                if not rows or not rows[0]:
                    continue
                header, data = rows[0], [r for r in rows[1:] if r[0] is not None]
                for i, name in enumerate(header):
                    m = re.match(r'(.+)_([A-Z]\d+)_(weights|centers|sigmas)', str(name))
                    if m:
                        d = params.setdefault(m.group(2), {})
                        d[{'weights': 'w', 'centers': 'c', 'sigmas': 's'}[m.group(3)]] = \
                            [r[i] or 0.0 for r in data[:20]]
            wb.close()
            return params
    raise FileNotFoundError(f'No completed encoding for {mzml_path} in {enc_dir}')


def rbf_curve(p, t):
    w = np.array(p.get('w', [])); c = np.array(p.get('c', [])); s = np.array(p.get('s', []))
    if not len(w) or not (len(w) == len(c) == len(s)):
        raise ValueError('RBF weights, centers and sigmas must have equal nonempty lengths')
    if not all(np.isfinite(a).all() for a in (w, c, s)):
        raise ValueError('Nonfinite RBF parameters')
    if np.any((s <= 0) & (w != 0)):
        raise ValueError('Nonzero RBF component with nonpositive sigma')
    k = len(w)
    y = np.zeros_like(t)
    for i in range(k):
        if s[i] > 0:
            y += w[i] * np.exp(-(t - c[i]) ** 2 / (2 * s[i] ** 2))
    return y


def analyze_sample(mzml, pol, enc_dirs, compounds):
    wins = load_windows(pol, compounds)
    scans = parse_ms1(mzml, pol)
    rt = np.array([s[0] for s in scans])
    t = (rt - rt[0]) / rt[-1] * 1800.0
    # 各档非零窗口集合与轨迹
    nonzero, traces = {}, {}
    for thr in THRESHOLDS:
        y = extract(scans, wins, thr)
        traces[thr] = y
        nonzero[thr] = {cid for j, (cid, _, _) in enumerate(wins) if y[:, j].sum() > 0}
    always = nonzero[1000.0]
    gained100 = nonzero[100.0] - nonzero[1000.0]
    gained0 = nonzero[0.0] - nonzero[100.0]
    # 拟合质量按类别
    groups = {'always_signal': always, 'gained@100': gained100, 'gained@0': gained0}
    stats = {}
    for gname, cids in groups.items():
        r2s, spiks, counts, consecutive = [], [], [], []
        threshold = GROUP_THRESHOLDS[gname]
        target_traces = traces[threshold]
        params = load_xlsx_params(mzml, enc_dirs[threshold], threshold, pol)
        for cid in sorted(cids):
            j = [i for i, (c, _, _) in enumerate(wins) if c == cid][0]
            yv = target_traces[:, j]
            if yv.sum() <= 0:
                continue
            spik = float(yv.max() / yv.sum())  # 单扫描质量占比
            spiks.append(spik)
            count, longest = trace_shape(yv)
            counts.append(count)
            consecutive.append(longest)
            if cid not in params:
                raise ValueError(f'Missing RBF parameters for {cid} at threshold {threshold}')
            score = fit_r2(params[cid], t, yv)
            if score is not None:
                r2s.append(score)
        stats[gname] = {
            'target_and_encoding_threshold': threshold,
            'n_compound_entries': len(cids),
            'n_unique_mz_windows': unique_window_count(wins, cids),
            'median_r2': float(np.median(r2s)) if r2s else None,
            'r2_n': len(r2s),
            'median_spikiness': float(np.median(spiks)) if spiks else None,
            'median_nonzero_scan_count': float(np.median(counts)) if counts else None,
            'median_longest_nonzero_run_scans': float(np.median(consecutive)) if consecutive else None,
        }
    return {'nonzero_compound_counts': {str(int(t)): len(nonzero[t]) for t in THRESHOLDS},
            'nonzero_unique_window_counts': {str(int(t)): unique_window_count(wins, nonzero[t]) for t in THRESHOLDS},
            'groups': stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=REPO)
    parser.add_argument('--compounds', type=Path, default=Path('encoder/data/compounds.csv'),
                        help='Local window table with id, mz_min and mz_max. Paths are relative to --repo.')
    parser.add_argument('--encoded-root', type=Path, default=Path('data'),
                        help='Local directory containing encoded_thr1000, encoded_thr100 and encoded_thr0')
    parser.add_argument('--manifest', type=Path, default=Path('data/manifest.csv'))
    parser.add_argument('--output', type=Path, default=Path('runs/thresholds.json'))
    args = parser.parse_args()
    root = args.repo.resolve()
    output = root / args.output
    if output.exists():
        raise FileExistsError(f'Choose a new audit output path: {output}')
    with (root / args.manifest).open(encoding='utf-8-sig') as fh:
        mani = list(csv.DictReader(fh))
    enc_dirs = {thr: root / args.encoded_root / f'encoded_thr{int(thr)}' for thr in THRESHOLDS}
    report = {}
    agg = defaultdict(list)
    for r in mani:
        res = analyze_sample(root / r['raw_path'], r['polarity'], enc_dirs, root / args.compounds)
        report[r['sample_id']] = res
        for g, s in res['groups'].items():
            agg[(r['study_id'], g)].append(s)
        print(f"{r['sample_id']}: 非零化合物条目 {res['nonzero_compound_counts']}; "
              f"独立窗口 {res['nonzero_unique_window_counts']}", flush=True)
    # 聚合表
    print('\n===== 聚合(按研究×窗口类别) =====')
    summary = {}
    for (study, g), items in sorted(agg.items()):
        r2 = [s['median_r2'] for s in items if s['median_r2'] is not None]
        sp = [s['median_spikiness'] for s in items if s['median_spikiness'] is not None]
        wd = [s['median_nonzero_scan_count'] for s in items if s['median_nonzero_scan_count'] is not None]
        run = [s['median_longest_nonzero_run_scans'] for s in items if s['median_longest_nonzero_run_scans'] is not None]
        nw = sum(s['n_compound_entries'] for s in items)
        row = {'compound_sample_pairs': nw,
               'unique_window_sample_pairs': sum(s['n_unique_mz_windows'] for s in items),
               'median_r2_across_samples': float(np.median(r2)) if r2 else None,
               'median_spikiness': float(np.median(sp)) if sp else None,
               'median_nonzero_scan_count_across_samples': float(np.median(wd)) if wd else None,
               'median_longest_nonzero_run_scans_across_samples': float(np.median(run)) if run else None}
        summary[f'{study}/{g}'] = row
        print(f"{study}/{g:<13} 化合物条目与样本配对数{nw:>5}  R^2中位={row['median_r2_across_samples']}"
              f"  单扫描强度占比={row['median_spikiness']}  非零扫描数={row['median_nonzero_scan_count_across_samples']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'audit_version': 2, 'per_sample': report, 'summary': summary,
                               'metric_weighting': 'compound entries (same-window aliases retained); unique counts reported separately',
                               'summary_aggregation': 'median of per-sample medians, not pooled-window median',
                               'r2_evaluation': 'matching threshold, direct evaluation at original scan times',
                               'thresholds': [int(t) for t in THRESHOLDS],
                               'limitation': '无QC一致性证据; 连续扫描与强度占比不能确证代谢峰或噪声'}, indent=2), encoding='utf-8')
    print(f'\n→ {output}')


if __name__ == '__main__':
    main()
