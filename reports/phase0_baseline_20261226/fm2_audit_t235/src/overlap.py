"""Local accession audit only. No spectra, clinical rows, predictions or network."""
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import xml.etree.ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
TARGET = 'MTBLS1122'
RELATED = {'MTBLS1124', 'MTBLS1129', 'MTBLS1130'}
FAMILY = {TARGET} | RELATED
ACCESSION = re.compile(r'(?<![a-z0-9])MTBLS[0-9]+', re.I)
SKIP = re.compile(r'blind|unseal|private|holdout|outcome|ST001937|ST002498|MTBLS14248|MSV000092213', re.I)
SPECTRUM = re.compile(r'\.(?:d|mzml|mzxml|mzdata|raw|wiff|wiff\.scan|baf|tdf|cdf)(?:\.gz|\.zst)?$', re.I)
ARCHIVE = re.compile(r'\.(?:zip|7z|rar|tar|tgz|tar\.gz)$', re.I)


def _ids(value):
    return {s.upper() for s in ACCESSION.findall(value)}


def _check(ok, name):
    if not ok:
        raise ValueError(name)


def _read(path, expected=None):
    raw = path.read_bytes()
    if expected:
        _check(hashlib.sha256(raw).hexdigest() == expected, path.name)
    return json.loads(raw)


def _coverage(counter):
    return {'rows': sum(counter.values()), 'studies': len(counter),
            'target': counter[TARGET], 'related': sum(counter[k] for k in RELATED)}


def _table(path, key, weight=None):
    data = Counter()
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            data[row[key].strip().upper()] += int(row[weight]) if weight else 1
    return data


def _catalog(path):
    """Look at the study-ID and study-summary fields only. Count repeated lists once."""
    direct, citations = [], set()
    terms = set()
    with ZipFile(path) as z:
        strings = [''.join(v.itertext()).strip() for v in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        for name in sorted(z.namelist()):
            if not re.fullmatch(r'xl/worksheets/sheet\d+\.xml', name):
                continue
            for row in ET.fromstring(z.read(name)).iterfind('.//{*}row'):
                cells = {c.get('r'): strings[int(c.findtext('{*}v'))] for c in row.iterfind('{*}c')
                         if c.get('t') == 's' and re.match(r'[AC]\d+$', c.get('r'))}
                index = row.get('r')
                if cells.get('A'+index, '').upper() == TARGET:
                    direct.append(Path(name).stem+'!A'+index)
                    text = re.sub('<[^>]+>', ' ', cells.get('C'+index, ''))
                    citations.update(_ids(text))
                    terms.update(re.findall(r'\b(?:tissues?|blood|serum|plasma)\b', text.lower()))
    return dict(cells=direct, cited_accessions=sorted(citations), medium_terms=sorted(terms))


def _file_index(path):
    """Historical file index. No paths or unit identifiers are returned."""
    counts = Counter()
    db = sqlite3.connect(path.resolve().as_uri()+'?immutable=1&mode=ro', uri=True)
    try:
        for (name,) in db.execute('select path from files'):
            ids = _ids(name)
            counts['paths'] += 1
            counts['target'] += int(TARGET in ids)
            counts['related'] += int(bool(RELATED & ids))
    finally:
        db.close()
    return dict(counts)


def _tree(paths):
    """Filename-only check. Never open a file, container, or sealed subdirectory."""
    todo = list(paths)
    counts = Counter()
    while todo:
        try:
            with os.scandir(todo.pop()) as entries:
                for e in entries:
                    if e.is_symlink() or e.name.startswith('.') or SKIP.search(e.name):
                        counts['pruned'] += 1
                        continue
                    is_dir = e.is_dir(follow_symlinks=False)
                    path_ids = _ids(e.path)
                    kind = ('spectrum' if SPECTRUM.search(e.name) else 'archive' if ARCHIVE.search(e.name)
                            else 'directory' if is_dir else 'other')
                    counts['examined'] += 1
                    if TARGET in path_ids:
                        counts['target_'+kind] += 1
                    if path_ids & RELATED:
                        counts['related_'+kind] += 1
                    if is_dir and kind == 'directory':
                        todo.append(e.path)
        except OSError:
            counts['errors'] += 1
    return {**{a+'_'+k: 0 for a in ('target', 'related')
               for k in ('spectrum', 'archive', 'directory', 'other')}, 'errors': 0, **counts}


def audit():
    base, repo = ROOT.parent, ROOT.parents[2]
    reports = repo/'reports'
    data = repo/'data'
    intake = base/'m5_intake_v1/catalog'
    m5 = base/'m5_candidates_v1/audit'
    catalog = repo/'MTBLS_class_final.xlsx'
    _check(hashlib.sha256(catalog.read_bytes()).hexdigest() ==
           _read(intake/'sources.json')[catalog.name], 'study workbook drift')
    directory = _catalog(catalog)
    _check(set(directory['cited_accessions']) == FAMILY, 'accession cross-references')
    hist = reports/'path_repeat_20261226/blind/history.csv'
    _check(hashlib.sha256(hist.read_bytes()).hexdigest() ==
           _read(hist.with_name('excluded.json'))['inputs'][str(hist.relative_to(repo))], 'history')
    history = _table(hist, 'study', 'acquisitions')
    source = data/'audit/uncapped_blood_inventory_20261026_v1'
    rows = _read(source/'remote_requests.json', _read(source/'results.json')['output_sha256']['remote_requests.json'])
    inventory = Counter(r['study_id'].upper() for r in rows)
    _check(len(history) == 154 and len(rows) == len({r['source_sha256'] for r in rows}) == 62807
           and history == inventory, 'historical ledger')
    main = _table(reports/'path_interval_20261226/coverage.csv', 'study', 'n')
    breast = _table(base/'breast/four/cohorts.csv', 'study', 'n')
    dev = set(main) | set(breast) | set(history)
    pins = _read(m5/'receipt.json')['pins']
    for key in ('ledger.json', 'excluded_ids.json'):
        actual = {k.upper() for k in _read(m5/key, pins['audit/'+key])}
        _check(len(dev) == 159 and actual == dev | {'ST001937', 'ST002498'}, 'M5 ledger')
    corpus = base/'fm2_corpus_v1'
    private = corpus/'private'
    receipt = _read(private/'receipt.json', '392d607b86be7b527d298e0cdd2e37d257ccb3ef7e8d2a1afc839636a7e1fd4a')
    summary, split = (_read(private/f, receipt['artifacts'][f]) for f in ('summary.json', 'split.json'))
    train, val = (set(split[k+'_studies']) for k in ('train', 'val'))
    _check(not train & val and train | val == set(summary['study']), 'corpus partition')
    panels = {'legacy': history, 'full7_hangzhou': main, 'breast': breast,
              'dev_159': Counter(dev), 'spain': Counter(['MSV000092213'])}
    for tag, groups in [('train', train), ('val', val)]:
        panels['fm2_'+tag] = Counter({k: summary['study'][k]['spectra'] for k in groups})
    for filename in ('blood_candidates_crossdisk_41351.csv', 'blood_candidates_source_reviewed_40567.csv'):
        panels[filename] = _table(data/'audit/blood_20261017'/filename, 'study_id')
    panels['conversion'] = _table(repo/'msconvert_mapping_merged.csv', 'study_id')
    return dict(catalog=directory, coverage={k: _coverage(v) for k, v in panels.items()},
                indexed=_file_index(corpus/'node01.sqlite'), local=_tree([data, reports]))


if __name__ == '__main__':
    os.umask(0o077)
    out = ROOT/'private/overlap'
    out.mkdir(exist_ok=True, parents=True)
    text = json.dumps(audit(), sort_keys=True, allow_nan=False)
    with (out/'summary.json').open('x') as f:
        print(text, file=f)
    print(text)
