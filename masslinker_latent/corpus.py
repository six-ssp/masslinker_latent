"""Build paired experimental metadata text from pinned, allowlisted source fields."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

FIELDS = ('organism', 'sample_material', 'assay_description')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def checked(path, expected):
    path = Path(path).resolve()
    if digest(path) != expected:
        raise ValueError('Pinned corpus source changed: ' + str(path))
    return path


def unique(source, description):
    result = {}
    for row in source:
        sid = row.get('sample_id', '')
        if not sid or sid in result:
            raise ValueError('Missing or repeated sample ID in ' + description)
        result[sid] = row
    return result


def material(value):
    return {'serum': 'serum', 'blood serum': 'serum', 'plasma': 'plasma',
            'blood plasma': 'plasma'}.get((value or '').strip().casefold(), '')


def describe(source, polarity):
    if polarity not in ('positive', 'negative'):
        raise ValueError('Text pairing needs a verified acquisition polarity')
    source = source or {}
    raw_species = (source.get('organism') or '').strip().casefold()
    species = 'Homo sapiens' if raw_species in ('homo sapiens', 'human', 'humans') else ''
    primary, secondary = material(source.get('material')), material(source.get('material_class'))
    if primary and secondary and primary != secondary:
        raise ValueError('Conflicting specimen matrix metadata')
    matrix = primary or secondary
    # Only recognized method terms select a controlled sentence. No filename,
    # study identifier, diagnosis or other source string is copied into text.
    assay = (source.get('assay_file') or '').replace('_', ' ').casefold()
    hilic = bool(re.search(r'(?<![a-z])hilic(?![a-z])|hydrophilic[ -]+interaction', assay))
    reverse = bool(re.search(r'reverse[d]?[ -]+phase', assay))
    liquid = bool(re.search(r'lc[ -]*ms|liquid[ -]+chromatography', assay))
    if hilic and not reverse:
        method = 'Hydrophilic interaction liquid chromatography with '
    elif reverse and not hilic:
        method = 'Reversed-phase liquid chromatography with '
    elif liquid:
        method = 'Liquid chromatography with '
    else:
        method = ''
    description = method + polarity + ' ion mode mass spectrometry'
    return dict(organism=species, sample_material=matrix, assay_description=description)


def build_corpus(dataset, local_catalog, local_sha, remote_requests, remote_sha,
                 l0_manifest, output, *, download_maps=(), project_root=None):
    dataset = Path(dataset).resolve()
    if dataset.is_dir():
        dataset = dataset / 'dataset.json'
    dataset_sha = digest(dataset)
    info = json.loads(dataset.read_text())
    used = [r for r in info['records'] if r['split'] in ('train', 'val')]
    unique(used, 'actual prepared train/val dataset')
    local_path = checked(local_catalog, local_sha)
    remote_path = checked(remote_requests, remote_sha)
    local = unique(rows(local_path), 'local catalog')
    envelope = json.loads(remote_path.read_text())
    header_path = checked(envelope['catalog_path'], envelope['catalog_sha256'])
    header = unique(rows(header_path), 'remote frozen metadata catalog')
    remote = unique(envelope['requests'], 'remote fixed requests')
    if set(local) & set(remote):
        raise ValueError('Local and remote corpus scopes overlap')
    for sid, request in remote.items():
        row = header.get(sid)
        if row is None or any(str(row.get(k, '')) != str(request.get(k, ''))
                              for k in ('study_id', 'polarity', 'source_group')):
            raise ValueError('Remote metadata/request identity differs: ' + sid)
        for key in ('archive_path', 'archive_member', 'archive_size', 'archive_mtime_ns',
                    'uncompressed_size', 'zip_crc32'):
            if key in request and str(row.get(key, '')) != str(request[key]):
                raise ValueError('Remote metadata/source identity differs: ' + sid)
    l0_path = Path(l0_manifest).resolve()
    l0 = unique(rows(l0_path), 'original L0 manifest')
    source_pairs = defaultdict(list)
    for row in local.values():
        source_pairs[(row['remote_raw_path'], row['polarity'])].append(row)
    old_paths, map_pins = {}, []
    for name in download_maps:
        path = Path(name).resolve()
        map_pins.append(dict(path=str(path), sha256=digest(path)))
        for line in path.read_text().splitlines():
            remote_raw, downloaded = line.split('\t', 1)
            key = str(Path(downloaded).resolve())
            if key in old_paths and old_paths[key] != remote_raw:
                raise ValueError('Conflicting original download mappings')
            old_paths[key] = remote_raw
    output = Path(output).resolve()
    rendered, provenance, texts = [], [], {}
    by_study = defaultdict(set)
    origins = Counter()
    for record in used:
        sid, polarity = record['sample_id'], record['polarity']
        source, origin, source_id = None, 'explicit_missing_metadata', None
        if sid in local:
            source, origin, source_id = local[sid], 'local_frozen_catalog', sid
        elif sid in remote:
            source, origin, source_id = header[sid], 'remote_frozen_catalog', sid
        elif sid in l0:
            if any(record[k] != l0[sid][k] for k in ('study_id', 'polarity', 'split')):
                raise ValueError('L0 metadata identity differs: ' + sid)
            raw = Path(l0[sid]['raw_path'])
            if not raw.is_absolute() and project_root is not None:
                raw = Path(project_root) / raw
            remote_raw = old_paths.get(str(raw.resolve()))
            matches = source_pairs.get((remote_raw, polarity), [])
            if matches:
                descriptions = [describe(r, polarity) for r in matches]
                if any(value != descriptions[0] for value in descriptions):
                    raise ValueError('Ambiguous original source metadata: ' + sid)
                source, origin, source_id = matches[0], 'original_download_source_bridge', matches[0]['sample_id']
        else:
            raise ValueError('Prepared sample outside all pinned source scopes: ' + sid)
        if source is not None:
            if source['study_id'] != record['study_id'] or source['polarity'] != polarity:
                raise ValueError('Paired metadata identity differs: ' + sid)
        values = describe(source, polarity)
        row = dict(sample_id=sid, **values)
        rendered.append(row)
        text = ' ; '.join(row[field] for field in FIELDS if row[field])
        texts[sid] = text
        by_study[record['study_id']].add(text)
        origins[origin] += 1
        provenance.append(dict(sample_id=sid, source_kind=origin, source_sample_id=source_id,
                               missing_fields=[f for f in ('organism', 'sample_material') if not row[f]],
                               acquisition_polarity=polarity))
    checked(local_path, local_sha); checked(remote_path, remote_sha)
    checked(header_path, envelope['catalog_sha256']); checked(dataset, dataset_sha)
    output.mkdir(parents=True, exist_ok=False)
    metadata = output / 'metadata_reviewed.csv'
    with metadata.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=('sample_id',) + FIELDS)
        writer.writeheader(); writer.writerows(rendered)
    with (output / 'pairing_provenance.jsonl').open('w') as stream:
        for entry in provenance:
            stream.write(json.dumps(entry) + '\n')
    audit = dict(format_version=1, dataset_id=info['dataset_id'], dataset_json_sha256=dataset_sha,
        records=len(used), text_fields=list(FIELDS), metadata_sha256=digest(metadata),
        paired_sample_ids_sha256=hashlib.sha256(json.dumps(sorted(texts)).encode()).hexdigest(),
        unique_nonempty_texts=len(set(texts.values())), empty_text_records=sum(not t for t in texts.values()),
        source_counts=dict(origins), missing_organism=sum(not r['organism'] for r in rendered),
        missing_sample_material=sum(not r['sample_material'] for r in rendered),
        field_value_counts={field: dict(Counter(r[field] for r in rendered)) for field in FIELDS},
        studies_with_constant_text=sum(len(v) == 1 for v in by_study.values()),
        study_text_diversity={k: len(v) for k, v in sorted(by_study.items())},
        source_pins=dict(local_catalog=dict(path=str(local_path), sha256=local_sha),
            remote_requests=dict(path=str(remote_path), sha256=remote_sha),
            remote_metadata=dict(path=str(header_path), sha256=envelope['catalog_sha256']),
            l0_manifest=dict(path=str(l0_path), sha256=digest(l0_path)), download_maps=map_pins),
        review=dict(method='Closed vocabulary; only canonical species/matrix and recognized assay-method terms rendered.',
            identifiers_and_labels_not_rendered=True, fields_reviewed=True,
            limitations='Repeated experimental metadata supplies technical context, not verified sample-level biology or diagnostic reports. No clinical claim or text training result is implied.'))
    (output / 'corpus_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    return audit
