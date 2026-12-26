"""Candidate structured targets; never encode values or study IDs in queries.

This module does not modify the completed MLM experiment or admit new fields.
Statistics use one value per training source, not repeated acquisitions.
"""
import math
import re
from collections import defaultdict
from statistics import mean, pstdev

FIELDS = ('age', 'sex', 'gender', 'bmi')
QUERIES = (
    'What is the age in years of the participant providing this mass spectrometry sample?',
    'What is the recorded biological sex of the participant providing this mass spectrometry sample?',
    'What is the recorded gender of the participant providing this mass spectrometry sample?',
    'What is the body mass index in kilograms per square metre of the participant providing this mass spectrometry sample?',
)


def parse_value(field, value):
    """Accept only the explicit units and categories in the reviewed corpus."""
    if field in ('sex', 'gender'):
        if value not in ('female', 'male'):
            raise ValueError('Unreviewed categorical value')
        return float(value == 'male')
    pattern = (r'([0-9]+(?:\.[0-9]+)?) (years|months)' if field == 'age'
               else r'([0-9]+(?:\.[0-9]+)?) (kg/m²)')
    if field not in ('age', 'bmi') or not isinstance(value, str):
        raise ValueError('Unknown field or missing explicit unit')
    match = re.fullmatch(pattern, value)
    if not match:
        raise ValueError('Unknown value or unit')
    number = float(match[1])
    if field == 'age' and match[2] == 'months':
        number /= 12
    if not math.isfinite(number) or number < 0 or (field == 'bmi' and number == 0):
        raise ValueError('Invalid numeric target')
    return number


def prepare_targets(records):
    """Quarantine source conflicts; fit calibration on training sources only.

    Presence is not filled across acquisitions. A constant training study/field
    is excluded from supervision, while validation keeps it for transparent
    reporting. No validation observation changes training eligibility or scales.
    """
    sources = defaultdict(list)
    seen = set()
    for record in records:
        if record['sample_id'] in seen:
            raise ValueError('Duplicate sample identity')
        seen.add(record['sample_id'])
        if record['split'] not in ('train', 'val'):
            raise ValueError('Unknown split')
        sources[(record['study_id'], record['source_group'])].append(record)
    clean = {}
    conflicts = []
    for key, rows in sources.items():
        splits = {r['split'] for r in rows}
        if len(splits) != 1:
            raise ValueError('Same source appears in training and validation')
        by_field = defaultdict(set)
        for row in rows:
            if row['auxiliary_eligible']:
                for field, value in row['reviewed_values'].items():
                    if field not in FIELDS:
                        raise ValueError('Unapproved field')
                    by_field[field].add(parse_value(field, value))
        values = {}
        for field, options in by_field.items():
            if len(options) != 1:
                conflicts.append(dict(study_id=key[0], source_group=key[1],
                                      split=rows[0]['split'], field=field,
                                      distinct_values=sorted(options)))
            else:
                values[field] = next(iter(options))
        clean[key] = dict(split=rows[0]['split'], values=values)
    groups = defaultdict(list)
    for (study, source), entry in clean.items():
        for field, value in entry['values'].items():
            groups[(entry['split'], study, field)].append(value)
    eligible_groups = {(study, field) for (split, study, field), values in groups.items()
                       if split == 'train' and len(set(values)) >= 2}
    scales = {}
    for field in FIELDS:
        values = [entry['values'][field] for (study, _), entry in clean.items()
                  if entry['split'] == 'train' and (study, field) in eligible_groups
                  and field in entry['values']]
        if values:
            scales[field] = dict(training_sources=len(values),
                                 mean=mean(values), std=pstdev(values))
    rows = []
    for record in records:
        entry = clean[(record['study_id'], record['source_group'])]
        targets = {}
        if record['auxiliary_eligible']:
            for field, value in record['reviewed_values'].items():
                if field not in entry['values'] or field not in scales:
                    continue
                if record['split'] == 'train' and (record['study_id'], field) not in eligible_groups:
                    continue
                targets[field] = parse_value(field, value)
        rows.append(dict(sample_id=record['sample_id'], study_id=record['study_id'],
                         source_group=record['source_group'], source_sha256=record['source_sha256'],
                         split=record['split'], targets=targets))
    study_fields = [dict(split=split, study_id=study, field=field,
                        sources=len(values), distinct_values=len(set(values)),
                        minimum=min(values), maximum=max(values),
                        constant=len(set(values)) == 1)
                    for (split, study, field), values in sorted(groups.items())]
    return dict(rows=rows, scales=scales, conflicts=conflicts, study_fields=study_fields,
                queries=dict(zip(FIELDS, QUERIES)),
                units=dict(age='years', bmi='kg/m²'),
                categorical_encoding=dict(female=0, male=1),
                source_key=['study_id', 'source_group'],
                clinical_diagnoses_used=False, training_started=False)
