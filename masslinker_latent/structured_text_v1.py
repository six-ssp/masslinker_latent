"""Conservative rendering of explicitly reviewed demographics, without IDs.

No diagnostic, stage, outcome, history, treatment or arbitrary free-text field
is rendered. Age unit is read next to its actual TSV column, never inferred
from plausibility. Sex and gender keep their deposited field semantics.
"""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re

EXACT = re.compile(r'(?:(?:Factor Value|Characteristics|Comment)\[\s*)?'
                   r'(age|sex|gender|bmi|body mass index)\s*\]?$', re.I)
YEARS = {'year', 'years', 'yr', 'yrs'}
MONTHS = {'month', 'months'}
BMI_UNITS = {'kilogram per square meter', 'kilogram per square metre', 'kg/m2',
             'kg/m^2', 'kg/m²', 'kg m-2', 'kg m^-2'}


def number(value):
    # Ranges, categories, explicit inequalities and numeric missing codes are not
    # interpreted. One decimal place reduces accidental precision identifiers.
    if not re.fullmatch(r'\d+(?:\.\d+)?', str(value).strip()):
        return None
    try:
        d = Decimal(str(value).strip())
    except InvalidOperation:
        return None
    if not d.is_finite():
        return None
    result = format(d.quantize(Decimal('.1'), rounding=ROUND_HALF_UP), 'f')
    return result[:-2] if result.endswith('.0') else result


def render(fields):
    """fields: sequence of (original field title, original value, attached unit)."""
    accepted = {}; rejected = []
    for title, raw, unit in fields:
        match = EXACT.fullmatch(title.strip())
        if not match:
            continue
        kind = match.group(1).lower(); value = str(raw).strip(); unit = str(unit).strip().lower()
        key = kind; normalized = None
        if kind in {'sex', 'gender'}:
            normalized = {'male':'male','m':'male','female':'female','f':'female'}.get(value.lower())
        elif kind == 'age':
            numeric = number(value)
            if numeric is not None and Decimal(numeric) > 0:
                if unit in YEARS: normalized = numeric+' years'
                elif unit in MONTHS: normalized = numeric+' months'
        elif kind in {'bmi','body mass index'}:
            key = 'bmi'; numeric = number(value)
            if numeric is not None and Decimal(numeric)>0 and unit in BMI_UNITS:
                normalized = numeric+' kg/m²'
        if normalized is None:
            if value.lower() not in {'','na','n/a','nan','none','unknown','-'}:
                rejected.append(dict(field=title, reason='unrecognized_value_or_missing_explicit_unit'))
            continue
        if key in accepted and accepted[key] != normalized:
            raise ValueError('Conflicting reviewed field values: '+key)
        accepted[key] = normalized
    # Conflicting sex/gender values need explicit review, not silent merging.
    if 'sex' in accepted and 'gender' in accepted and accepted['sex'] != accepted['gender']:
        raise ValueError('Recorded sex/gender differ; explicit review required')
    labels = {'age':'Reported age', 'sex':'Recorded sex', 'gender':'Recorded gender', 'bmi':'Reported BMI'}
    text = ' '.join(labels[k]+': '+accepted[k]+'.' for k in ['age','sex','gender','bmi'] if k in accepted)
    return text, accepted, rejected


def ordered_fields(header, row):
    """TSV can repeat Unit columns; DictReader would silently keep only one."""
    result = []
    for i,title in enumerate(header):
        if not EXACT.fullmatch(title.strip()):
            continue
        unit = ''
        for j in range(i+1,len(header)):
            if header[j].startswith(('Factor Value','Characteristics','Comment','Source Name','Sample Name')):
                break
            if header[j].strip().lower() == 'unit':
                unit = row[j] if j<len(row) else ''; break
        result.append((title,row[i] if i<len(row) else '',unit))
    return result
