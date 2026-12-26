"""Compare measured relative readings with paired technical error estimates."""

import numpy as np


def compare_coordinates(names, requested, values, areas, isotopes, reference_errors):
    """Use one simultaneous error band for all pairs in the requested set."""
    if len(requested) != 4 or len(set(requested)) != 4:
        raise ValueError('Give four different panel coordinate names')
    index = {name: i for i, name in enumerate(names)}
    if any(name not in index for name in requested):
        raise ValueError('Unknown panel coordinate: ' + next(name for name in requested if name not in index))
    columns = np.array([index[name] for name in requested])
    measured = values[columns]
    error = reference_errors[:, columns]
    if len(error) < 2 or not np.isfinite(error).all() or not np.isfinite(measured).all():
        raise ValueError('The comparison requires finite readings and paired technical references')
    # The range is the largest difference between any two errors in the same specimen.
    band = float(np.quantile(np.ptp(error, axis=1), .90, method='higher'))
    sites = [dict(coordinate=name, observed=bool(areas[j] > 0), isotope_support=bool(isotopes[j]),
                  relative_log_reading=float(values[j]) if areas[j] > 0 else None)
             for name, j in zip(requested, columns, strict=True)]
    report = dict(coordinates=sites, difference_band=band, technical_pairs=len(error),
                  gap_to_next=None, leading_coordinate=None, verification_required=[])
    if not (areas[columns] > 0).all():
        report['status'] = 'incomplete_measurement'
        report['verification_required'] = [row['coordinate'] for row in sites if not row['observed']]
        return report
    ranked = np.argsort(-measured, kind='stable')
    leader, second = ranked[:2]
    gap = float(measured[leader] - measured[second])
    report['gap_to_next'] = gap
    if gap <= band:
        report['status'] = 'within_technical_band'
        report['verification_required'] = [requested[j] for j in ranked if measured[leader] - measured[j] <= band]
    else:
        report['status'] = 'separated_at_technical_band'
        report['leading_coordinate'] = requested[leader]
        report['verification_required'] = [requested[leader], requested[second]]
    return report


def comparison_conclusion(comparison, language):
    if language == 'zh':
        statements = {'incomplete_measurement': '至少一项在本针未观测到信号，最高项待核验',
                      'within_technical_band': '前两项读数差落在技术误差带内，最高项待核验',
                      'separated_at_technical_band': f"{comparison['leading_coordinate']} 的相对读数最高"}
    else:
        statements = {'incomplete_measurement': 'The highest reading is unresolved because at least one coordinate was not observed',
                      'within_technical_band': 'The highest reading is unresolved because the gap is within the technical error band',
                      'separated_at_technical_band': f"{comparison['leading_coordinate']} has the highest relative reading"}
    return statements[comparison['status']]


def comparison_evidence(comparison, language):
    conclusion = comparison_conclusion(comparison, language)
    coordinate_values = ', '.join(f"{r['coordinate']}={r['relative_log_reading']:.8g}"
                                  for r in comparison['coordinates'] if r['observed'])
    verification = ', '.join(comparison['verification_required'])
    if language == 'zh':
        return (f"{conclusion}。已观测的相对对数读数为 {coordinate_values or '无'}。"
                f'复核原峰积分和采集范围，重点查看 {verification}。')
    return (f"{conclusion}. Observed relative log readings are {coordinate_values or 'unavailable'}. "
            f'Check original peak integration and acquisition coverage for {verification}.')
