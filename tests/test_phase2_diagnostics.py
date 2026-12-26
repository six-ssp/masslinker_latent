"""Regression checks for phase-2 audit conclusions, without cloud raw data."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest


def load_script(relative):
    path = Path(__file__).resolve().parents[1] / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_audit_compares_matching_threshold_and_counts_aliases(monkeypatch, tmp_path):
    audit = load_script('scripts/signal_thresholds.py')
    # Two compound IDs describe one physical window. Lowering the threshold
    # changes its trajectory, although it is already nonzero at 1000.
    compounds = tmp_path / 'compounds.csv'
    compounds.write_text('id,mz_min,mz_max\nC1,1.0,1.1\nC2,1.0,1.1\n', encoding='utf-8')
    wins = audit.load_windows('positive', compounds)
    assert len(wins) == 2
    assert wins[0][1] == pytest.approx(1.0 + audit.PROTON)
    assert audit.load_windows('negative', compounds)[0][1] == pytest.approx(1.0 - audit.PROTON)
    scans = [(float(i), np.array([1.05 + audit.PROTON]), np.array([v]))
             for i, v in enumerate([200., 2000., 300.])]
    monkeypatch.setattr(audit, 'parse_ms1', lambda path, pol: scans)
    calls = []

    def parameters(path, directory, threshold, polarity):
        calls.append((directory, threshold))
        weight = 2000. if threshold == 1000 else 0.
        return {cid: {'w': [weight], 'c': [900.], 's': [.1]} for cid, _, _ in wins}

    monkeypatch.setattr(audit, 'load_xlsx_params', parameters)
    result = audit.analyze_sample(Path('sample.mzML'), 'positive',
                                  {1000.: 'high', 100.: 'low', 0.: 'zero'}, compounds)
    assert calls == [('high', 1000.), ('low', 100.), ('zero', 0.)]
    assert result['groups']['always_signal']['median_r2'] == pytest.approx(1.)
    assert result['nonzero_compound_counts']['1000'] == 2
    assert result['nonzero_unique_window_counts']['1000'] == 1


def test_direct_rbf_evaluation_and_scan_count_are_not_peak_width():
    audit = load_script('scripts/signal_thresholds.py')
    times = np.array([0., 45.33, 46., 1800.])
    params = {'w': [3.], 'c': [45.33], 's': [.05]}
    target = audit.rbf_curve(params, times)
    assert audit.fit_r2(params, times, target) == pytest.approx(1.)
    assert audit.trace_shape([1, 0, 1, 0, 1, 0, 1]) == (4, 1)
    assert audit.trace_shape([0, 1, 1, 1, 1, 0, 0]) == (4, 4)
    assert audit.fit_r2(params, times, np.ones(4)) is None
    zero = {'w': [0.], 'c': [0.], 's': [0.]}
    assert audit.fit_r2(zero, times, target) < 0  # Failed fits are not silently dropped.


def test_window_edges_match_cpp_strict_bounds():
    audit = load_script('scripts/signal_thresholds.py')
    scans = [(0., np.array([1., 1.05, 1.1]), np.array([9000., 2000., 9000.]))]
    assert audit.extract(scans, [('C1', 1., 1.1)], 1000.).item() == 2000.


def test_audit_rejects_wrong_encoding_provenance(tmp_path):
    audit = load_script('scripts/signal_thresholds.py')
    sample = tmp_path / 'sample.mzML'
    done = tmp_path / 'encoded' / 'record' / 'complete.json'
    done.parent.mkdir(parents=True)
    done.write_text(json.dumps({'provenance': {'source': str(sample),
                    'intensity_min': 100., 'polarity': 'positive'}}))
    with pytest.raises(ValueError, match='Threshold provenance mismatch'):
        audit.load_xlsx_params(sample, tmp_path, 1000., 'positive')
    with pytest.raises(FileNotFoundError, match='No completed encoding'):
        audit.load_xlsx_params(tmp_path / 'other.mzML', tmp_path, 1000., 'positive')


def test_identical_predictions_pairing_and_training_majority(tmp_path, monkeypatch):
    audit = load_script('scripts/eval_source_level.py')
    from masslinker_latent.schema import write_csv
    manifest = tmp_path / 'manifest.csv'
    records = [dict(sample_id=f'train{i}', subject_id=f'train{i}', split='train', label='cancer')
               for i in range(3)]
    records += [dict(sample_id=f's{i}_{pol}', subject_id=f's{i}', split='test',
                     label='cancer' if i == 0 else 'control') for i in range(3) for pol in ['pos', 'neg']]
    write_csv(manifest, records)
    predictions = tmp_path / 'predictions.csv'
    write_csv(predictions, [dict(sample_id=r['sample_id'], true_label=r['label'],
                                 probability_cancer=.2, probability_control=.8)
                            for r in records if r['split'] == 'test'])
    output = tmp_path / 'out'
    monkeypatch.setattr(audit, 'B', 20)
    monkeypatch.setattr(sys, 'argv', ['eval', '--study', 'example', '--manifest', str(manifest),
                      '--predictions', f'{predictions}=model_a', f'{predictions}=model_b', '--output', str(output)])
    audit.main()
    result = json.loads((output / 'source_eval.json').read_text())
    assert result['paired']['model_a_vs_model_b']['binomial_p'] == 1.
    # The training majority is cancer; the test majority is control.
    assert result['models']['model_a']['majority_baseline']['accuracy'] == pytest.approx(1/3)
