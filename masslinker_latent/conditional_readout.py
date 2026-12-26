"""Technical-polarity normalization for frozen probes; fitted inside train folds."""
import numpy as np
from sklearn.preprocessing import StandardScaler

from .probe_diagnostics import aggregate, fit_linear, scores, source_key, validate_records
from .readout import fit_path, predict


class PolarityScaler:
    def fit(self, x, records):
        validate_records(records)
        if any(row['split'] != 'train' for row in records):
            raise ValueError('Polarity scaling may only fit training records')
        x = np.asarray(x)
        if x.ndim != 2 or len(x) != len(records) or not np.isfinite(x).all():
            raise ValueError('Invalid polarity scaling features')
        polarity = np.array([r['polarity'] for r in records])
        if not set(polarity) <= {'positive', 'negative'}:
            raise ValueError('Unknown polarity')
        self.scalers = {p: StandardScaler().fit(x[polarity == p]) for p in sorted(set(polarity))}
        return self

    def transform(self, x, records):
        x = np.asarray(x)
        if x.ndim != 2 or len(x) != len(records) or not np.isfinite(x).all():
            raise ValueError('Invalid polarity scaling features')
        polarity = np.array([r['polarity'] for r in records])
        if not set(polarity) <= self.scalers.keys():
            raise ValueError('Polarity absent from training')
        out = np.empty(x.shape, dtype=np.float32)
        for p in sorted(set(polarity)):
            out[polarity == p] = self.scalers[p].transform(x[polarity == p])
        return out


def source_score(records, probabilities, classes):
    sources = aggregate(records, probabilities, classes)
    return scores([s['truth'] for s in sources.values()],
                  [s['prediction'] for s in sources.values()], len(classes))['balanced_accuracy']


def select_readouts(x, records, classes, folds, config, include_hidden=True):
    linear_grid = {float(c): [] for c in config.get('c_grid', [.01, .1, 1., 10.])}
    epochs = config.get('head_epochs', [50, 150, 300])
    decays = config.get('head_weight_decays', [.001, .1])
    hidden_grid = {(float(w), int(e)): [] for w in decays for e in epochs} if include_hidden else {}
    for tr, va in folds:
        train_rows, val_rows = [records[i] for i in tr], [records[i] for i in va]
        if set(map(source_key, train_rows)) & set(map(source_key, val_rows)):
            raise ValueError('Source leakage in polarity readout folds')
        polarity_scaler = PolarityScaler().fit(x[tr], train_rows)
        train_x = polarity_scaler.transform(x[tr], train_rows)
        val_x = polarity_scaler.transform(x[va], val_rows)
        for c in linear_grid:
            scaler, head = fit_linear(train_x, train_rows, classes, c,
                config.get('max_iter', 100000), config.get('tol', .001))
            linear_grid[c].append(source_score(val_rows, head.predict_proba(scaler.transform(val_x)), classes))
        if include_hidden:
            for wd in decays:
                scaler, states = fit_path(train_x, train_rows, classes, epochs=epochs,
                    weight_decay=wd, hidden=config.get('hidden', 128), seed=config.get('head_seed', 123))
                for epoch, state in states.items():
                    hidden_grid[wd, epoch].append(source_score(val_rows, predict(val_x, scaler, state), classes))
    polarity_scaler = PolarityScaler().fit(x, records)
    values = polarity_scaler.transform(x, records)
    chosen_c = max(linear_grid, key=lambda c: (np.mean(linear_grid[c]), -c))
    scaler, head = fit_linear(values, records, classes, chosen_c,
                              config.get('max_iter', 100000), config.get('tol', .001))
    result = {'linear': dict(polarity_scaler=polarity_scaler, scaler=scaler, head=head,
        selection=dict(selected_C=chosen_c, cv=[dict(C=c, fold_balanced_accuracy=s,
            mean=float(np.mean(s))) for c, s in sorted(linear_grid.items())]))}
    if include_hidden:
        wd, epoch = max(hidden_grid, key=lambda k: (np.mean(hidden_grid[k]), k[0], -k[1]))
        scaler, states = fit_path(values, records, classes, epochs=[epoch], weight_decay=wd,
                                  hidden=config.get('hidden', 128), seed=config.get('head_seed', 123))
        result['single_hidden'] = dict(polarity_scaler=polarity_scaler, scaler=scaler, head=states[epoch],
            selection=dict(selected_weight_decay=wd, selected_epochs=epoch,
                hidden=config.get('hidden', 128), seed=config.get('head_seed', 123),
                cv=[dict(weight_decay=w, epochs=e, fold_balanced_accuracy=s,
                    mean=float(np.mean(s))) for (w,e),s in sorted(hidden_grid.items())]))
    return result


def probabilities(fitted, x, records, kind):
    values = fitted['polarity_scaler'].transform(x, records)
    if kind == 'linear':
        return fitted['head'].predict_proba(fitted['scaler'].transform(values))
    if kind == 'single_hidden':
        return predict(values, fitted['scaler'], fitted['head'])
    raise ValueError('Unknown readout kind')
