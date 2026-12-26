"""Fixed within-context shuffles and source-level typed metadata diagnostics."""
from collections import defaultdict
import math
import numpy as np
import torch
from .typed_demographics_v1 import FIELDS


def validation_plan(data, paired, auxiliary, seed=10000):
    groups = defaultdict(lambda: defaultdict(list))
    eligible = paired.eligible['val'].nonzero().flatten().tolist()
    for i in eligible:
        row = data.rows['val'][i]
        key = (row['study_id'], row['polarity'], int(data.legacy.domains['val'][i]))
        groups[key][row['source_group']].append(i)
    rng = torch.Generator().manual_seed(seed); targets, donors = [], []; excluded = 0
    for key in sorted(groups):
        sources = groups[key]
        if len(sources) < 2:
            excluded += sum(map(len, sources.values())); continue
        selected = [rows[int(torch.randint(len(rows), (), generator=rng))]
                    for _, rows in sorted(sources.items())]
        order = torch.randperm(len(selected), generator=rng).tolist()
        selected = [selected[i] for i in order]
        targets.extend(selected); donors.extend(selected[1:] + selected[:1])
    return dict(indices=targets, donors=donors, eligible_acquisitions=len(eligible),
                comparable_source_context_records=len(targets), unshufflable_acquisitions=excluded,
                seed=seed, scope='Fixed source-distinct donors within study, polarity and input domain. No target values or lengths select donors; sources are not verified patients.')


def summarize(predictions, targets, studies, sources):
    """Mean predictions over a source before scoring; no validation fitting."""
    fields = {}
    for j, field in enumerate(FIELDS):
        grouped = defaultdict(list)
        for i in np.flatnonzero(np.isfinite(targets[:, j])):
            grouped[(studies[i], sources[i])].append(i)
        if not grouped:
            continue
        rows = []
        for (study, source), ix in grouped.items():
            y = targets[ix, j]
            if not np.all(y == y[0]):
                raise ValueError('Conflicting validation source targets')
            rows.append((study, float(y[0]), float(predictions[ix, j].mean())))
        def metrics(values):
            truth = np.array([v[1] for v in values]); pred = np.array([v[2] for v in values])
            if field in ('age', 'bmi'):
                residual = pred - truth
                return dict(sources=len(values), mae=float(np.abs(residual).mean()),
                            rmse=float(np.sqrt(np.square(residual).mean())))
            classes = np.unique(truth); chosen = (pred >= 0).astype(float)
            recall = [float((chosen[truth == c] == c).mean()) for c in classes]
            return dict(sources=len(values), accuracy=float((chosen == truth).mean()),
                        balanced_accuracy=float(np.mean(recall)) if len(classes) == 2 else None,
                        BCE=float(np.mean(np.logaddexp(0, pred) - truth * pred)),
                        both_classes=bool(len(classes) == 2))
        by_study = {s: metrics([v for v in rows if v[0] == s]) for s in sorted({v[0] for v in rows})}
        aggregate = metrics(rows)
        if field in ('age', 'bmi'):
            pair_mse = []
            for study in by_study:
                residual = np.array([v[2] - v[1] for v in rows if v[0] == study])
                if len(residual) > 1:
                    # Exact mean squared error over all distinct source pairs.
                    value = float(2 * len(residual) / (len(residual) - 1) * residual.var())
                    by_study[study]['pair_difference_rmse'] = math.sqrt(value)
                    pair_mse.append(value)
            aggregate['study_balanced_pair_difference_rmse'] = math.sqrt(float(np.mean(pair_mse))) if pair_mse else None
        fields[field] = dict(aggregate, studies=by_study)
    return fields


@torch.no_grad()
def evaluate_text(model, data, paired, auxiliary, plan, device, amp, batch_size=8):
    if batch_size < 1:
        raise ValueError('Positive validation batch required')
    model.eval(); auxiliary.eval()
    predictions = {k: [] for k in ['matched', 'text_only', 'shuffled', 'training_reference']}
    targets, studies, sources = [], [], []
    for start in range(0, len(plan['indices']), batch_size):
        ix = plan['indices'][start:start + batch_size]
        jx = plan['donors'][start:start + batch_size]
        ids = paired.ids['val'][torch.tensor(ix)].to(device)
        with amp():
            latent = model.encode_batch(data.batch('val', ix, device))
            wrong = model.encode_batch(data.batch('val', jx, device))
            outputs = dict(matched=auxiliary.reader(latent),
                           text_only=auxiliary.reader(latent, use_signal=False),
                           shuffled=auxiliary.reader(wrong))
        for mode, value in outputs.items():
            predictions[mode].append(auxiliary.reader.physical_values(value.float()).cpu().numpy())
        baseline = np.zeros((len(ids), 4), dtype=np.float32)
        for j, field in enumerate(FIELDS):
            value = paired.scales[field]['mean']
            baseline[:, j] = math.log(value / (1 - value)) if field in ('sex', 'gender') else value
        predictions['training_reference'].append(baseline)
        targets.append(auxiliary.targets[ids].cpu().numpy())
        studies.extend(auxiliary.studies[i] for i in ids.tolist())
        sources.extend(auxiliary.sources[i] for i in ids.tolist())
    if not targets:
        return dict(records=0, plan=plan, modes={})
    target = np.concatenate(targets)
    modes = {mode: summarize(np.concatenate(values), target, studies, sources)
             for mode, values in predictions.items()}
    return dict(records=len(target), plan=plan, modes=modes,
                interpretation='Demographic supervision diagnostics, not disease classification. Text-only is the learned reader with zero signal; training_reference uses fixed training-only means and proportions.')
