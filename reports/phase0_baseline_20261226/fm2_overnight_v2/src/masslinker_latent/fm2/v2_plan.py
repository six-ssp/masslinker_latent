"""Locked, outcome-free design and eligibility rules for the overnight run."""
from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Config:
    name: str
    d: int = 128
    depth: int = 4
    fine: bool = False
    fix_mim: bool = True
    gamma: float = .1
    drop_path: float = .1
    symmetric: bool = True
    mim: float = 1.
    pair: float = .15
    aug: float = .05
    flow: float = 0.
    tau: float = .15
    epochs: int = 30
    ema: float = .995

    def architecture(self):
        return {k: v for k, v in asdict(self).items()
                if k in ('d', 'depth', 'fine', 'fix_mim', 'gamma', 'drop_path')}

    def family(self):
        if not self.mim:
            return 'no_mim'
        if not (self.pair or self.aug):
            return 'pure'
        if self.flow or self.fine:
            return 'physical'
        return 'joint'


def first():
    a = Config('A1_reg_compact', fix_mim=False, symmetric=False, pair=.08, aug=.08)
    return [a, replace(a, name='A2_fix_aug', symmetric=True),
            replace(a, name='A3_fix_mim', fix_mim=True),
            Config('A4_mim_only', pair=0., aug=0.),
            replace(a, name='A5_pair_only', mim=0., pair=1., aug=0.),
            replace(a, name='A6_aug_only', symmetric=True, mim=0., pair=0., aug=1.),
            Config('A7_v2_combined'), Config('A8_v2_d192_6L', d=192, depth=6, drop_path=.12),
            Config('A9_fine_512tok', fine=True), Config('A10_latent_rectified_flow', flow=.1)]


def refine(top):
    """Three cosine restarts per leading design. Preserve disabled objectives."""
    if len(top) != 2:
        raise ValueError('two parents')
    rows = []
    for i, parent in enumerate(top):
        for j, (p, a, t, g, e) in enumerate([
            (.05, .05, .12, .05, 40), (.15, .05, .18, .15, 60), (.30, .15, .12, .05, 60)
        ]):
            if parent.family() == 'pure' and j == 2:
                g = .10  # decay length differs even when temperature is unused
            rows.append(replace(parent, name=f'B{3*i+j+1}_from_{parent.name.split("_")[0]}',
                                pair=p if parent.pair else 0., aug=a if parent.aug else 0.,
                                tau=t, gamma=g, epochs=e))
    return rows


def score(m):
    return (m['mrr_full'] - .1163 +
            .5 * min(m['mrr_full_12058'] - .1767, m['mrr_full_2319'] - .0899)
            + .5 * (m['r2_true'] - max(0., m['r2_mismatch'])) + .25 * m['r2_high'])


def retrieval(m):
    return m['mrr_full'] > .1163 and m['mrr_full_2319'] >= .085


def reconstruction(m):
    return (m['r2_true'] > .05 and len(m['r2_by_study']) == 4 and min(m['r2_by_study']) > 0
            and m['r2_true'] - m['r2_mismatch'] >= .05 and m['r2_high'] > 0)


def eligible(m):
    return retrieval(m) and reconstruction(m)


def priority(m):
    """Epoch zero is never a candidate. Earlier epochs win exact ties."""
    if m['epoch'] <= 0:
        raise ValueError('untrained baseline')
    return (int(eligible(m)), int(m['r2_true'] > 0 and m['mrr_full_2319'] >= .085),
            score(m), -m['epoch'])


def shortlist(results):
    """One eligible representative per family first. Never pad with failed models.

    The one prespecified pure MIM retrieval control is ineligible for promotion.
    """
    ordered = sorted(results, key=lambda r: priority(r['best']), reverse=True)
    passed = [r for r in ordered if eligible(r['best'])]
    pure = [r for r in ordered if Config(**r['config']).family() == 'pure']
    choices, families = [], set()
    for row in passed:
        family = Config(**row['config']).family()
        if family not in families:
            choices.append((row, 'best', 'qualified'))
            families.add(family)
    if pure and not any(retrieval(r['best']) for r in pure):
        control = max(pure, key=lambda r: r['peak']['r2_true'])
        if not retrieval(control['peak']):
            choices.append((control, 'peak', 'mim_control_only'))
    for row in passed:
        if not any(row is r for r, _, _ in choices):
            choices.append((row, 'best', 'qualified'))
    return choices[:3]
