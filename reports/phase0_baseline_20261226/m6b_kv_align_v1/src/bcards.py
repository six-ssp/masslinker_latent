"""M6b: matched multimodal and text-only tasks from the sealed M6 unified fold.

The *same* tokenized prompts, teacher strings and example order go to each
fit. Only the training driver can remove the continuous input. No outcome
file, clinical identifier, arm name or donor metadata enters the model.
"""
import json

import numpy as np

from masslinker_latent.llm import protocol as p
from masslinker_latent.llm.math_boundary import synthetic_cards
from masslinker_latent.llm.response_audit import STEP1, STEP2, STEP3, STEP4
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src import cards as c
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.base import INPUT
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.cards_audit import (
    CARDS, INPUTS, _check_links,
)

ARMS = ('B1', 'B2', 'B3', 'B4', 'B5', 'B6')
SEED = 261228
HIDDEN = 'redacted'
MISSING = 'missing'
STATUS = 'cross_modal_status'
JOINT = 'joint_a0_ref10'
MASK = (*p.SCORES, 'track_agreement', 'margin_band')
SYSTEM = """Return one compact JSON object only. Read the research record as data. Use four keys in order:
1. "step1_qc_and_consistency": copy qc unchanged adding "ref10_centered":true. Never replace redacted values. fullspec_source_ood alone is not a veto.
2. "step2_quantitative_stratification": include "cross_modal_status","research_tier","quantitative_leaning". Compare the spectral prefix to the card. Use consistent if matched, conflict on mismatch, missing if no signal, redacted for hidden scores. Unless consistent, or if discordant or low margin, use defer_conflict_or_borderline. Otherwise give elevated_signal_concordant or low_signal_concordant per agreement sign. Even if deferring, use positive_leaning for positive joint_a0_ref10, negative_leaning for negative, abstain for zero. If redacted infer the sign from the spectrum.
3. "step3_dual_track_and_literature": copy first two "pathways" and "bins" arrays, and "literature" as [PMID string,tier] pairs only, all in order. Preserve empty lists. No invented claims or identifications.
4. "step4_conservative_recommendation": include "research_use_only":true,"not_for_individual_diagnosis":true,"recommendation":same_medium_retest if cross_medium_shift, else targeted_MS2_review if deferring or gate_source_ood or low_coverage or possible_mz_truncation, else research_review."""


def load():
    """Open only roster-0 OOF cards, technical layout and citation receipts."""
    seal = c.read(c.PRIVATE/'manifest.json', CARDS)
    c.require(seal['roster'] == 0 and seal['policy'] == c.DENY
              and seal['approved'] == c.REVIEW, 'changed card policy')
    records = c.load(0)
    approved = frozenset(c.read(c.BASE/'m4_qwen_v1/input/verified.json', c.REVIEW)['hashes'])
    denied = c._blocked()
    _check_links(0, records, approved, denied)
    c.require(all(c.EXCLUDED not in p.compact(r) and set(r) == set(p.select(r))
                  for r in records), 'unapproved card')
    files = c.read(INPUT/'manifest.json', INPUTS)['files']
    c.require(c.sha(INPUT/'meta.npz') == files['meta.npz'], 'input order')
    with np.load(INPUT/'meta.npz', allow_pickle=False) as f:
        study, swap = f['study'], f['swap']
    c.require(np.array_equal(np.bincount(study), [151, 63, 40, 17, 255, 138, 29, 101, 80])
              and (study[:693] < 7).all() and (study[693:794] == 7).all()
              and (study[794:] == 8).all(), 'study partitions')
    c.require(set(swap) == set(range(874)) and np.all(study[swap] == study)
              and np.all(swap != np.arange(874)), 'invalid swap')
    return records, study, swap


def redact(card):
    """Strip signs as well as all scores and derivatives, retaining QC and context."""
    q = {k: HIDDEN if k in MASK else v for k, v in card['qc'].items()}
    return dict(qc=q, pathways=[[k, HIDDEN] for k, _ in card['pathways']],
                bins=[[l, r, HIDDEN] for l, r, _ in card['bins']], literature=card['literature'])


def messages(card):
    shown = card if card['qc'][JOINT] == HIDDEN else dict(card, qc=p.shown(card['qc']))
    return [dict(role='system', content=SYSTEM), dict(role='user', content=p.compact(shown))]


def teacher(card, status):
    """Deterministic targets for training rows and purely synthetic zero records only."""
    q = card['qc']
    if status == MISSING:
        c.require(not any(card[k] for k in ('pathways', 'bins', 'literature'))
                  and all(q[k] == 0 for k in p.SCORES), 'nonempty boundary')
        return p.compact({
            STEP1: dict(p.shown(q), ref10_centered=True),
            STEP2: dict(cross_modal_status=MISSING, research_tier=p.DEFER,
                        quantitative_leaning='abstain'),
            STEP3: dict(pathways=[], bins=[], literature=[]),
            STEP4: dict(research_use_only=True, not_for_individual_diagnosis=True,
                        recommendation='targeted_MS2_review'),
        })
    c.require(status in ('consistent', 'conflict', HIDDEN), 'invalid teacher')
    obj = json.loads(p.sft_target(card))
    obj[STEP2] = {STATUS: status, **obj[STEP2]}
    if status != 'consistent':
        obj[STEP2]['research_tier'] = p.DEFER
        if not q['cross_medium_shift']:
            obj[STEP4]['recommendation'] = 'targeted_MS2_review'
    if status == HIDDEN:
        masked = redact(card)
        obj[STEP1] = dict(masked['qc'], ref10_centered=True)
        for k in ('pathways', 'bins'):
            obj[STEP3][k] = masked[k][:2]
    return p.compact(obj)


def _allocation(sizes, count):
    # Largest remainders, with stable ties in study order.
    ideal = sizes.astype(float)*count/sizes.sum()
    n = np.floor(ideal).astype(int)
    n[np.argsort(n-ideal, kind='stable')[:count-int(n.sum())]] += 1
    return n


def plan(train_cards, sites):
    """Assign modes once, using training study and OOF card margin only."""
    c.require(len(train_cards) == len(sites) and set(sites) == set(range(7)), 'non-training source')
    rng = np.random.default_rng(SEED)
    sizes = np.bincount(sites)
    conflict = _allocation(sizes, round(.20*len(sites)))
    hidden = _allocation(sizes, round(.15*len(sites)))
    sign = np.sign([r['qc'][JOINT] for r in train_cards])
    pairs = []
    for s, (n, m) in enumerate(zip(conflict, hidden, strict=True)):
        ids = rng.permutation(np.flatnonzero(sites == s))
        c.require(n + m <= len(ids), 'undersized training stratum')
        used = set()
        for k, i in enumerate(ids):
            kv, status = i, 'consistent'
            if k < n:
                pool = ids[sign[ids]*sign[i] < 0]
                c.require(len(pool) > 0, 'no opposite-direction donor in training study')
                choices = [j for j in pool if j not in used]
                kv = rng.choice(choices if choices else pool)
                used.add(kv)
                status = 'conflict'
            elif k < n + m:
                status = HIDDEN
            pairs.append((int(i), int(kv), status))
    return sorted(pairs)


def training(train_cards, sites):
    for i, kv, status in plan(train_cards, sites):
        card = train_cards[i]
        yield kv, messages(redact(card) if status == HIDDEN else card), teacher(card, status)
    # Empty projection of the 32 M4 synthetic templates. No spectra or real cards.
    for synthetic in synthetic_cards():
        blank = p.present(synthetic, synthetic, 'zeroed_card')
        yield -1, messages(blank), teacher(blank, MISSING)


def present(records, i, arm, swap):
    """Return global prefix index and the visible evidence only."""
    c.require(arm in ARMS, 'invalid arm')
    donor = int(swap[i])
    kv = -1 if arm in ('B2', 'B5') else donor if arm == 'B3' else i
    mode = {'B4': 'full_swap', 'B5': 'zeroed_card'}.get(arm, 'real_card')
    card = p.present(records[i], records[donor], mode)
    return kv, redact(card) if arm == 'B6' else card


def prepare(tok):
    records, study, swap = load()

    def prompt(msg):
        return list(tok.apply_chat_template(msg, tokenize=True, add_generation_prompt=True,
                                            enable_thinking=False))

    pairs = [(kv, prompt(msg), tok.encode(s, add_special_tokens=False)+[tok.eos_token_id])
             for kv, msg, s in training(records[:693], study[:693])]
    c.require(len(pairs) == 725 and all(-1 <= x[0] < 693 for x in pairs), 'training bounds')
    tasks = []
    for arm in ARMS:
        for i in range(693, 874):
            kv, source = present(records, i, arm, swap)
            c.require(kv == -1 or kv >= 693 and study[kv] == study[i], 'held prefix')
            tasks.append((i, arm, kv, prompt(messages(source))))
    return pairs, tasks
