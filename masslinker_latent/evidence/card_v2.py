"""Build research-only A0 cards from *already frozen* out-of-fold arrays.

These functions accept no outcomes, raw spectra or clinical text. Use the same
order of paths and bins as the pinned fit. The caller supplies trusted local
KEGG metadata and polarity-specific candidate maps, never card-derived names.
"""
import hashlib
import json
import math
import re
from statistics import fmean, pstdev


SCHEMA = "spectral_evidence_card_v2"
TRACKS = ("single", "ref5", "ref10")
BIN_SCOPE = "candidate mass bin only, no MS2 confirmation or lipid identification"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _num(value):
    _require(type(value) in (int, float) and math.isfinite(value), "expected finite number")
    return float(value)


def _index(value, limit):
    _require(type(value) is int and 0 <= value < limit, "invalid index")
    return value


def _bool(value):
    _require(type(value) is bool, "expected boolean")
    return value


def canonical(obj):
    """A byte-stable local representation. Reject non-finite JSON."""
    return json.dumps(obj, allow_nan=False, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))


def card_key(release_digest, row, roster):
    """Opaque membership key for a sealed ordered panel. Never used for retrieval."""
    _require(re.fullmatch("[a-f0-9]{64}", release_digest), "bad release digest")
    _index(row, 2**32)
    _index(roster, 5)
    token = f"{SCHEMA}/{release_digest}/{roster}/{row}"
    return hashlib.sha256(token.encode()).hexdigest()[:32]


def summarize(z_g, single, ref5, ref10):
    """Population dispersion of 20 fixed draws. No voting or recalibration."""
    out = {"z_b_single": _num(single)}
    for kind, values in (("ref5", ref5), ("ref10", ref10)):
        _require(len(values) == 20, "need all 20 draws")
        vals = [_num(x) for x in values]
        out[f"z_b_{kind}_mean"] = fmean(vals)
        out[f"z_b_{kind}_sd"] = pstdev(vals)
    return _num(z_g), out


def _decisions(g, stats):
    joint, states = {}, {}
    for track in TRACKS:
        b = _num(stats["z_b_single" if track == "single" else f"z_b_{track}_mean"])
        if track != "single":
            _require(_num(stats[f"z_b_{track}_sd"]) >= 0, "negative dispersion")
        joint["score_" + track] = value = .5 * (g + b)
        _num(value)
        if (g >= 0) != (b >= 0):
            agreement = "discordant"
        else:
            agreement = "concordant_positive" if b >= 0 else "concordant_negative"
        band = "low" if abs(value) < .25 else "middle" if abs(value) < .50 else "high"
        states[track] = {"track_agreement": agreement, "margin_band": band}
    return joint, states


def _flags(observed, qc, main, limited):
    ratios = qc["gate_source_ratios"]
    _require(type(ratios) is list and len(ratios) in (1, 2), "missing pathway distance")
    _require(all(_num(x) >= 0 for x in ratios), "negative distance")
    b = _num(qc["fullspec_source_ratio"])
    _require(b >= 0, "negative distance")
    low = observed < 32 or _bool(qc["low_bin_count"])
    alarms = dict(limited_supported_pathways=limited,
                  gate_source_ood=max(ratios) > 1., fullspec_source_ood=b > 1.,
                  low_coverage=low, possible_mz_truncation=_bool(qc["short_span"]),
                  cross_medium_shift=_bool(qc["cross_medium_shift"]))
    caution = main["track_agreement"] == "discordant" or main["margin_band"] == "low"
    return dict(**alarms, defer_interpretation=caution or any(alarms.values()),
                research_use_only=True, forbid_individual_diagnosis=True,
                abstain_from_diagnosis=True)


def pathway_rows(deltas, catalog):
    """Keep signed unmasked-minus-masked effects. Do not invent zero-effect hits."""
    _require(len(catalog) == len(deltas) == 256, "need full 256-pathway occlusion")
    ranked = sorted(range(256), key=lambda j: (-abs(_num(deltas[j])), j))
    out = []
    for j in ranked[:5]:
        if deltas[j] == 0:
            break
        item = catalog[j]
        hsa = item["accession"]
        _require(item["pathway_index"] == j and re.fullmatch("hsa[0-9]{5}", hsa),
                 "wrong pathway order")
        levels = item["class_parts"]
        _require(levels and item["official_name"], "missing KEGG metadata")
        out.append(dict(pathway_index=j, hsa_id=hsa, official_name=item["official_name"],
                        hierarchy=list(levels), description=item["description"] or "",
                        annotation_only=levels[0] == "Human Diseases",
                        delta_zg=float(deltas[j])))
    return out


def bin_rows(effects, mapping):
    """Map top signed contributions, including deviations from a nonzero reference."""
    out = []
    for idx, value, observed in effects:
        _index(idx, 8192)
        v = _num(value)
        candidates = sorted(set(mapping.get(str(idx), ())))
        _require(all(re.fullmatch("hsa[0-9]{5}", h) for h in candidates), "bad candidate")
        region = "candidate_kegg_bin" if candidates else "unannotated_fullspec_region"
        out.append(dict(bin_index=idx, mz_left=idx/2, mz_right=(idx+1)/2, contrib_zb=v,
                        direction="positive" if v > 0 else "negative" if v < 0 else "zero",
                        query_bin_observed=_bool(observed), region=region,
                        within_400_1200=800 <= idx < 2400,
                        candidate_kegg_pathways=candidates))
    _require(len(out) == len({r["bin_index"] for r in out}) == 10, "need ten distinct bins")
    _require(out == sorted(out, key=lambda r: (-abs(r["contrib_zb"]), r["bin_index"])),
             "bin ranking mismatch")
    return out


def retrieval_keys(card):
    """The only export to the index. Never transmit rank, sign, score or metadata."""
    ids = sorted(t["hsa_id"] for t in card["attributions"]["track1_pathways"]
                 if not t["annotation_only"])
    return ids, card["acquisition"]["medium"]


def _assemble(key, medium, polarity, g, stats, observed, supported, count, lo, hi,
              qc, pathways, bins):
    _require(re.fullmatch("[0-9a-f]{32}", key), "invalid key")
    _require(medium in ("serum", "plasma") and polarity in ("positive", "negative"),
             "invalid medium or ion mode")
    _index(observed, 1829)
    _index(supported, 257)
    _index(count, 8193)
    _require(0 <= _num(lo) < _num(hi) <= 4096 and 0 < count <= 2*(hi-lo), "bad m/z span")
    _require(set(qc) == {"gate_source_ratios", "fullspec_source_ratio", "short_span",
                         "low_bin_count", "cross_medium_shift"}, "invalid source checks")
    _bool(qc["low_bin_count"])
    _require(set(stats) == {"z_b_single", "z_b_ref5_mean", "z_b_ref5_sd",
                            "z_b_ref10_mean", "z_b_ref10_sd"}, "invalid margins")
    joint, states = _decisions(_num(g), stats)
    main = states["ref10"]
    return dict(schema_version=SCHEMA, card_id=key, model_id="m2_A0_frozen",
                acquisition=dict(medium=medium, polarity=polarity),
                quantitative_summary=dict(
                    track1_pathway_gate=dict(z_g=g, observed_windows=observed,
                                             window_coverage=observed / 1828,
                                             supported_pathways=supported),
                    track2_fullspec_intensity=dict(**stats, reference_draws=20,
                                                   nonempty_bins=count,
                                                   mz_left=lo, mz_right=hi),
                    joint_a0=joint, primary_track="ref10", **main, states=states,
                    source_checks=qc, qc_and_scope_flags=_flags(observed, qc, main, len(pathways) < 5)),
                attributions=dict(track1_pathways=pathways, track2_fullspec=bins,
                                  mapping_scope=BIN_SCOPE))

def build_card(*, key, medium, polarity, z_g, single, ref5, ref10, observed, supported,
               count, mz_left, mz_right, source_checks, deltas, bin_effects, catalog,
               mappings, rag):
    """Build one card from a single fold. Inputs are plain Python scalars/lists."""
    g, stats = summarize(z_g, single, ref5, ref10)
    paths = pathway_rows(deltas, catalog)
    bins = {t: bin_rows(bin_effects[t], mappings[polarity]) for t in ("single", "ref10")}
    card = _assemble(key, medium, polarity, g, stats, observed, supported, count, mz_left,
                     mz_right, source_checks, paths, bins)
    ids, medium = retrieval_keys(card)
    card["literature"] = rag.retrieve(ids, medium) if ids else []
    return card


def validate_card(card, catalog, mappings, rag):
    """Reject unrecognized fields, inconsistent flags and unverifiable citations.

    Catalog, maps and index must be independently pinned. The original model
    outputs are checked against the release separately, before and after export.
    """
    try:
        q = card["quantitative_summary"]
        gate, full = q["track1_pathway_gate"], q["track2_fullspec_intensity"]
        acq, att = card["acquisition"], card["attributions"]
        deltas = [0.] * 256
        for item in att["track1_pathways"]:
            deltas[_index(item["pathway_index"], 256)] = _num(item["delta_zg"])
        paths = pathway_rows(deltas, catalog)
        bins = {}
        for t in ("single", "ref10"):
            effects = [(r["bin_index"], r["contrib_zb"], r["query_bin_observed"])
                       for r in att["track2_fullspec"][t]]
            bins[t] = bin_rows(effects, mappings[acq["polarity"]])
        expect = _assemble(
            card["card_id"], acq["medium"], acq["polarity"], gate["z_g"],
            {k: v for k, v in full.items() if k.startswith("z_b_")}, gate["observed_windows"],
            gate["supported_pathways"], full["nonempty_bins"], full["mz_left"],
            full["mz_right"], q["source_checks"], paths, bins)
        ids, medium = retrieval_keys(expect)
        hits = card["literature"]
        _require(isinstance(hits, list), "invalid literature")
        if ids:
            _require(rag.verify(ids, medium, hits) == len(hits), "unverified citation")
        else:
            _require(not hits, "unexpected citation")
        expect["literature"] = hits
        _require(canonical(expect) == canonical(card), "card mismatch")
    except (TypeError, AttributeError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError("malformed card") from exc
    return len(hits)
