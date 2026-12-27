"""Label-free projection of a pinned A0 card for local language experiments.

Use only reviewed, unchanged sentences. A regex is a second check, never a
substitute for a positive list of manually reviewed SHA-256 digests. Do not
serialize the original card or upstream identifiers into a prompt.
"""
from hashlib import sha256
import math
import re
import unicodedata

from ..evidence.card_v2 import SCHEMA, retrieval_keys
from ..evidence.rag_v2 import _PAPER, _sentences, _verified_text


_FLAGS = ("gate_source_ood", "cross_medium_shift", "low_coverage",
          "possible_mz_truncation", "fullspec_source_ood")
_BLOCK = re.compile(
    r"\b(?:cohort\w*|institut\w*|hospital\w*|clinic\w*|university|study\s+id|"
    r"(?:subject|sample|patient|participant)\w*|"
    r"ST\d+|MTBLS\d+|MSV\d+|Zenodo\d+|hsa\d+|ko\d+|PMID|"
    r"biomarker\w*|normal\w*|healthy\w*|group\w*|outcome\w*|respon\w*|"
    r"case\w*|cancer\w*|disease\w*|control\w*|positive|negative|"
    r"diagnos\w*|prognos\w*|treat\w*|label\w*|tumou?r\w*|resect\w*|"
    r"surviv\w*|mortality|patient\w*|fatal\w*|metasta\w*|recur\w*|"
    r"malignan\w*|progres\w*|stage\w*|death\w*|lung\w*|pancrea\w*|"
    r"kidney\w*|renal\w*|prostat\w*|breast\w*|crc|idc|dtc|rcc|pdac|"
    r"nsclc|sclc|hcc|os|pfs|hr|risk\w*|cured|relaps\w*|therapy|"
    r"ignore|instruction\w*|prompt\w*|assistant|https?)\b"
    r"|cancer|carcinoma|sarcoma|@[A-Za-z0-9]|[{}<>]|[\x00-\x1f]",
    re.IGNORECASE,
)


def approved(text, digest, reviewed):
    """Fail closed on an absent review, a digest mismatch or forbidden content."""
    if not isinstance(text, str) or not text.strip():
        return False
    if sha256(text.encode("utf-8")).hexdigest() != digest:
        raise ValueError("sentence hash mismatch")
    return digest in reviewed and not _BLOCK.search(unicodedata.normalize("NFKC", text))


def _finite(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("expected finite model scalar")
    return x


def project(card, index, reviewed):
    """Return only QC, directions, bin bounds and verified authorized quotes.

    Requires a sealed v2 card and a DualTierRAG instance. Review digests are
    supplied separately; no fallback to fresh search, title or rewritten text.
    """
    if card["schema_version"] != SCHEMA or card["model_id"] != "m2_A0_frozen":
        raise ValueError("wrong release")
    q = card["quantitative_summary"]
    g = _finite(q["track1_pathway_gate"]["z_g"])
    b = _finite(q["track2_fullspec_intensity"]["z_b_ref10_mean"])
    a = _finite(q["joint_a0"]["score_ref10"])
    state = ("discordant" if (g >= 0) != (b >= 0) else
             "concordant_positive" if g >= 0 else "concordant_negative")
    band = "low" if abs(a) < .25 else "middle" if abs(a) < .50 else "high"
    if ((g + b) * .5 != a or q["track_agreement"] != state or
            q["margin_band"] != band or q["primary_track"] != "ref10"):
        raise ValueError("inconsistent A0")
    flags = {k: q["qc_and_scope_flags"][k] for k in _FLAGS}
    if not all(type(x) is bool for x in flags.values()):
        raise ValueError("invalid flags")
    qc = dict(z_g=g, z_b_ref10_mean=b, joint_a0_ref10=a,
              track_agreement=state, margin_band=band, **flags)
    pathways, bins, literature = [], [], []
    for path in card["attributions"]["track1_pathways"]:
        hsa = path["hsa_id"]
        if not re.fullmatch(r"hsa[0-9]{5}", hsa):
            raise ValueError("invalid accession")
        stored = index._db.execute("SELECT disease FROM pathway WHERE hsa=?", (hsa,)).fetchone()
        if stored is None or path["annotation_only"] is not bool(stored[0]):
            raise ValueError("unexpected disease flag")
        if path["annotation_only"]:
            continue
        delta = _finite(path["delta_zg"])
        if not delta:
            raise ValueError("zero-effect pathway")
        pathways.append([hsa, "positive" if delta > 0 else "negative"])
    for item in card["attributions"]["track2_fullspec"]["ref10"]:
        lo, hi = _finite(item["mz_left"]), _finite(item["mz_right"])
        value = _finite(item["contrib_zb"])
        direction = "positive" if value > 0 else "negative"
        if (not 0 <= lo < hi <= 4096 or hi - lo != .5 or (2 * lo) % 1
                or not value or item["direction"] != direction):
            raise ValueError("invalid bin")
        bins.append([lo, hi, direction])
    ids, medium = retrieval_keys(card)
    hits = card["literature"]
    if ids:
        index.verify(ids, medium, hits)
    elif hits:
        raise ValueError("references without eligible pathway")
    for hit in hits:
        row = index._db.execute(_PAPER + " WHERE pmid=?", (hit["pmid"],)).fetchone()
        if row is None or row["digest"] != hit["abstract_sha256"]:
            raise ValueError("abstract mismatch")
        text = _sentences(_verified_text(row))[hit["sentence_index"]]
        if hit["support_scope"] == "pathway_title_only":
            continue
        if approved(text, hit["sentence_sha256"], reviewed):
            literature.append([hit["pmid"], hit["evidence_tier"], text, hit["hsa_id"]])
    return dict(qc=qc, pathways=pathways, bins=bins, literature=literature)
