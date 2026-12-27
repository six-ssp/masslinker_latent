"""Independent, additive publication exclusion for MSV000092213.

The original SQLite database, prior M5 policy and model manifests stay read-only.
The caller must store the returned digest separately before any spectrum use.
"""
from hashlib import sha256
import json
from pathlib import Path

from .rag_guard import make_policy, open_guarded

PRIOR = "c87c00d92dabc8bbb7da186dd044d3954e34768b623de5253a5813ea896ea9a4"
PMID = "37843028"
ADDITIONS = {
    "accessions": ("MSV000092213", "PMC10629266"),
    "pmids": (PMID,),
    "dois": ("10.1021/acs.jproteome.3c00356", "10.25345/C5BN9XD04"),
    "centers": (
        "Huelva", "University of Huelva", "Universidad de Huelva", "UHU",
        "Juan Ramón Jiménez", "Juan Ramon Jimenez", "Hospital Juan Ramón Jiménez",
        "Seville", "Sevilla", "Virgen del Rocío", "Virgen del Rocio", "IBiS",
        "University of Seville", "Universidad de Sevilla", "Instituto de Biomedicina de Sevilla",
        "Navarra", "Navarre", "Universidad de Navarra", "University of Navarra",
        "Clínica Universidad de Navarra", "Clinica Universidad de Navarra",
        "Jiménez Díaz", "Jimenez Diaz", "CIBERES", "CIBER de Enfermedades Respiratorias",
        "Centro de Investigación Biomédica en Red de Enfermedades Respiratorias",
        "Centro de Investigacion Biomedica en Red de Enfermedades Respiratorias",
        "Cusco", "Cuzco", "韦尔瓦", "塞维利亚", "纳瓦拉",
    ),
}


def extend(extra):
    if set(extra) != set(ADDITIONS):
        raise ValueError("incomplete parent policy")
    return {key: sorted(set(extra[key]).union(values)) for key, values in ADDITIONS.items()}


def seal(root, previous, destination):
    raw = Path(previous).read_bytes()
    if sha256(raw).hexdigest() != PRIOR:
        raise ValueError("unexpected parent policy")
    parent = json.loads(raw)
    updated = make_policy(root, extra=extend(parent["extra"]))
    if parent["pins"] != updated["pins"] or parent["version"] != updated["version"]:
        raise ValueError("archive changed")
    path = Path(destination)
    payload = (json.dumps(updated, ensure_ascii=False, sort_keys=True, indent=2)+"\n").encode()
    with path.open("xb") as f:
        f.write(payload)
    path.chmod(0o400)
    return sha256(payload).hexdigest()


def audit(root, path, pin):
    """Check the source row, its exclusion, the entire index and all single-key lookups."""
    with open_guarded(root, path, pin) as index:
        row = index._db.execute(
            "SELECT pmid, doi FROM article WHERE pmid=?", (PMID,)).fetchone()
        if (not row or row["doi"].lower() != ADDITIONS["dois"][0]
                or index._policy.reason(row) != "pmid"):
            raise ValueError("expected original article denied by PMID")
        anchors = {entry.pmid for group in index._buckets.values() for entry in group}
        if anchors & index._policy.pmids:
            raise ValueError("excluded reference in index")
        queries = checked = 0
        for key in sorted(index._ids):
            for medium in ("serum", "plasma"):
                hits = index.retrieve([key], medium)
                if any(h["pmid"] in index._policy.pmids for h in hits):
                    raise ValueError("excluded reference retrieved")
                queries += 1
                checked += index.verify([key], medium, hits)
        return dict(sha256=pin, parent=PRIOR, raw_present=1, searchable_target=0,
                    indexed_target=0, returned_target=0, queries=queries,
                    verified=checked, indexed_pmids=len(anchors),
                    searchable=index.counts["searchable"],
                    denied=index.counts["blocked_pmids"])
