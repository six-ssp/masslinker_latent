"""Screen public study metadata, independent of labels and prediction code.

The broad organ and medium counters are retrieval diagnostics. They cannot
establish matrix, method, subject independence, or clinical eligibility.
"""
import json
import re
from collections import Counter
from pathlib import PurePosixPath
from urllib.request import Request, urlopen
from urllib.parse import urlencode, urlsplit
from hashlib import sha256
import unicodedata

BASE = "https://massive.ucsd.edu/ProteoSAFe/"
lung = r'\blung|pulmonar|nsclc|\b(?:luad|lusc|sclc)\b|\bbronchogen|bronchoalveolar|thoracic'
renal = r'\brenal|\bkidney|nephro|\b(?:cc|ch|p)?rcc\b|\bkirc|\bkirp|\bkich|grawitz'
panc = r'pancrea|\bpdac|panc-?1|\bpaca\b|\bpaad\b'
pan = r'pan[- ]?cancer|multi[- ]?cancer|multi[- ]?tumor|multi[- ]?tumour|multiple (?:cancers|tumors|tumours|cancer types)|various (?:cancers|tumors|tumours|cancer types)'
allorgan = '|'.join((lung, renal, panc, pan))
cancer = r'cancer|malignan|carcinom|metasta|neoplas|tumou?r|nodule|oncolog|\brcc|\b(?:luad|lusc|sclc|pdac|nsclc|ccrcc|prcc|kirp|kich|kirc)\b'
matrix = r'\bplasma\b|s[eé]r[au](?:m)?\b|blood|circulating|bloodborne|ha?ematologic'
omics = r'metabol|lipid|metabono|small molecules|small-molecul|\bgnps|lipidom|metaboli|untargeted|glycom|chromatography'

supplement = r'metabolom|metabonom|lipidom|small[ -]molecule|GNPS'


def massive_screen(rows, exclusions):
    """Return title/description/keyword matches for later independent checks."""
    counts = Counter()
    seen, leads = set(), {}
    for row in rows:
        key = row["dataset"]
        if key in seen or not re.fullmatch(r"MSV[0-9]{9}", key):
            raise ValueError("bad accession or duplicate")
        seen.add(key)
        text = " ".join(str(row.get(k) or "") for k in ("title", "description", "keywords"))
        counts["total"] += 1
        if not re.search(allorgan, text, re.I):
            continue
        counts["site_terms"] += 1
        if not re.search(cancer, text, re.I):
            continue
        counts["oncology_terms"] += 1
        if re.search(matrix, text, re.I):
            counts["blood_terms"] += 1
        elif re.search(omics, text, re.I) and re.search(supplement, text, re.I):
            counts["expanded"] += 1
        else:
            continue
        if key not in exclusions:
            leads[key] = row["task"]
    return dict(counts), leads


def _massive_rows(html):
    """Keep technical rows private. Never log a filename or an XML source field."""
    payload = html.split("var dataset_files = ", 1)
    if len(payload) != 2:
        raise ValueError("missing public directory")
    doc, _ = json.JSONDecoder(strict=False).raw_decode(payload[1])
    rows = doc["row_data"]
    if not rows or len(rows) != int(doc["total_rows"]):
        raise ValueError("incomplete public directory")
    return rows


def technical_directory(html):
    """Count files by technical collection. Skip sample annotation collections."""
    rows = _massive_rows(html)
    counts = Counter()
    allowed = {".mzml", ".mzxml", ".raw", ".wiff", ".scan", ".cdf", ".xml"}
    for row in rows:
        if row["collection"] not in {"ccms_peak", "peak", "raw"}:
            continue
        name = row["name"].casefold()
        ext = PurePosixPath(name).suffix
        if ext in allowed:
            kind = "mzdata_name" if ext == ".xml" and "mzdata" in name else ext
            counts[row["collection"] + "/" + kind] += 1
    return dict(counts)


LIGHTS = "https://www.ebi.ac.uk/ebisearch/ws/rest/metabolights"
MW = "https://www.metabolomicsworkbench.org/rest/study/study_id/"
QUERIES = (
    "(blood OR plasma OR serum OR circulating OR sera) AND (cancer* OR malignan* OR tumor* OR tumour* OR carcinoma* OR neoplasm* OR diagnos* OR metasta*)",
    "renal OR kidney OR RCC OR ccRCC OR KIRC OR nephrectomy",
    "renal* OR kidney* OR rcc* OR ccrcc* OR KIRC* OR KIRP OR PRCC OR CRCC OR nephrectomy OR nephroblastoma OR \"clear cell\" OR nephroma*",
    "nephrectom* OR nephroblastom* OR onco*cytoma OR nephrocarcinom* OR nephron* OR adrenal* OR renal-cell OR nephron-sparing OR urolog* OR genitourinary OR \"clear cell\" OR papillary OR kidney* OR cc-RCC OR RCC*",
    "chromophobe OR KIRP OR KICH OR \"clear cell\" OR sarcomatoid OR nephric OR kidney OR nephro* OR \"von Hippel\" OR angiomyolipoma",
    "lung OR pulmonary OR NSCLC OR LUAD OR LUSC OR SCLC OR adenocarcinoma OR nodule OR nodules",
    "bronchogenic OR bronchial OR NSCLCs OR NSCL OR NSLC OR NSCLC* OR SCLC* OR LUAD* OR LUSC* OR pulmonary* OR lung* OR mesothelioma OR \"non small cell\"",
    "broncho* OR nodul* OR thoracic OR respiratory OR pneumon* OR \"squamous cell\" OR \"adenocarcinoma\" OR \"non-small-cell\" OR \"small-cell\" OR \"small cell\" OR lepidic",
    "pancreatic OR pancreas OR PDAC OR PAAD OR pancreatitis",
    "pancrea* OR PDAC* OR PAAD OR IPMN OR periampullary OR \"ductal adenocarcinoma\"",
    "IPMN* OR PACA* OR periampullary OR \"exocrine\" OR ductal OR \"mucinous\" OR \"CA 19-9\" OR \"CA19-9\" OR panc*",
)


def _metadata(url):
    """Fixed metadata endpoints only. No file download URL as a parameter to the CLI."""
    with urlopen(url, timeout=60) as response:
        data = response.read(64_000_001)
    if not data or len(data) > 64_000_000:
        raise ValueError("unexpected metadata size")
    return data


def registry_keys(ledger):
    """Pass the private, deduplicated development set plus two rejected studies."""
    if len(ledger) != 161 or not {"ST001937", "ST002498"} <= set(ledger):
        raise ValueError("incomplete exclusion set")
    if not all(re.fullmatch(r'(?:ST|MTBLS|MSV|Zenodo)\d+', k) for k in ledger):
        raise ValueError("invalid identifier")
    return set(ledger)


def _clean(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if c.isalnum())


def _id(x):
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", x.strip().casefold()).rstrip(".")


def intersections(ledger, study, *, projects=(), pmids=(), dois=(), sites=()):
    """Flag shared identifiers and site strings. Absence is not proof of unique people.

    Pass canonical names and known variants. Review parent institutions, mirrors,
    author affiliations and previous local use separately before selection.
    """
    if not study or not ledger:
        raise ValueError("need accession and registry")
    fields = {"projects": projects, "pmids": pmids, "dois": dois}
    hits = {"accession": [study] if study in ledger else []}
    for name, terms in fields.items():
        query = {_id(t) for t in terms if t.strip()}
        hits[name] = sorted(k for k, row in ledger.items()
                            if query.intersection(_id(t) for t in row[name]))
    aliases = [_clean(s) for s in sites if _clean(s)]
    hits["sites"] = sorted(k for k, row in ledger.items()
                           if any(a in _clean(s) for a in aliases for s in row["sites"]))
    return hits


def accession_papers(accession):
    """Follow literature links conservatively. A co-mention need not be a primary report."""
    if not re.fullmatch(r"(?:ST|MTBLS|MSV|PXD|Zenodo)\d+", accession):
        raise ValueError("invalid accession")
    query = f'SRC:MED AND (ACCESSION_ID:"{accession}" OR "{accession}")'
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urlencode(
        dict(query=query, format="json", resultType="lite", pageSize=300))
    data = json.loads(_metadata(url))
    rows = data["resultList"]["result"]
    if data["hitCount"] != len(rows):
        raise ValueError("truncated publication list")
    return {r["pmid"]: r.get("doi", "") for r in rows if r.get("pmid")}


# Study-level recall checks. These terms identify leads, never eligibility.
EXTRA_QUERIES = (
    "pancancer OR \"pan-cancer\" OR \"pan cancer\" OR \"multi cancer\" OR \"multiple cancers\" OR \"solid tumours\" OR \"solid tumors\" OR \"tumor types\" OR \"cancer types\" OR \"tumour types\" OR MCED OR \"early cancer\" OR \"neoplastic disease\" OR \"oncology\" OR \"tumor markers\" OR \"cancer detection\" OR carcinoma*",
    "(blood OR plasma OR serum OR circulating OR sera) AND (neopla* OR malignan* OR prognos* OR biomarker* OR screen* OR detect* OR diagnos* OR tumor* OR tumour* OR cancer* OR carcino* OR onco*)",
    "(blood OR plasma OR sera OR serum) AND (human OR patient*) AND (untargeted OR metabolomics OR LCMS OR lipidom* OR metabolit*)",
)
_MSV_BLOOD = r'\b(?:serum|s[eé]ra|s[eé]rum|plasma(?:tic)?|blood|whole[- ]blood|serum[- ]derived|blood[- ]based|circulating|hematic|ha?ematolog\w+|bloodstream|bloodborne|serologic\w+|serolog\w+|venous|plasmatic|systemic|liquid biops\w+|peripheral|bm plasma|[hs]p\smatrix)\b'
_MSV_ONCOLOGY = r'neoplas|malignan|carcin|cancer|canc[eé]r|tumou?r|oncolog|metasta|nodul|adenoma|pan[- ]?cancer|antineoplas|oncogen|tumour|adenoca|multicancer|multi[- ]?cancer|solid lesion|\b(?:nsclc|lusc|luad|sclc|lca|lcad|adc|luac|ccrcc|rcc|prcc|chrcc|kirc|kirp|kich|pdac|pcc|paca|paad|brca|lcc|ncc|cancerous|carcinoid|cancro|ipmn|crcc|pnet|pda)\b'
_MSV_SMALL_MOLECULES = r'metabolom|metabonom|metabolite[ -]profil|lipidom|metabolic profil|untargeted|non[ -]?targeted|gnps|lipid profil|small[ -]molecul'
_MSV_ORGAN = r'bronch|lung|pulmonar|respirator|thorac|\b(?:lca|lcad|luac|lcc|ncc|ggo|ggn|luad|nsclc|sclc|lusc|cclc|ccrcc|rcc|prcc|chrcc|kirc|kirp|kich|pdac|pcc|paca|paad|ipmn|crcc|pnet|pda)\b|ren[ao]l|kidney|nephro|grawitz|clear[ -]?cell|pancr|pan[ck][-\s]?1|ductal|periampullary|ampullary|pan[- ]?tumor|pan[- ]?cancer|multi[- ]?cancer|various cancer|multiple cancer|pan[- ]?oncolog|mixed cancer|solid tumor|multi[- ]?organ|multiple organ|urothel|renocell'
_MW_SOURCE = r'(?<![a-z])(blood|serum|plasma|sera|other|unknown|venous|whole blood|serums|unspecified|systemic circulation|dried blood spots?|biofluid|platelets?|liquid biopsy|peripheral blood|erythrocytes?)(?![a-z])'
_MW_ORGAN = r"\b(?:lung|pulmonary|bronchi|renal|kidney|pancrea|RCC|ccRCC|KIRC|LUAD|NSCLC|SCLC|PDAC|NSCLS|PanCA|PDX|PanC|renal cell|thoracic)"
_MW_CANCER = r'cancer|carcinoma|tumou?r|malignan\w*|neoplasm|nodule|metasta\w+|oncolo\w+|leuk\w+|adenoma|\bRCC|ccRCC|NSCLC|SCLC|LUAD|PDAC|KIRC|LUSC|Wilms|oncogen\w*'


def massive_recheck(rows, exclusions):
    """Allow missing organ names and deduplicate overlapping searches."""
    _, first = massive_screen(rows, set())
    counts = Counter()
    new = set()
    for row in rows:
        key = row["dataset"]
        text = " ".join(str(row.get(k) or "") for k in ("title", "keywords", "description")).casefold()
        if not re.search(_MSV_SMALL_MOLECULES, text):
            continue
        blood = bool(re.search(_MSV_BLOOD, text))
        oncology = bool(re.search(_MSV_ONCOLOGY, text))
        organ = bool(re.search(_MSV_ORGAN, text))
        for name, matched in (("blood", blood), ("blood_cancer", blood and oncology), ("organ", organ)):
            if matched:
                counts[name] += 1
                if key not in first:
                    counts[name+"_extra"] += 1
        if (blood or organ) and key not in first and key not in exclusions:
            new.add(key)
    return dict(counts), sorted(new)


def workbench_recheck(studies, sources, diseases, exclusions):
    """Permit unspecified material or platforms. Only use study-level terms."""
    from collections import defaultdict
    studies, sources = list(studies), list(sources)
    _, first = workbench_screen(studies, sources, exclusions)
    skip = set(first) | set(exclusions)
    matrices, terms = defaultdict(set), defaultdict(set)
    for row in sources:
        matrices[row["Study ID"]].add(row["Sample source"])
    for row in diseases:
        terms[row["Study ID"]].add(row["Disease"])
    remaining = {r["study_id"]: r for r in studies if r["study_id"] not in skip
                 and re.search("human|Homo sapiens", r.get("species") or "", re.I)}
    broad, review = set(), set()
    for key, row in remaining.items():
        source = " ".join(sorted(matrices[key]))
        title = row.get("study_title") or ""
        platform = row.get("analysis_type") or ""
        text = title+" "+" ".join(sorted(terms[key]))
        organ = re.search(_MW_ORGAN, text, re.I)
        oncology = re.search(_MW_CANCER, text, re.I)
        if not matrices[key] or re.search(_MW_SOURCE, source+" "+title, re.I):
            broad.add(key)
            if (organ or oncology or not platform or "Blood" not in matrices[key]
                    or re.search("^(MS|API-MS|APCI-MS)$|LC-MS", platform, re.I)):
                review.add(key)
        if organ and oncology and not re.search(
                "cell|tissue|lung|urine|kidney|pancrea|breath|tumor|media|saliva|fluid", source, re.I):
            review.add(key)
    return {"remaining": len(remaining), "broad": len(broad)}, sorted(review)


def replay_mzdata_prefixes(rows, study, ledger, receipts, blocks, reader):
    """Rebind the three existing prefixes to the current directory, offline.

    Receipts must be pinned by the caller. No acquisition or result keys leave
    this function. This checks the reader only, never any clinical endpoint.
    """
    from .mzdata_prefix import CAP, check_prefix
    if study in registry_keys(ledger) or reader is None:
        raise ValueError("excluded study or missing C++ reader")
    selected = positive_mzdata_entries(rows, study)
    if len(receipts) != 3 or len(blocks) != 3:
        raise ValueError("expected exactly three original header probes")
    seen = set()
    for entry, record, data in zip(selected, receipts, blocks):
        fingerprint = sha256(data).hexdigest()
        if (fingerprint in seen or len(data) != CAP or record["bytes"] != CAP
                or record["size"] != int(entry["size"]) or record["size"] <= CAP*2
                or record["key"] != sha256(entry["file_descriptor"].encode()).hexdigest()
                or record["sha"] != fingerprint):
            raise ValueError("directory, receipt or prefix mismatch")
        seen.add(fingerprint)
    results = [check_prefix(data, reader=reader) for data in blocks]
    return {"headers": len(results), "bytes": sum(r["bytes"] for r in results),
            "complete_positive_ms1": sum(r["positive_ms1"] for r in results),
            "cpp_matches": sum(r["cpp_checked"] for r in results)}


def lights_screen(exclusions, *, expanded=False):
    seen = set()
    for query in (QUERIES + EXTRA_QUERIES if expanded else QUERIES):
        offset = 0
        while True:
            data = json.loads(_metadata(LIGHTS + "?" + urlencode(dict(
                query=query, size=100, start=offset, format="json",
                fields="name,study_title,title,description,organism,technology"))))
            for row in data["entries"]:
                if re.fullmatch(r"MTBLS\d+", row["id"]):
                    seen.add(row["id"])
            offset += len(data["entries"])
            if offset >= int(data["hitCount"]):
                break
            if not data["entries"]:
                raise ValueError("incomplete EBI response")
    return len(seen), sorted(seen - set(exclusions))


def workbench_screen(studies, sources, exclusions):
    """Broad recall first. Check the entire returned set, including non-cancer titles."""
    blood = {row["Study ID"] for row in sources if row["Sample source"] == "Blood"}
    found = {r["study_id"] for r in studies
             if re.search("human|Homo sapiens", r.get("species") or "", re.I)
             and "LC-MS" in (r.get("analysis_type") or "")
             and (r["study_id"] in blood or
                  re.search("plasma|serum|blood|sera", r.get("study_title") or "", re.I))}
    return len(found), sorted(found - set(exclusions))


def workbench_candidates(exclusions):
    return workbench_screen(json.loads(_metadata(MW+"ST/summary")).values(),
                            json.loads(_metadata(MW+"ST/source")).values(), exclusions)


def _extensions(tree):
    if isinstance(tree, dict):
        yield from _extensions(list(tree.values()))
    elif isinstance(tree, list):
        for item in tree:
            yield from _extensions(item)
    elif isinstance(tree, str):
        ext = re.search(r"\.((?:mzml|mzxml|raw|wiff|d|cdf|abf|mzdata|lcd|mgf)(?:\.zip|\.gz)?"
                        r"|zip|gz|rar|7z|arw|wiff\.scan)/?$", tree, re.I)
        if ext:
            yield tree, ext[1].lower()


def directory(study, task=None):
    """Count technical extensions only. Check methods and actual headers separately."""
    if re.fullmatch(r"MTBLS\d+", study):
        base = "https://www.ebi.ac.uk/metabolights/ws/studies/"
        url = base + study + "/public-data-files?file_match=true&folder_match=true"
        return dict(Counter(dict(_extensions(json.loads(_metadata(url)))).values()))
    if re.fullmatch(r"ST\d{6}", study):
        archives = json.loads(_metadata(MW + study + "/files"))["compressed_file_content"]
        return dict(Counter(PurePosixPath(row["name"]).suffix.lower()
                            for entries in archives.values() for row in entries))
    if re.fullmatch(r"MSV\d{9}", study) and re.fullmatch(r"[0-9a-f]{32}", task or ""):
        return technical_directory(_metadata(BASE + "dataset_files.jsp?task=" + task).decode("latin-1"))
    raise ValueError("expected a technical directory")


def positive_mzdata_entries(rows, study):
    """Return three private locators, never their clinical interpretation."""
    if not re.fullmatch(r"MSV\d{9}", study):
        raise ValueError("unexpected accession")
    chosen = [r for r in rows if r["collection"] == "raw"
              and "positive" in r["file_descriptor"].casefold()
              and r["file_descriptor"].casefold().endswith(".xml")
              and not re.search("qc|blank|pool|stdmix|mixstd", r["file_descriptor"], re.I)]
    paths = {r["file_descriptor"] for r in chosen}
    if (len(chosen) < 3 or len(chosen) != len(paths)
            or any(not p.startswith("f."+study+"/") or ".." in PurePosixPath(p).parts for p in paths)):
        raise ValueError("missing or ambiguous technical entries")
    return sorted(chosen, key=lambda r: sha256(("20261227:"+r["file_descriptor"]).encode()).digest())[:3]


def sample_entries(study, task, ledger):
    """Preselect three metadata rows only after independent eligibility review."""
    if study in registry_keys(ledger) or not re.fullmatch(r"[0-9a-f]{32}", task):
        raise ValueError("excluded study or invalid task")
    html = _metadata(BASE + "dataset_files.jsp?task=" + task).decode("latin-1")
    return positive_mzdata_entries(_massive_rows(html), study)


def massive_prefix(row, ledger):
    """One bounded request. Caller controls pacing. No automatic retries on 429."""
    from .mzdata_prefix import CAP, limited_header
    match = re.fullmatch(r"f\.(MSV\d{9})/(.+\.xml)", row["file_descriptor"], re.I)
    size = int(row["size"])
    if (not match or row["collection"] != "raw" or size <= 2*CAP
            or match[1].upper() in registry_keys(ledger)
            or "positive" not in match[2].casefold()
            or ".." in PurePosixPath(match[2]).parts):
        raise ValueError("invalid locator or size")
    url = "https://dashboard.gnps2.org/downloadlink?" + urlencode(
        {"usi": "mzspec:"+match[1]+":"+match[2]})
    with urlopen(url, timeout=25) as r:
        link = r.read(1800).decode().strip(' "\n')
    parts = urlsplit(link)
    if (parts.scheme, parts.netloc, parts.path) != (
            "https", "massive.ucsd.edu", "/ProteoSAFe/DownloadResultFile"):
        raise ValueError("unexpected archive origin")
    req = Request(link, headers={"Range": f"bytes=0-{CAP-1}", "Accept-Encoding": "identity"})
    with urlopen(req, timeout=45) as r:
        if r.url != link:
            raise ValueError("unexpected redirect")
        return limited_header(r, size)


def survey(ledger, *, expanded=False):
    """Refresh study-level indices. No automatic raw-data requests."""
    excluded = registry_keys(ledger)
    rows = json.loads(_metadata(BASE+"datasets_json.jsp").decode("latin-1"), strict=False)["datasets"]
    counts, leads = massive_screen(rows, excluded)
    if not expanded:
        return {"MassIVE": (counts, sorted(leads)), "MetaboLights": lights_screen(excluded),
                "Workbench": workbench_candidates(excluded)}
    indices = [json.loads(_metadata(MW+"ST/"+key)).values() for key in ("summary", "source", "disease")]
    return {"MetaboLights_combined": lights_screen(excluded, expanded=True),
            "MassIVE_extra": massive_recheck(rows, excluded),
            "Workbench_extra": workbench_recheck(*indices, excluded)}


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Study metadata only")
    parser.add_argument("ledger", type=Path, help="private study-keyed registry")
    parser.add_argument("--expanded", action="store_true", help="include organ-independent searches")
    options = parser.parse_args()
    report = survey(json.loads(options.ledger.read_bytes()), expanded=options.expanded)
    print(json.dumps({k: [n, len(rows)] for k, (n, rows) in report.items()}))
