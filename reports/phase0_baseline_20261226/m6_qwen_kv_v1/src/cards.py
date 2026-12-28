"""M6 Track B. Same M4 prompt/guard with an explicitly rebound quantitative record.

The legacy keys z_g and z_b stand for the T2 and direct intensity blocks of
one ridge fit. Their arithmetic mean reconstructs its actual 10-reference
decision margin. No subject identifier, study, outcome or calibration metadata
is included in a prompt or its teacher completion.
"""
from hashlib import sha256
from functools import lru_cache
import json
import os
from pathlib import Path

from masslinker_latent.llm import protocol
from masslinker_latent.llm.guard import verify_or_reject
from masslinker_latent.llm.response_audit import STEP1, _parse, audit_response

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
PRIVATE = ROOT/'private/cards'
DENY = '1cc34a1cf59213274bda9705421d6fe4ed1947370a8d94e8663d7a5d177df969'
REVIEW = 'b7b223ea2e7f1556e074c635f79bfd4aded6c4557c4313fffcd8e70fbc681208'
EXCLUDED = '37843028'
messages, sft_target, present = protocol.messages, protocol.sft_target, protocol.present


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    import hashlib
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path, digest=None):
    if digest is not None:
        require(sha(path) == digest, 'invalid checksum '+path.name)
    return json.loads(path.read_bytes())


def save(path, data):
    payload = (protocol.compact(data)+'\n').encode()
    if path.exists():
        require(path.read_bytes() == payload, 'immutable file mismatch '+path.name)
    else:
        temp = path.with_suffix('.partial')
        temp.write_bytes(payload)
        temp.chmod(0o400)
        temp.replace(path)
    return sha(path)


def _verified(name):
    manifest = read(PRIVATE/'manifest.json')
    return read(PRIVATE/name, manifest['files'][name])


def load(fold):
    """Return records in input-bank order. No unused external cards in CV folds."""
    require(type(fold) is int and fold in (0, 1, 2, 3), 'unknown card partition')
    rows = _verified(f'fold{fold}.json')
    n = (874, 693, 794, 693)[fold]
    require(len(rows) == 874 and all(r is not None for r in rows[:n])
            and all(r is None for r in rows[n:]), 'unexpected record order')
    return rows


@lru_cache(maxsize=1)
def _blocked():
    values = frozenset(_verified('blocked.json'))
    require(EXCLUDED in values, 'missing M5 exclusion')
    return values


def audit(text, record, ended=True, *, original=None, blocked=None):
    """Review the actual presentation. Never substitute card values into predictions."""
    blocked = _blocked() if blocked is None else blocked
    row = audit_response(text, record, original=original, blocked=blocked)
    ok, errors = verify_or_reject(text, record, blocked)
    if not ended:
        ok = False
        errors += ('unfinished',)
    item = _parse(text) or {}
    q = protocol.shown(record['qc'])
    parsed = item.get(STEP1)
    exact = isinstance(parsed, dict) and all(
        type(parsed.get(k)) in (int, float) and parsed[k] == q[k] for k in protocol.SCORES)
    abstain = row['leaning'] == 'abstain'
    invented = any(row[k+'_invented'] for k in ('hsa', 'bin', 'pmid'))
    row.update(guard_ok=bool(ok), reasons=list(errors), ended=bool(ended),
               numeric_exact=int(exact), abstain=int(abstain),
               invented=int(invented), improper=int(row['accepted'] and row['expected_defer']),
               direction_error=int(row['accepted'] and not row['leaning_ok']))
    return row


def _sentence(index, hit, approved):
    from masslinker_latent.evidence.rag_v2 import _PAPER, _sentences, _verified_text
    from masslinker_latent.llm.evidence_input import approved as safe
    require(hit['pmid'] not in index._policy.pmids and hit['pmid'] != EXCLUDED, 'denied paper')
    row = index._db.execute(_PAPER+' WHERE pmid=?', (hit['pmid'],)).fetchone()
    require(row is not None and row['digest'] == hit['abstract_sha256'], 'unverified abstract')
    quote = _sentences(_verified_text(row))[hit['sentence_index']]
    if hit['support_scope'] == 'pathway_title_only' or not safe(quote, hit['sentence_sha256'], approved):
        return None
    return [hit['pmid'], hit['evidence_tier'], quote, hit['hsa_id']]


def _make_record(row, medium, index, reviewed):
    ids = [x[0] for x in row['pathways']]
    hits = index.retrieve(ids, medium)
    require(index.verify(ids, medium, hits) == len(hits), 'RAG locator mismatch')
    quotes = [_sentence(index, h, reviewed) for h in hits]
    record = protocol.select(dict(row, literature=[q for q in quotes if q]))
    require(len(record['pathways']) >= 2 and len(record['bins']) >= 2, 'insufficient attribution')
    links = []
    for pmid, tier, quote, hsa in record['literature']:
        hit = next(h for h in hits if h['pmid'] == pmid)
        require(hit['hsa_id'] == hsa and hit['evidence_tier'] == tier and
                sha256(quote.encode()).hexdigest() == hit['sentence_sha256'] in reviewed,
                'unreviewed quote')
        links.append(hit)
    return record, links, len(hits)


def prepare():
    """Retrieve only through the M5 deny overlay, under the exact M4 review list."""
    from masslinker_latent.llm.rag_guard import open_guarded
    from .cards_quant import generate
    os.umask(0o077)
    PRIVATE.mkdir(exist_ok=True, parents=True)
    review = read(BASE/'m4_qwen_v1/input/verified.json', REVIEW)
    reviewed = frozenset(review['hashes'])
    require(len(reviewed) == 21, 'unexpected M4 sentence list')
    policy = BASE/'m5_spain_v1/rag/denied.json'
    files, counts = {}, {}
    with open_guarded(BASE, policy, DENY) as index:
        blocked = frozenset(index._policy.pmids)
        require(EXCLUDED in blocked and not any(a.pmid in blocked
                for group in index._buckets.values() for a in group), 'invalid deny overlay')
        files['blocked.json'] = save(PRIVATE/'blocked.json', sorted(blocked))
        allow = {h for h, disease in index._db.execute('SELECT hsa, disease FROM pathway')
                 if not disease}
        quantitative, proof = generate(allow)
        files['quantitative.json'] = save(PRIVATE/'quantitative.json', proof)
        for fold, group in enumerate(quantitative):
            records, links = [], []
            verified = 0
            for entry in group:
                if entry is None:
                    records.append(None)
                    links.append([])
                    continue
                record, hits, n = _make_record(*entry, index, reviewed)
                ok, errors = verify_or_reject(sft_target(record), record, blocked)
                require(ok and not errors, 'protocol rejection of deterministic teacher')
                records.append(record)
                links.append(hits)
                verified += n
            files[f'fold{fold}.json'] = save(PRIVATE/f'fold{fold}.json', records)
            files[f'locators{fold}.json'] = save(PRIVATE/f'locators{fold}.json', links)
            all_hits = [x for row in links for x in row]
            counts[str(fold)] = dict(cards=sum(r is not None for r in records), verified=verified,
                                     quoted=len(all_hits), any=sum(map(bool, links)),
                                     papers=len({h['pmid'] for h in all_hits}),
                                     sentences=len({h['sentence_sha256'] for h in all_hits}),
                                     tier1=sum(h['evidence_tier'] == 'biofluid_abstract'
                                               for h in all_hits))
            print('ready', fold, counts[str(fold)], flush=True)
        manifest = dict(files=files, approved=REVIEW, policy=DENY, roster=0, counts=counts,
                        searchable=index.counts['searchable'], blocked=len(blocked),
                        exclusions_hit=0, version='m6-t2-ridge10')
    print('manifest', save(PRIVATE/'manifest.json', manifest), flush=True)


def summarize():
    from .cards_audit import summarize as score
    return score()


if __name__ == '__main__':
    prepare()
