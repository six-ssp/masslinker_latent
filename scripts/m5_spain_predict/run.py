"""Private Stage A driver. Run only after the independent intake gate has passed."""
from common_a import *
lockdown()
import argparse
import subprocess
import tempfile
import concurrent.futures
from masslinker_latent.evidence import card_v2 as cv
from masslinker_latent.fm.evaluation.lung_release import load_release
from masslinker_latent.llm.rag_guard import open_guarded
from controls import appearance, bin_effects, margins, quality, references, swap_front


def gate_worker(rows, explain, root):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        np.savez(folder / "features.npz",
                 **{k: np.stack([r[k] for r in rows]) for k in FEATURES if k != "area"})
        last = "occlude" if explain else "read"
        for stage in ("MP", "MPE", last):
            subprocess.run([sys.executable, "-B", str(ENG / "gate.py"), stage, tmp],
                           check=True, cwd=ROOT)
        with np.load(folder / (last + ".npz"), allow_pickle=False) as f:
            return dict(f)


def predict_gate(flat, active, tmp, workers):
    groups = []
    for explain, rows in ((True, flat[:active]), (False, flat[active:])):
        for j in range(0, len(rows), 128):
            groups.append((rows[j:j+128], explain))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        calls = [pool.submit(gate_worker, rows, exp, tmp) for rows, exp in groups]
        result = []
        for job in calls:
            result.append(job.result())
            print("gate chunks", len(result), "/", len(calls), flush=True)
    return {k:np.concatenate([r[k] for r in result if k in r]) for k in result[0]}


def write_cards(folder, lock, box, g, scores, rows, refs, src):
    cat = load(P / "kb/local/kegg.json",
        "b3d7fab7d97da747d63dcecd113741d7a07a53d136d85a4f699b74d59d75496b")
    assert [p["accession"] for p in cat] == load(ROOT / "assets/schema.json")["pathways"]
    mapping = load(P / "m4_v2/bins/mapping.json",
        "a45338536556b78abc2a4c5c5b1f1e17e34946bd82fb08c2c5f197affb57d156")
    maps = {"positive": mapping["1"]}
    assert len(maps["positive"]) == 854
    area = np.stack([r["area"] for r in rows])
    desc = g["desc"]
    assert desc.shape == (len(rows), 256, 9)
    qc = quality(src, area, desc)
    count, lo, hi = appearance(area)
    attribution = bin_effects(box, area, refs, scores)
    total = 0
    with open_guarded(P, RAG, RAG_PIN) as rag, (folder / "cards.jsonl").open("x") as out:
        assert "37843028" in rag._policy.pmids
        assert not any(a.pmid == "37843028" for bucket in rag._buckets.values() for a in bucket)
        for i, row in enumerate(rows):
            card = cv.build_card(key=cv.card_key(lock, i, 0), medium="serum", polarity="positive",
                z_g=float(scores["z_g"][i]), single=float(scores["z_b_single"][i]),
                ref5=scores["draws_ref5"][:, i].tolist(),
                ref10=scores["draws_ref10"][:, i].tolist(), observed=int(row["high"].sum()),
                supported=int((desc[i, :, 8] > 0).sum()), count=int(count[i]),
                mz_left=float(lo[i]), mz_right=float(hi[i]), source_checks=qc[i],
                deltas=g["delta"][i].tolist(), bin_effects=attribution[i], catalog=cat,
                mappings=maps, rag=rag)
            total += cv.validate_card(card, cat, maps, rag)
            joint = card["quantitative_summary"]["joint_a0"]
            for name in ("single", "ref5", "ref10"):
                val = scores["a0_" + name][i]
                assert abs(joint["score_" + name] - val) < 1.e-12
                assert (joint["score_" + name] >= 0) == (val >= 0)
            assert all(str(x["pmid"]) != "37843028" for x in card["literature"])
            out.write(cv.canonical(card) + "\n")
    return dict(cards=len(rows), verified_hits=total, excluded_pmid_hits=0)


def packet(tmp, by_method):
    keys, codes, x, fit = [], [], [], []
    for prefix, base in (("", 5), ("post_", 8)):
        for j, name in enumerate(METHODS):
            group = by_method[name]
            start = len(keys)
            for key, r in zip(group[prefix+"keys"], group[prefix+"rows"], strict=True):
                keys.append(key)
                codes.append(base + j)
                v = r["x"].copy().astype(np.float32)
                v[~v[:, :20].any(1)] = 0.
                x.append(v)
                fit.append(r["high"])
            group[prefix+"ml"] = slice(start, len(keys))
    np.savez(tmp / "query.npz", keys=np.array(keys), site=np.array(codes), x=np.stack(x), fit=np.stack(fit))


def assemble(front, roster, hashes):
    groups, rows = {}, []
    for name in METHODS:
        keys = roster[name]["baseline"]
        start = len(rows)
        items = [feature(front, key, hashes[key]) for key in keys]
        rows.extend(items)
        groups[name] = dict(keys=keys, rows=items, refs=references(keys),
                            selection=slice(start, len(rows)), swaps=[], audits=[])
    for name, group in groups.items():
        for seed in (range(3) if name == "POLAR" else ()):
            fake, report = swap_front(group["rows"], seed)
            group["swaps"].append((slice(len(rows), len(rows)+len(fake)), fake))
            group["audits"].append(report)
            rows.extend(fake)
        post_keys = roster[name]["followup"]
        post = [feature(front, k, hashes[k]) for k in post_keys]
        group.update(post_keys=post_keys, post_rows=post,
                     post_selection=slice(len(rows), len(rows)+len(post)),
                     post_refs=references(group["keys"], n_followup=len(post)))
        rows.extend(post)
    return groups, rows


def batch(box, g, ml, group):
    def area(rows):
        return np.stack([a["area"] for a in rows])
    sl = group["selection"]
    refs = group["refs"]
    base = area(group["rows"])
    data = margins(box, g[sl], base, refs)
    data.update(keys=np.array(group["keys"]), references=refs)
    data.update({k:ml[k][group["ml"]] for k in ("ml_single", "ml_batch")})
    for j, (where, fake) in enumerate(group["swaps"]):
        scores = margins(box, g[where], area(fake), refs)
        data.update({"swap%d_"%j+k:v for k, v in scores.items()})
    data.update(post_keys=np.asarray(group["post_keys"]), post_references=group["post_refs"])
    post = margins(box, g[group["post_selection"]], area(group["post_rows"]),
                   group["post_refs"], pool_area=base)
    data.update({"post_" + k:v for k, v in post.items()})
    data.update({"post_" + k:ml[k][group["post_ml"]] for k in ("ml_single", "ml_batch")})
    for key, arr in data.items():
        assert arr.dtype.kind in "Uif" and (arr.dtype.kind == "U" or np.isfinite(arr).all()), key
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--front", type=Path, required=True)
    ap.add_argument("--roster", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    assert 1 <= a.workers <= 12
    front = a.front.resolve(strict=True)
    roster_path = a.roster.resolve(strict=True)
    output = a.output.resolve()
    assert output.is_relative_to(D) and not output.exists()
    preflight()
    scripts = {p.name:sha(p) for p in ENG.glob("*.py")}
    docket = sha(roster_path)
    roster, keys = population(roster_path)
    inputs = {k:sha(front_file(front, k)) for k in keys}
    output.mkdir(mode=0o700, parents=True)
    save(output / "input_lock.json", dict(roster=docket, front=inputs, lung=LUNG_PIN,
                                           rag=RAG_PIN, code=scripts))
    lock = sha(output / "input_lock.json")
    groups, all_rows = assemble(front, roster, inputs)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        tmp = Path(tmp)
        packet(tmp, groups)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            proc = pool.submit(subprocess.run, [sys.executable, "-B", str(ENG / "ml.py"), str(tmp)],
                               check=True, cwd=ROOT)
            gate = predict_gate(all_rows, len(groups["POLAR"]["rows"]), tmp, a.workers)
            proc.result()
        with np.load(tmp / "ml_scores.npz", allow_pickle=False) as f:
            ml = dict(f)
        with np.load(tmp / "reference.npz", allow_pickle=False) as f:
            source = dict(f)
        selection = load(tmp / "ml_lock.json")
    box = load_release(LUNG, LUNG_PIN)
    audits = {}
    for name, group in groups.items():
        scores = batch(box, gate["margin"], ml, group)
        np.savez(output / (name+".npz"), **scores)
        audits[name] = group["audits"]
        if name == "POLAR":
            stats = write_cards(output, lock, box, gate, scores, group["rows"], group["refs"], source)
    assert preflight() == box.params and sha(roster_path) == docket
    assert sha(output / "input_lock.json") == lock
    assert all(sha(front_file(front, k)) == v for k, v in inputs.items())
    assert scripts == {p.name:sha(p) for p in ENG.glob("*.py")}
    files = {name:sha(output / name) for name in ("POLAR.npz", "APOLAR.npz", "HILIC.npz", "cards.jsonl", "input_lock.json")}
    save(output / "receipt.json", dict(format="stage-a-msv-1", lung=LUNG_PIN, rag=RAG_PIN,
         ml=selection, swaps=audits, evidence=stats, files=files))
    print("Phase A receipt", sha(output / "receipt.json"), flush=True)


if __name__ == "__main__":
    main()
