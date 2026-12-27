"""Phase B only. Read pinned POLAR evidence and emit private, sealed answers.

No clinical table argument, training path, generation retries or answer repairs.
Use an independent digest for the Phase A receipt. --check-only needs no GPU.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from masslinker_latent.evidence.card_v2 import canonical, card_key, validate_card
from masslinker_latent.llm.evidence_input import project
from masslinker_latent.llm.freeze_audit import audit_streams
from masslinker_latent.llm.protocol import ARMS, compact, messages, permutation, present, select
from masslinker_latent.llm.rag_guard import open_guarded
from masslinker_latent.llm.response_audit import _parse
from masslinker_latent.llm.spain_exclusions import PMID

ADAPTER = "97d11f3d2eb0dce671d99842e54be29ce01367b6c3eaf3afb14ed3468d838eb5"
POLICY = "1cc34a1cf59213274bda9705421d6fe4ed1947370a8d94e8663d7a5d177df969"
DECODE = "64e0c83eaadc11a29b77ba98c70253e5acff646064b3a85729d6031a97098b7c"
REVIEW = "b7b223ea2e7f1556e074c635f79bfd4aded6c4557c4313fffcd8e70fbc681208"
POSTCHECK = "777f3d479de95e5f2fac1d232f728770d040d9311074b391f589cd3906accf41"
DEVELOPMENT = "2934dfddf8b7d38b5f34b86091a631c1ab092bd0a9fd0cf909061762a1245598"
MAPPING = "a45338536556b78abc2a4c5c5b1f1e17e34946bd82fb08c2c5f197affb57d156"
BATCH, CAPACITY, LIMIT, PREFILL = 44, 1312, 384, 4


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pin(path, expected):
    require(digest(path) == expected, "SHA-256 mismatch for " + path.name)
    return path


def load(path, expected):
    return json.loads(pin(path, expected).read_bytes())


def publish(path, text):
    """Atomic no-overwrite checkpoint. A restart can only retain identical bytes."""
    data = (text + "\n").encode()
    expected = hashlib.sha256(data).hexdigest()
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            temp = Path(folder)/"writing"
            with temp.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            temp.chmod(0o400)
            os.link(temp, path)
    pin(path, expected)
    return expected


def release(root):
    frozen, old = root/"m4_freeze_v1", root/"m4_qwen_v1"
    adapter = frozen/"release_qwen"
    manifest = load(adapter/"manifest.json", ADAPTER)
    pin(adapter/"adapter.safetensors", manifest["weights_sha256"])
    plan = load(frozen/"decode_plan.json", DECODE)
    recipe = load(frozen/"recipe.json", manifest["recipe_sha256"])
    code = ROOT/"masslinker_latent/llm"
    pin(code/"protocol.py", manifest["protocol_sha256"])
    for definition in (plan, recipe):
        for name, value in definition["inputs"].items():
            if name.startswith("masslinker_latent/llm/"):
                pin(ROOT/name, value)
    require((plan["batch"], plan["cap"], plan["limit"], tuple(plan["arms"])) ==
            (BATCH, CAPACITY, LIMIT, ARMS), "different decoding configuration")
    base = load(old/"base.json", manifest["base_sha256"])
    location = Path(base["local"])
    require(len(base["files"]) == 12, "incomplete Qwen3 base")
    for name, value in base["files"].items():
        pin(location/name, value)
    pin(location.parent/"results.json", base["source"])
    return location, adapter, manifest


def panel(directory, receipt_sha256):
    # Read only the explicit allowlist of quantitative inputs from Phase A.
    files = load(directory/"receipt.json", receipt_sha256)["files"]
    for name in ("cards.jsonl", "input_lock.json", "POLAR.npz"):
        pin(directory/name, files[name])
    with np.load(directory/"POLAR.npz", allow_pickle=False) as data:
        keys = data["keys"].astype(str).tolist()
        numbers = [data[k] for k in ("z_g", "z_b_ref10", "a0_ref10")]
    require(len(keys) >= 20 and keys == sorted(set(keys)) and
            all(re.fullmatch("[a-f0-9]{64}", k) for k in keys), "invalid POLAR keys")
    require(all(v.shape == (len(keys),) and np.isfinite(v).all() for v in numbers),
            "invalid frozen quantitative input")
    lines = (directory/"cards.jsonl").read_text(encoding="utf-8").splitlines()
    require(len(lines) == len(keys), "different card count")
    cards = []
    for i, line in enumerate(lines):
        card = json.loads(line)
        require(canonical(card) == line and
                card["card_id"] == card_key(files["input_lock.json"], i, 0) and
                card["acquisition"] == {"medium": "serum", "polarity": "positive"},
                "wrong card, order or acquisition")
        q = card["quantitative_summary"]
        observed = (q["track1_pathway_gate"]["z_g"],
                    q["track2_fullspec_intensity"]["z_b_ref10_mean"],
                    q["joint_a0"]["score_ref10"])
        require(all(abs(x - y[i]) <= 1e-12 for x, y in zip(observed, numbers)),
                "card and sealed POLAR scores differ")
        cards.append(card)
    return keys, cards


def evidence(root, cards):
    denied = root/"m5_spain_v1/rag/denied.json"
    policy = load(denied, POLICY)
    catalog = load(root/"kb/local/kegg.json", policy["pins"]["kegg"])
    maps = {"positive": load(root/"m4_v2/bins/mapping.json", MAPPING)["1"]}
    review = load(root/"m4_qwen_v1/input/verified.json", REVIEW)
    # verified.json records the initial review. The release replayed all 794
    # projections byte for byte after the final code change (postcheck.json).
    previous = root/"m4_qwen_v1"
    plan = load(previous/"plan.json", DEVELOPMENT)
    proof = load(previous/"input/postcheck.json", POSTCHECK)
    code = "masslinker_latent/llm/evidence_input.py"
    require(plan["inputs"]["reports/phase0_baseline_20261226/m4_qwen_v1/input/postcheck.json"]
            == POSTCHECK and proof["verified"] == REVIEW and proof["rows"] == 794
            and proof["code"] == plan["inputs"][code] and proof["safe"] == review["file"],
            "unverified projection revision")
    pin(ROOT/code, proof["code"])
    pin(previous/"input/postcheck.py", proof["postcheck"])
    pin(previous/"input/safe.jsonl", proof["safe"])
    reviewed = frozenset(review["hashes"])
    require(len(reviewed) == 21, "untrusted review set")
    records, checked = [], 0
    with open_guarded(root, denied, POLICY) as rag:
        blocked = set(rag._policy.pmids)
        require(PMID in blocked and all(x.pmid not in blocked
                for group in rag._buckets.values() for x in group), "exclusion failure")
        for card in cards:
            checked += validate_card(card, catalog, maps, rag)
            require(not any(x["pmid"] in blocked for x in card["literature"]),
                    "blocked paper in sealed card")
            record = select(project(card, rag, reviewed))
            require(PMID not in compact(messages(record)), "blocked paper in prompt")
            records.append(record)
    return records, blocked, dict(reverified_links=checked, selected_links=sum(
        len(r["literature"]) for r in records), forbidden_input=0)


def prompts(records, donors, tokenizer):
    for arm in ARMS:
        for i, donor in enumerate(donors):
            # No clinical or technical key is ever included in the prompt.
            x = present(records[i], records[donor], arm)
            ids = tokenizer.apply_chat_template(messages(x), tokenize=True,
                                                add_generation_prompt=True, enable_thinking=False)
            require(0 < len(ids) <= CAPACITY - LIMIT, "unexpected token count")
            yield i, arm, ids


def device():
    require(bool(re.fullmatch(r"(?:\d+|GPU-[a-fA-F0-9-]+)", os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""))), "explicit single device required")
    import torch
    require(torch.cuda.device_count() == 1 and "6000D" in torch.cuda.get_device_name(0),
            "requires exactly one visible RTX 6000D")
    free, total = torch.cuda.mem_get_info()
    require(free > 26 * 2**30, "insufficient free device memory")
    torch.cuda.set_per_process_memory_fraction(min(46 * 2**30, free - 1500 * 2**20) / total)
    torch.manual_seed(20261227)
    torch.backends.cudnn.benchmark = False


def decoder(location, adapter, manifest):
    import torch
    from transformers import Qwen3ForCausalLM
    from masslinker_latent.llm.greedy import GreedyQwen3
    from masslinker_latent.llm.release_adapter import merge_adapter

    model = Qwen3ForCausalLM.from_pretrained(
        str(location), local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": "cuda:0"}, use_safetensors=True).eval()
    require(len(model.model.layers) == 36 and next(model.parameters()).dtype == torch.bfloat16,
            "unexpected base architecture")
    model = merge_adapter(model, adapter, ADAPTER, base_hash=manifest["base_sha256"],
                          recipe_hash=manifest["recipe_sha256"],
                          protocol_hash=manifest["protocol_sha256"])
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "model not frozen")
    engine = GreedyQwen3(model, BATCH, CAPACITY, prefill=PREFILL)
    engine.capture()
    return engine


def run_batches(directory, plan, items, tokenizer, engine):
    work = directory/"batches"
    work.mkdir(exist_ok=True)
    files, streams = {}, {arm: {} for arm in ARMS}
    for start in range(0, len(items), BATCH):
        part = items[start:start+BATCH]
        spec = hashlib.sha256(compact([plan, part]).encode()).hexdigest()
        path = work/f"{start:06}.json"
        if path.exists():
            payload = json.loads(path.read_bytes())
        else:
            outputs = engine.generate([ids for _, _, ids in part], max_new_tokens=LIMIT)
            rows = []
            for (i, arm, _), (tokens, ended) in zip(part, outputs, strict=True):
                text = tokenizer.decode(tokens, skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
                rows.append([i, arm, text, len(tokens), ended])
            payload = dict(spec=spec, rows=rows, sha256=hashlib.sha256(compact(rows).encode()).hexdigest())
            publish(path, compact(payload))
        rows = payload["rows"]
        require(payload["spec"] == spec and
                hashlib.sha256(compact(rows).encode()).hexdigest() == payload["sha256"],
                "batch receipt mismatch")
        for (i, arm, _), row in zip(part, rows, strict=True):
            require([i, arm] == row[:2] and i not in streams[arm], "batch ordering mismatch")
            streams[arm][i] = tuple(row[2:])
        files[str(path.relative_to(directory))] = digest(path)
        print(f"generated {start + len(part)}/{len(items)}", flush=True)
    return streams, files


def audit(keys, records, donors, streams, blocked):
    """Run the original raw audit + verify_or_reject, preserving all failures."""
    n = len(keys)
    require(n == len(records) and PMID in blocked, "wrong panel or policy")
    summaries, raw, retained, _ = audit_streams(
        records, [0]*n, donors, range(n), streams, blocked)
    decisions = []
    for arm in ARMS:
        extra = summaries[arm]["audit"]
        extra["forbidden_output"] = 0
        for i, key in enumerate(keys):
            text = streams[arm][i][0]
            extra["forbidden_output"] += int(PMID in text or PMID in json.dumps(
                _parse(text), ensure_ascii=False))
            r, v = raw[arm][i], retained[arm][i]
            verified = v is r  # audit_streams retains only unchanged, EOS-complete rows
            decisions.append(dict(key=key, arm=arm, donor=keys[donors[i]],
                                  score=r["score"], call=r["call"], tier=r["tier"],
                                  leaning=r["leaning"], accepted=r["accepted"], verified=verified,
                                  verified_score=v["score"], verified_call=v["call"],
                                  verified_tier=v["tier"], verified_accepted=v["accepted"]))
        require(sum(x["verified"] for x in decisions[-n:]) == extra["retained"],
                "guard accounting mismatch")
    return decisions, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase-a", type=Path, required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    location, adapter, manifest = release(args.root)
    keys, cards = panel(args.phase_a, args.receipt_sha256)
    records, blocked, coverage = evidence(args.root, cards)
    if args.check_only:
        print(compact(dict(cards=len(keys), **coverage)))
        return
    out = args.output
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (out/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (out/"sealed.json").exists(), "already sealed")
        device()
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(location), local_files_only=True)
        donors = permutation([0]*len(keys))
        items = list(prompts(records, donors, tok))
        plan = dict(phase_a=args.receipt_sha256, release=ADAPTER, policy=POLICY,
                    base=manifest["base_sha256"], decode_plan=DECODE, review=REVIEW,
                    mapping=MAPPING, postcheck=POSTCHECK, development=DEVELOPMENT,
                    script=digest(Path(__file__)), seed=76085, arms=ARMS,
                    prompts_sha256=hashlib.sha256(compact(items).encode()).hexdigest())
        files = {"plan.json": publish(out/"plan.json", canonical(plan))}
        engine = decoder(location, adapter, manifest)
        streams, batches = run_batches(out, files["plan.json"], items, tok, engine)
        files.update(batches)
        decisions, summaries = audit(keys, records, donors, streams, blocked)
        files["decisions.jsonl"] = publish(out/"decisions.jsonl", "\n".join(map(canonical, decisions)))
        files["audit.json"] = publish(out/"audit.json", canonical(dict(
            cards=len(keys), arms=summaries, **coverage)))
        for name, expected in files.items():
            pin(out/name, expected)
        receipt = publish(out/"sealed.json", canonical(dict(
            phase_a=args.receipt_sha256, files=files, cards=len(keys), outputs=len(decisions))))
        print(compact(dict(sealed_sha256=receipt, outputs=len(decisions))), flush=True)


if __name__ == "__main__":
    main()
