import argparse
import json
from pathlib import Path

from .schema import build_schema, load_schema, save_json


def main():
    parser = argparse.ArgumentParser(description="MassLinker latent pretraining and linear probing")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("draft-manifest", help="Join the supplied catalogs into a draft requiring label/subject review")
    p.add_argument("--mapping", required=True)
    p.add_argument("--sample-info", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--path-prefix-from")
    p.add_argument("--path-prefix-to")
    p = sub.add_parser("encode", help="Filter MS1/polarity and batch-run supplied C++ encoder")
    p.add_argument("--manifest", required=True)
    p.add_argument("--exe", required=True)
    p.add_argument("--encoder-data", required=True)
    p.add_argument("--schema", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--method", choices=["ridge", "pinv", "nnls"], default="ridge")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--timeout", type=int, default=21600)
    p.add_argument("--intensity-min", type=float, default=1000.0,
                   help="峰强度计入窗口求和的阈值(写入编码溯源, 不同阈值禁止混用缓存)")
    p = sub.add_parser("schema", help="Build ordered feature and signal-alias schema")
    p.add_argument("--pathways", required=True)
    p.add_argument("--compounds", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("split", help="Split independent subjects/studies, not measurement rows")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--by", choices=["subject", "study"], default="subject")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=.15)
    p.add_argument("--test-fraction", type=float, default=.15)
    p = sub.add_parser("prepare", help="Validate encoder XLSX, collapse aliases, cache NPZ")
    p.add_argument("--manifest", required=True)
    p.add_argument("--schema", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--splits", default="train,val,test", help="逗号分隔的必需划分, 纯预训练数据集可用 train,val")
    p = sub.add_parser("train")
    p.add_argument("--data", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--stage", choices=["pretrain", "probe", "supervised"], default="pretrain")
    p.add_argument("--init", help="Initialize encoder/normalizer from our trusted checkpoint")
    p.add_argument("--resume", help="Explicitly resume this run's last.pt (including saved optimizer boundaries)")
    p.add_argument("--init-transfer", help="跨数据集迁移加载: 校验 schema/结构, 沿用预训练归一化器(记录来源); 不适用普通 resume")
    p = sub.add_parser("train-language", help="Joint masked metadata + signal reconstruction (optional)")
    p.add_argument("--data", required=True)
    p.add_argument("--metadata", required=True, help="CSV keyed by exact prepared sample_id")
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--init", help="Signal-only pretrain checkpoint from the same dataset")
    p.add_argument("--resume", help="This language run's last.pt (epoch boundary)")
    for name in ("evaluate", "export"):
        p = sub.add_parser(name)
        p.add_argument("--data", required=True)
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--split", choices=["train", "val", "test"], default="test")
        p.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.command == "draft-manifest":
        from .encode import draft_manifest
        print(draft_manifest(args.mapping, args.sample_info, args.output, args.path_prefix_from, args.path_prefix_to))
    elif args.command == "encode":
        from .encode import encode_manifest
        print(encode_manifest(args.manifest, args.exe, args.encoder_data, load_schema(args.schema),
                              args.output, args.method, args.workers, args.timeout,
                              getattr(args, "intensity_min", 1000.0)))
    elif args.command == "schema":
        s = build_schema(args.pathways, args.compounds)
        save_json(args.output, s)
        print(json.dumps({"rows":len(s["rows"]), "signals":len(s["groups"]),
                          "pathways":len(s["pathways"]), "schema_id":s["schema_id"]}))
    elif args.command == "split":
        from .data import split_manifest
        print(split_manifest(args.manifest, args.output, args.by, args.seed, args.val_fraction, args.test_fraction))
    elif args.command == "prepare":
        from .data import prepare
        print(prepare(args.manifest, load_schema(args.schema), args.output,
                      tuple(args.splits.split(","))))
    elif args.command == "train":
        from .train import train
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        print(train(args.data, config, args.output, args.stage, args.init, args.resume,
                    getattr(args, "init_transfer", None)))
    elif args.command == "train-language":
        from .language_train import train_language
        config = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
        print(train_language(args.data, args.metadata, config, args.output, args.init, args.resume))
    elif args.command == "evaluate":
        from .train import evaluate
        evaluate(args.data, args.checkpoint, args.output, args.split, args.device)
    else:
        from .train import export_latents
        print(export_latents(args.data, args.checkpoint, args.output, args.split, args.device))


if __name__ == "__main__":
    main()

