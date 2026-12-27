"""Isolated helper processes reproduce MP -> MPE -> frozen three-site gate."""
from common_a import *
lockdown()
import importlib.util
import tempfile


def attribution(box, reader, panel, desc, latent, margin):
    import torch
    # Keep E, novel and member experts fixed in the pathway occlusions.
    assert desc.shape == (4, 256, 9)
    d = torch.from_numpy(desc[[0, 2]]).expand(257, -1, -1, -1).clone()
    d[torch.arange(1, 257), :, torch.arange(256)] = 0
    router = panel.get_router("anchorp").eval()
    codes = router(d.flatten(0, 1)).reshape(257, 2, 32, 8)
    left = .04 * (.5 * (codes[:, 0] + codes[:, 1]))
    np.testing.assert_allclose(left[0].numpy(), latent[:, 232:240], rtol=0, atol=2.e-6)
    right = torch.from_numpy(latent[None, :, 240:248]).expand(257, -1, -1)
    pe = torch.cat([left, right], dim=2) * 25.
    values = np.mean([(reader.pathnet(pe, net).numpy().astype(float)-bias)/scale-cut
                      for net, bias, scale, cut in box.gate["heads"]], axis=0)
    assert abs(values[0] - margin["path"]) < 3.e-5
    delta = (values[0] - values[1:]) / box.params["sd_source_g"]
    empty = desc[0, :, 8] == 0
    assert np.all(np.abs(delta[empty]) <= 3.e-5)
    delta[empty] = 0.
    return delta


def embed(rows, name, tmp):
    import torch
    torch.set_num_threads(1)
    if name == "MP":
        sys.path.insert(0, str(R / "path_geometry_20261226"))
        import single_g as sg
        tempfile.tempdir = os.environ["TMPDIR"] = str(tmp)
        with sg.api.backbone() as backbone:
            for r in rows:
                z, blocks = sg.generate(backbone, "positive", ("anchorp",),
                                        **{k: r[k] for k in sg.FIELDS})
                fit = sg.hist.decode(z, "student")["fit"]
                np.testing.assert_array_equal(fit, r["high"])
                yield {"latent": sg.compose(z, blocks, "anchorp"), "fit": fit}
    elif name == "MPE":
        sys.path.insert(0, str(R / "path_correction_20261226"))
        import export_c as ec
        tempfile.tempdir = os.environ["TMPDIR"] = str(tmp)
        for r in rows:
            z, fit = r["latent"], r["fit"]
            v, _ = ec.sr.quality_views(z, fit, r)
            z[:, 232:240] = .04 * v[0, 0]
            z[:, 240:248] = .04 * v[0, 1]
            yield {"latent": z, "fit": fit}
    else:
        assert name in ("read", "occlude")
        sys.path.insert(0, str(R / "path_ident_20261226"))
        import single_i as si
        import panel_i as panel
        import encode_g
        from masslinker_latent.fm.evaluation.lung_release import load_release
        assert encode_g.version("anchorp") == ("narrow", 30)
        tempfile.tempdir = os.environ["TMPDIR"] = str(tmp)
        box = load_release(LUNG, LUNG_PIN)
        assert box.gate["mask"].sum().item() == 1659 and len(box.gate["heads"]) == 5
        spec = importlib.util.spec_from_file_location("frozen_gate", LUNG / "gate_reader.py")
        reader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reader)
        for r in rows:
            fit = r["fit"]
            w = np.flatnonzero(fit)
            v, loc, ok = si.pathpool.measurements(w, r["x"][w])
            assert ok.all()
            z = reader.prepare((r["latent"], fit, None, w, v, loc), box.gate, panel)
            score = reader.predict(z, box.gate)
            item = {"margin": score["margin"]}
            if name == "occlude":
                desc = panel.summaries(w, v, loc, box.gate["mask"].numpy())
                item.update(desc=desc[0], delta=attribution(box, reader, panel, desc, z, score))
            yield item


def main():
    name, dirname = sys.argv[1:]
    tmp = Path(dirname).resolve(strict=True)
    preflight()
    import torch
    with np.load(tmp / "features.npz", allow_pickle=False) as f:
        arr = {k: f[k] for k in FEATURES if k != "area"}
    if name != "MP":
        with np.load(tmp / ("MP.npz" if name == "MPE" else "MPE.npz"), allow_pickle=False) as f:
            arr.update(latent=f["latent"], fit=f["fit"])
    n = len(arr["x"])
    assert n and all(len(value) == n for value in arr.values())
    with torch.no_grad():
        it = ({k: v[i] for k, v in arr.items()} for i in range(n))
        out = list(embed(it, name, tmp))
    assert len(out) == n
    data = {k: np.stack([r[k] for r in out]) for k in out[0]}
    assert all(np.isfinite(a).all() for a in data.values())
    with (tmp / (name + ".npz")).open("xb") as stream:
        np.savez(stream, **data)


if __name__ == "__main__":
    main()
