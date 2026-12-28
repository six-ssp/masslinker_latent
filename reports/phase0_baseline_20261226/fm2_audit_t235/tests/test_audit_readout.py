"""Synthetic guards for the post-hoc Ridge protocol."""
import numpy as np
import pytest
from types import SimpleNamespace
import torch

from reports.phase0_baseline_20261226.fm2_audit_t235.src import decision, export, seven


def test_dual_swaps_join_identically():
    n = 8
    t = np.arange(n)
    q = np.arange(n,n+5)
    rng = np.random.default_rng(235)
    x, raw = rng.normal(size=(80,9)), rng.normal(size=(80,4))
    sites = np.repeat([0,1],4)
    labels = dict(enumerate(np.arange(n)%2))
    tag = (0,0,0)
    roster = SimpleNamespace(folds={tag:(t,q,n)},site=sites)
    swaps = {(tag,'train',r):t+16+r*n for r in range(3)}
    result = seven._readout(tag,roster,labels,{},(x,raw),swaps)
    for r in range(3):
        new = swaps[tag,'train',r]
        direct = seven.old.score((seven.gram(x),seven.gram(raw)),new,q,np.arange(n)%2,sites,n)
        np.testing.assert_allclose(result['jtrain'+str(r)][0],direct[0],atol=1.e-10)
        assert not np.allclose(direct[0],result['train'+str(r)][0])


def test_e0_control_follows_raw_block():
    r = {k:dict(auc=[.81,.75,.9],acc=[.60,.55,.65]) for k in decision.ARMS}
    for k in decision.CONTRASTS:
        r[k] = dict(auc=[.18,.02,.23],acc=[.05,.01,.10])
    d = {k:{'10':r} for k in decision.PANELS}
    assert all(decision.check_gate(d,'fm_raw').values())
    r['fm_raw-e0_raw']['auc'][1] = 0
    r['fm_raw-jtrain']['auc'][0] = -.001
    checks = decision.check_gate(d,'fm_raw')
    assert not checks['init_auc'] and not checks['apolar_order'] and not checks['seven_train']
    assert all(decision.check_gate(d,'fm').values())
    with pytest.raises(ValueError):
        decision.check_gate(d,'raw')


def test_export_has_no_target_centering(tmp_path):
    class Dummy(torch.nn.Module):
        def forward(self,x,s):
            return x[:,0,None,None].expand(-1,512,128)

        def project(self,z):
            return z[:,:,:4].flatten(1)

    x = np.ones((3,8192))
    p = [tmp_path/'full.npy',tmp_path/'proj.npy']
    codes = export.encode(Dummy(),x,np.ones(3),p,device='cpu',batch=1)
    assert codes == export.encode(Dummy(),x,np.ones(3),p,device='cpu',batch=3)
    assert np.load(p[0]).shape == (3,65536)
    assert np.load(p[1]).shape == (3,2048)
    np.testing.assert_allclose(np.load(p[1]),np.log(2))
    x[2,0] = -1
    with pytest.raises(ValueError):
        export.encode(Dummy(),x,np.ones(3),p,device='cpu')
