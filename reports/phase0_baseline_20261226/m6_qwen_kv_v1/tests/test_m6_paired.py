import numpy as np
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.paired import (
    changes, auc_draws, common_three)


def test_no_frequency_from_held():
    x = np.array([['a','b','c'],['d','e','f'],['a','b','d']])
    assert common_three(x,[0,2])==['a','b','c']
    x[1] = ['d','d','d']
    assert common_three(x,[0,2])==['a','b','c']


def test_guards_and_ties():
    u = np.array([True,False,True,False])
    assert changes(u,u)['p']==1.
    assert changes(u,~u)['win']==2
    w = np.array([[.5,.5],[1.,0.]])
    np.testing.assert_allclose(auc_draws(u,[1,1,1,1],w,w),[.5,.5])
    np.testing.assert_allclose(auc_draws(u,[1,0,1,0],w,w),[1.,1.])
