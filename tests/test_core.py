import numpy as np
from experiment import aggregate,partition,data,run

def test_aggregation():
    np.testing.assert_allclose(aggregate([[np.array([.2,.4])],[np.array([.8,1.])]], [1,3])[0],[.65,.85])

def test_partition():
    _,y,_,_=data(42)
    for noniid in [False,True]:
        g=partition(y,42,noniid); np.testing.assert_array_equal(np.sort(np.concatenate(g)),np.arange(len(y)))
        assert all(len(a)>0 for a in g)

def test_smoke():
    r=run('non-iid',42,2,1,1.2); assert 0<=r['auc']<=1 and r['parameter_bytes']>0

def test_flower():
    import pytest
    pytest.importorskip('flwr')
    from experiment import flower_aggregate
    u=[[np.array([1.,2.])],[np.array([3.,4.])]]; np.testing.assert_allclose(flower_aggregate(u,[1,3]),aggregate(u,[1,3]))

def test_dp():
    import pytest
    pytest.importorskip('opacus'); r=run('dp',42,2,1,1.2); assert len(r['epsilon_by_client'])==5 and all(e>0 for e in r['epsilon_by_client'])

def test_encryption():
    import pytest
    pytest.importorskip('tenseal'); from encryption import experiment
    assert experiment()['max_absolute_error']<1e-3
