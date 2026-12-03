import argparse, copy, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score


def data(seed):
    x,y=load_breast_cancer(return_X_y=True)
    y=1-y  # malignant is positive
    x,z,y,t=train_test_split(x,y,test_size=.25,stratify=y,random_state=seed)
    s=StandardScaler().fit(x)
    return torch.tensor(s.transform(x),dtype=torch.float32),torch.tensor(y,dtype=torch.float32),torch.tensor(s.transform(z),dtype=torch.float32),t


def partition(y,seed,heterogeneous):
    rng=np.random.default_rng(seed)
    if not heterogeneous: return np.array_split(rng.permutation(len(y)),5)
    groups=[[] for _ in range(5)]
    for label in [0,1]:
        ids=rng.permutation(np.flatnonzero(np.asarray(y)==label))
        proportions=np.array([5,4,3,2,1] if label==0 else [1,2,3,4,5])/15
        for g,idx in zip(groups,np.split(ids,(np.cumsum(proportions)[:-1]*len(ids)).astype(int))): g.extend(idx.tolist())
    return [rng.permutation(g) for g in groups]


def model(): return nn.Sequential(nn.Linear(30,16),nn.ReLU(),nn.Linear(16,1))

def arrays(m): return [p.detach().cpu().numpy().copy() for p in m.parameters()]

def load(m,values):
    with torch.no_grad():
        for p,v in zip(m.parameters(),values): p.copy_(torch.as_tensor(v))

def aggregate(updates,counts):
    if not updates or len(updates)!=len(counts) or any(n<=0 for n in counts): raise ValueError('Invalid clients')
    return [np.average(np.stack(a),axis=0,weights=counts).astype(np.float32) for a in zip(*updates)]

def flower_aggregate(updates,counts):
    from flwr.server.strategy.aggregate import aggregate as agg
    return agg(list(zip(updates,counts)))

def evaluate(m,x,y):
    with torch.no_grad(): p=torch.sigmoid(m(x).flatten()).numpy()
    return dict(auc=float(roc_auc_score(y,p)),f1=float(f1_score(y,p>=.5,zero_division=0)),accuracy=float(accuracy_score(y,p>=.5)))

def train(m,opt,loader,epochs):
    m.train()
    for _ in range(epochs):
        for x,y in loader:
            opt.zero_grad(); loss=nn.functional.binary_cross_entropy_with_logits(m(x).flatten(),y); loss.backward(); opt.step()

def run(mode,seed,rounds,epochs,noise):
    torch.manual_seed(seed); torch.set_num_threads(1)
    x,y,z,t=data(seed); global_model=model(); start=time.perf_counter()
    groups=[np.arange(len(y))] if mode=='central' else partition(y,seed,mode!='iid')
    clients=[]
    for ids in groups:
        m=copy.deepcopy(global_model); opt=torch.optim.SGD(m.parameters(),lr=.08)
        loader=DataLoader(TensorDataset(x[ids],y[ids]),batch_size=16,shuffle=True)
        engine=None
        if mode=='dp':
            from opacus import PrivacyEngine
            engine=PrivacyEngine(accountant='rdp'); m,opt,loader=engine.make_private(module=m,optimizer=opt,data_loader=loader,noise_multiplier=noise,max_grad_norm=1.)
        clients.append((m,opt,loader,engine))
    history=[]; bytes_=0
    for r in range(rounds):
        updates=[]
        for m,opt,loader,engine in clients:
            load(m,arrays(global_model)); train(m,opt,loader,epochs); updates.append(arrays(m))
        counts=[len(g) for g in groups]
        load(global_model,flower_aggregate(updates,counts) if mode=='flower' else aggregate(updates,counts))
        if mode!='central': bytes_+=2*len(groups)*sum(a.nbytes for a in arrays(global_model))
        history.append(dict(round=r+1,**evaluate(global_model,z,t)))
    eps=[float(e.get_epsilon(delta=1e-5)) for _,_,_,e in clients if e is not None]
    return dict(mode=mode,seed=seed,rounds=rounds,local_epochs=epochs,noise=noise if mode=='dp' else None,seconds=time.perf_counter()-start,parameter_bytes=bytes_,epsilon_by_client=eps,delta=1e-5 if eps else None,client_sizes=[len(g) for g in groups],client_prevalence=[float(y[g].mean()) for g in groups],history=history,**history[-1])

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--modes',nargs='+',choices=['central','iid','non-iid','flower','dp'],default=['central','iid','non-iid']); p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]); p.add_argument('--rounds',type=int,default=20); p.add_argument('--epochs',type=int,default=2); p.add_argument('--noise',type=float,default=1.2); p.add_argument('--output',default='results/benchmark.json'); a=p.parse_args()
    results=[run(m,s,a.rounds,a.epochs,a.noise) for m in a.modes for s in a.seeds]; path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(results,indent=2)); print(json.dumps([{k:v for k,v in r.items() if k!='history'} for r in results],indent=2))
