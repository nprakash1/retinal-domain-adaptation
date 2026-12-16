"""Linear probes for the report's follow-up comparisons.

    python -m dr.matched

Needs source.csv, checkpoints/ and the photos from the training bundle. Writes to results/:
matched_probe.csv   probes refitted with one fifth of each budget reserved for calibration
probe_features.csv  probes on APTOS-trained and ImageNet-only features
probe_strength.csv  probes at 100 patients for five regularization strengths
"""
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from dr import data
from dr.calibration import evaluate
from dr.evaluate import load_model
from dr.models import Detector,get_device

nets=['resnet18','convnext_tiny','swin_tiny']
budgets=[10,25,50,100,250]

@torch.no_grad()
def features(model,pixels,device):
    kept=[]
    head=[m for m in model.modules() if isinstance(m,torch.nn.Linear)][-1]
    hook=head.register_forward_pre_hook(lambda m,args:kept.append(args[0].float().cpu()))
    for batch in pixels.split(32):
        model(batch.to(device).float()/255)
    hook.remove()
    return torch.cat(kept).numpy()

def probe(x,y,C=.001):
    scale=StandardScaler().fit(x)
    fit=LogisticRegression(C=C,class_weight='balanced',max_iter=5000).fit(scale.transform(x),y)
    return lambda new:fit.decision_function(scale.transform(new))

def study(out='results'):
    warnings.filterwarnings('ignore',category=FutureWarning)
    device=get_device()
    src=pd.read_csv('source.csv').query("split!='train'").reset_index(drop=True)
    dst=data.load_deepdrid()
    y,sy=dst.label.to_numpy(),src.label.to_numpy()
    val,test=[np.flatnonzero(src.split==s) for s in ['val','test']]
    xt,xs=data.load_pixels(dst.path),data.load_pixels(src.path)
    patients=np.unique(dst.patient)
    folds=list(KFold(5,shuffle=True,random_state=14).split(patients))
    compare,matched,strength=[],[],[]
    for net in nets:
        for seed in ['imagenet',0,1,2]:
            if seed=='imagenet':model=Detector(net).to(device).eval()
            else:model=load_model(Path(f'checkpoints/{net}-standard-seed{seed}.pt'),device)
            ft,fs=features(model,xt,device),features(model,xs,device)
            for n in budgets:
                for fold,(pool,held) in enumerate(folds):
                    order=np.random.default_rng([14,fold,0]).permutation(patients[pool])[:n]
                    rows=lambda ids:np.flatnonzero(dst.patient.isin(ids))
                    train,te=rows(order),rows(patients[held])
                    key=dict(net=net,seed=seed,patients=n,fold=fold)
                    def result(z):return dict(ba=balanced_accuracy_score(y[te],z>=0),auc=roc_auc_score(y[te],z))
                    compare.append(dict(key,**result(probe(ft[train],y[train])(ft[te]))))
                    if seed=='imagenet':continue
                    if n==100:
                        for C in [1e-4,1e-3,1e-2,1e-1,1]:
                            strength.append(dict(key,C=C,**result(probe(ft[train],y[train],C)(ft[te]))))
                    if n>=50:
                        k=n//5
                        fit,cal=rows(order[:-k]),rows(order[-k:])
                        assert len(np.unique(np.r_[fit,cal,te]))==4*(n+100)
                        score=probe(ft[fit],y[fit])
                        for domain,args in [('source',(score(fs[val]),sy[val],score(fs[test]),sy[test])),('target',(score(ft[cal]),y[cal],score(ft[te]),y[te]))]:
                            for r in evaluate(*args,0.):
                                matched.append(dict(key,train_patients=n-k,cal_patients=k,method='linear',domain=domain,**r))
            print(net,seed,flush=True)
    for name,table in [('probe_features',compare),('matched_probe',matched),('probe_strength',strength)]:
        pd.DataFrame(table).to_csv(Path(out)/f'{name}.csv',index=False)

if __name__=='__main__':
    study()
