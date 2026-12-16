"""Exploratory five-fold patient-disjoint adaptation on DeepDRiD."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from dr import data
from dr.models import get_device
from dr.evaluate import load_model
from dr.analyze import balanced, choose_threshold, auroc

def extract(run, frame):
    device = get_device()
    model = load_model(Path('checkpoints') / (run+'.pt'), device)
    features = []
    head = [m for m in model.modules() if isinstance(m, torch.nn.Linear)][-1]
    hook = head.register_forward_pre_hook(lambda _, args: features.append(args[0].detach().cpu()))
    logits = []
    with torch.no_grad():
        for i in range(0,len(frame),32):
            x = data.load_pixels(frame.path.iloc[i:i+32]).to(device).float()/255
            logits.append(model(x)[:,0].cpu())
    hook.remove()
    return torch.cat(features).numpy(), torch.cat(logits).numpy()

def evaluate(frame, features, scores, cutoff, repeats=20):
    y, p = frame.label.to_numpy(), frame.patient.to_numpy()
    patients = np.unique(p)
    rows = []
    for fold,(pool,test) in enumerate(KFold(5,shuffle=True,random_state=14).split(patients)):
        te = np.isin(p,patients[test])
        for rep in range(repeats):
            order = np.random.default_rng([14,fold,rep]).permutation(patients[pool])
            for n in (10,25,50,100,250):
                tr = np.isin(p,order[:n])
                assert not (te & tr).any()
                if np.unique(y[tr]).size < 2:
                    continue
                t = choose_threshold(y[tr],scores[tr])
                clf = make_pipeline(StandardScaler(),LogisticRegression(C=.001,class_weight='balanced',max_iter=2000))
                z = clf.fit(features[tr],y[tr]).decision_function(features[te])
                for method,s,c in [('original',scores[te],cutoff),('threshold',scores[te],t),('linear',z,0)]:
                    right = (s>=c)==y[te]
                    rows.append(dict(fold=fold,repeat=rep,patients=n,method=method,
                                     balanced=balanced(right,y[te]),auc=auroc(y[te],s),
                                     sensitivity=right[y[te]==1].mean(),specificity=right[y[te]==0].mean()))
    return pd.DataFrame(rows)


def reproduce(out):
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    frame=data.load_deepdrid()
    val=pd.read_csv('source.csv').query("split=='val'")
    for run in ['resnet18-standard-seed0','convnext_tiny-standard-seed0']:
        _,v=extract(run,val)
        features,scores=extract(run,frame)
        result=evaluate(frame,features,scores,choose_threshold(val.label,v))
        result.to_csv(out/(run+'.csv'),index=False)
