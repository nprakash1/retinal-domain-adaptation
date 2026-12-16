"""Messidor-2 as an external test set. Nothing is trained on it.

    python -m dr.external prepare PATH_TO_MESSIDOR2_FOLDER   # 256 px copies and splits/messidor2.csv
    python -m dr.external study                              # writes results/messidor2*.csv

Needs the training bundle for the DeepDRiD probes. The folder uses the same {train,val,test}/<grade folder>
layout as APTOS. Its own split is ignored.
"""
import sys,warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold,KFold
from dr import data
from dr.analyze import choose_threshold
from dr.bootstrap import auc,ba
from dr.evaluate import load_model
from dr.matched import budgets,features,nets,probe
from dr.models import Detector,get_device

table,photos=Path('splits/messidor2.csv'),Path('data/MESSIDOR2/images256')
# Byte-identical copies of an earlier photograph.
copies=['20051202_55498_0400_PP','20051202_55484_0400_PP','20051202_55562_0400_PP','20051202_55582_0400_PP']

def prepare(root):
    d=data.list_aptos(root)
    photos.mkdir(parents=True,exist_ok=True)
    for r in d.itertuples():Image.fromarray(data.read_photo(r.path)).save(photos/f'{r.image_id}.png')
    d=d[~d.image_id.isin(copies)]
    d[['image_id','grade','label']].to_csv(table,index=False)

def load():
    # Files are sorted. Neighbors may be two eyes of one patient, so ten at a time stay together.
    d=pd.read_csv(table)
    return d.assign(block=np.arange(len(d))//10,path=[str(photos/f'{i}.png') for i in d.image_id])

def recut(z,y,block):
    # Decisions at a cutoff chosen without the photograph's own fifth of the collection.
    order=np.random.default_rng(14).permutation(block.max()+1)[block]
    hit=np.zeros(len(z),bool)
    for fit,held in GroupKFold(5).split(z,y,order):hit[held]=z[held]>=choose_threshold(y[fit],z[fit])
    return hit

@torch.no_grad()
def score(model,pixels,device):
    return np.concatenate([model(b.to(device).float()/255)[:,0].float().cpu().numpy() for b in pixels.split(32)])

def released(x,y,device,root='local/demo'):
    # The one tuned and one distilled checkpoint that were stored (ResNet, seed 0, fold 0, 100 patients).
    rows=[]
    for name in ['original','full','distill']:
        saved=torch.load(Path(root)/f'{name}.pt',map_location='cpu',weights_only=True)
        model=Detector(pretrained=False).eval()
        model.load_state_dict(saved['state_dict'])
        z=score(model.to(device),x,device)
        rows.append(dict(model=name,ba=(np.mean(z[y==1]>=saved['cut'])+np.mean(z[y==0]<saved['cut']))/2,auc=roc_auc_score(y,z)))
    return pd.DataFrame(rows)

def study(out='results',draws=2000):
    warnings.filterwarnings('ignore',category=FutureWarning)
    device=get_device()
    src=pd.read_csv('source.csv').query("split=='val'").reset_index(drop=True)
    dst,ext=data.load_deepdrid(),load()
    y,yt=ext.label.to_numpy(),dst.label.to_numpy()
    xv,xt,xe=[data.load_pixels(d.path) for d in [src,dst,ext]]
    patients=np.unique(dst.patient)
    folds=list(KFold(5,shuffle=True,random_state=14).split(patients))
    blocks=ext.block.max()+1
    w=np.vstack([np.ones(blocks),np.random.default_rng(14).multinomial(blocks,np.ones(blocks)/blocks,size=draws)])[:,ext.block]
    rows,check,kept,boot=[],[],[],{}
    for net in nets:
        for seed in range(3):
            model=load_model(Path(f'checkpoints/{net}-standard-seed{seed}.pt'),device)
            zt,ze=score(model,xt,device),score(model,xe,device)
            cut=choose_threshold(src.label.to_numpy(),score(model,xv,device))
            ft,fe=features(model,xt,device),features(model,xe,device)
            def record(method,n,fold,z,c):
                key=dict(net=net,seed=seed,patients=n,fold=fold,method=method)
                kept.append((key,z.astype(np.float32),float(c)))
                for mode,hit in [('shipped',z>=c),('new cutoff',recut(z,y,ext.block.to_numpy()))]:
                    rows.append(dict(key,mode=mode,ba=(hit[y==1].mean()+1-hit[y==0].mean())/2,auc=roc_auc_score(y,z),
                        sensitivity=hit[y==1].mean(),specificity=1-hit[y==0].mean(),cut=float(c)))
                    if n in (0,100):boot.setdefault((net,method,mode),[]).append(ba(hit,y,w))
                if n in (0,100):boot.setdefault((net,method,'auc'),[]).append(auc(z,y,w))
            record('original',0,-1,ze,cut)
            for n in budgets:
                for fold,(pool,held) in enumerate(folds):
                    ids=np.random.default_rng([14,fold,0]).permutation(patients[pool])[:n]
                    train,te=[np.flatnonzero(dst.patient.isin(p)) for p in (ids,patients[held])]
                    fit=probe(ft[train],yt[train])
                    record('linear',n,fold,fit(fe),0.)
                    record('threshold',n,fold,ze,choose_threshold(yt[train],zt[train]))
                    s=fit(ft[te])
                    check.append(dict(net=net,seed=seed,patients=n,fold=fold,ba=(np.mean(s[yt[te]==1]>=0)+np.mean(s[yt[te]==0]<0))/2,auc=roc_auc_score(yt[te],s)))
            print(net,seed,flush=True)
    out=Path(out)
    pd.DataFrame(rows).to_csv(out/'messidor2.csv',index=False)
    mean={k:100*np.mean(v,axis=0) for k,v in boot.items()}
    gaps=[]
    for net in nets:
        for metric,left,right in [('ba',('original','new cutoff'),('original','shipped')),
                ('ba',('linear','shipped'),('original','shipped')),('ba',('threshold','shipped'),('original','shipped')),
                ('ba',('linear','new cutoff'),('linear','shipped')),('ba',('linear','new cutoff'),('original','new cutoff')),
                ('auc',('linear','auc'),('original','auc'))]:
            d=mean[net,*left]-mean[net,*right]
            gaps.append([net,metric,' '.join(left),' '.join(right),d[0],*np.quantile(d[1:],[.025,.975])])
    pd.DataFrame(gaps,columns=['net','metric','left','right','difference','lower','upper']).to_csv(out/'messidor2_intervals.csv',index=False)
    if Path('local/demo').exists():released(xe,y,device).to_csv(out/'messidor2_released.csv',index=False)
    # Private: per-photograph scores for the severity table.
    Path('local').mkdir(exist_ok=True)
    pd.to_pickle(dict(kept=kept,check=pd.DataFrame(check),image_id=ext.image_id.tolist()),'local/messidor2_scores.pkl')

if __name__=='__main__':
    prepare(sys.argv[2]) if sys.argv[1]=='prepare' else study()
