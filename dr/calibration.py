import copy,json,time,os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from scipy.special import expit
from scipy.optimize import minimize
from dr import data
from dr.evaluate import load_model
from dr.analyze import choose_threshold

def affine(z,y):
    # log slope keeps temperature positive. Penalize extreme fits on small samples.
    def loss(par):
        a,b=par
        return np.mean((expit(np.exp(a)*z+b)-y)**2)+1e-4*(a*a+b*b)
    fit=minimize(loss,[0.,0.],method='L-BFGS-B',bounds=[(-6,6),(-20,20)])
    if not fit.success: raise RuntimeError(fit.message)
    return np.exp(fit.x[0]),fit.x[1]

def rank_loss(student,teacher):
    delta=teacher[:,None]-teacher[None,:]
    selected=delta>0
    gap=student[:,None]-student[None,:]
    return (F.relu(1.-gap)*selected).sum()/selected.sum().clamp_min(1)

def measure(z,y,cut):
    prob=expit(z)
    bins=np.minimum((10*prob).astype(int),9)
    ece=sum(abs((prob-y)[bins==i].sum()) for i in range(10))/len(y)
    return dict(ba=balanced_accuracy_score(y,z>=cut),auc=roc_auc_score(y,z),
        brier=np.mean((prob-y)**2),nll=np.mean(np.logaddexp(0,z)-y*z),ece=ece)

def evaluate(zc,yc,zt,yt,source_cut):
    single=len(np.unique(yc))<2
    scale,bias=(1.,0.) if single else affine(zc,yc)
    tuned=source_cut if single else choose_threshold(yc,zc)
    for mode,a,b,c in [('fixed',1.,0.,source_cut),('threshold',1.,0.,tuned),('affine',scale,bias,0.)]:
        yield dict(mode=mode,slope=a,intercept=b,cut=c,fallback=single,**measure(a*zt+b,yt,c))

def train_model(teacher,x,y,train,replay,ref,method,seed,fold,smoke):
    torch.manual_seed(14+seed*10+fold)
    model=copy.deepcopy(teacher).requires_grad_(True).eval()
    opt=torch.optim.AdamW(model.param_groups(1e-4,1e-5),weight_decay=0)
    for epoch in range(1 if smoke else 5):
        ids=np.random.default_rng([14,fold,epoch]).permutation(train)
        for i in range(0,len(ids),32):
            b=ids[i:i+32]
            loss=F.binary_cross_entropy_with_logits(model(x[b].float()/255)[:,0],y[b])
            if method!='full':
                j=torch.randint(128,(32,),device=x.device)
                s=model(replay[j].float()/255)[:,0]
                if method=='rank':loss=loss+rank_loss(s,ref[j])
                else:loss=loss+4*F.binary_cross_entropy_with_logits(s/2,(ref[j]/2).sigmoid())
            opt.zero_grad()
            loss.backward()
            opt.step()
            if smoke:break
    return model

@torch.no_grad()
def score(model,x):
    return torch.cat([model(b.float()/255)[:,0] for b in x.split(32)])

def study(out,nets,budgets,seeds,fold_ids,device='cuda',smoke=False):
    out=Path(out)
    if smoke:out=out/'smoke'
    out.mkdir(parents=True,exist_ok=True)
    src=pd.read_csv('source.csv')
    dst=data.load_deepdrid()
    patients=np.unique(dst.patient)
    assert len(patients)==500 and dst.groupby('patient').size().eq(4).all()
    splits=list(KFold(5,shuffle=True,random_state=14).split(patients))
    replay=data.load_pixels(src.query("split=='train'").path[:128]).to(device)
    source=pd.concat([src[src.split==s].iloc[:48 if smoke else None] for s in ['val','test']])
    nv=(source.split=='val').sum()
    sy=source.label.to_numpy()
    sx=data.load_pixels(source.path).to(device)
    x=data.load_pixels(dst.path).to(device)
    y=torch.tensor(dst.label.to_numpy(),device=device,dtype=torch.float32)
    for net in nets:
      for seed in seeds:
        teacher=None
        for n in budgets:
          for fold in fold_ids:
            f=out/f'{net}-{seed}-{n}-{fold}.json'
            if f.exists():
                assert len(json.loads(f.read_text()))==24
                continue
            start=time.time()
            if teacher is None:
                teacher=load_model(Path(f'checkpoints/{net}-standard-seed{seed}.pt'),device).requires_grad_(False)
                ref=score(teacher,replay)
                baseline=score(teacher,sx).cpu().double().numpy()
                cut=choose_threshold(sy[:nv],baseline[:nv])
            pool,held=splits[fold]
            order=np.random.default_rng([14,fold,0]).permutation(patients[pool])[:n]
            k=n//5
            train,cal,test=[np.flatnonzero(dst.patient.isin(ids)) for ids in (order[:-k],order[-k:],patients[held])]
            assert len(np.unique(np.r_[train,cal,test]))==4*(n+100)
            if smoke:test=test[:48]
            target=np.r_[cal,test]
            rows=[]
            for method in ['original','full','distill','rank']:
                m=teacher if method=='original' else train_model(teacher,x,y,train,replay,ref,method,seed,fold,smoke)
                tz=score(m,x[target]).cpu().double().numpy()
                sz=baseline if m is teacher else score(m,sx).cpu().double().numpy()
                del m
                for domain,z,truth,split in [('source',sz,sy,nv),('target',tz,dst.label.values[target],len(cal))]:
                    for metrics in evaluate(z[:split],truth[:split],z[split:],truth[split:],cut):
                        rows.append(dict(net=net,seed=seed,patients=n,train_patients=n-k,cal_patients=k,fold=fold,
                                         method=method,domain=domain,**metrics))
            tmp=f.with_suffix('.tmp')
            tmp.write_text(json.dumps(rows,allow_nan=False,default=float))
            os.replace(tmp,f)
            print(f.stem,round(time.time()-start,1),'seconds',flush=True)

def summarize(out):
    out=Path(out)
    rows=[r for f in sorted(out.glob('*.json')) for r in json.loads(f.read_text())]
    df=pd.DataFrame(rows)
    assert len(df) and not df.duplicated(['net','seed','patients','fold','domain','method','mode']).any()
    df.to_csv(out/'metrics.csv',index=False)
    means=df.groupby(['net','patients','method','mode','domain'])[['ba','auc','brier','nll','ece']].mean()
    means['groups']=df.groupby(['net','patients','method','mode','domain']).size()
    means.to_csv(out/'summary.csv')
    return means.round(4)
