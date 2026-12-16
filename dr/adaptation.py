import copy, json, time, os
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from dr import data
from dr.evaluate import load_model
from dr.analyze import choose_threshold

nets=['resnet18','convnext_tiny','swin_tiny']
def jobs(stage):
    assert stage in ['core','architectures','sweep']
    for net in (nets[1:] if stage=='architectures' else nets[:1]):
        for seed in range(3):
            for n in ([25,100] if stage=='sweep' else [25,100,10,50,250]):
                for fold in range(5):
                    yield net,seed,n,fold

def run(out,stage,limit=None,device='cuda',smoke=False,export=None):
    out=Path(out)
    if smoke: out=out/'smoke'
    out.mkdir(exist_ok=True,parents=True)
    tasks=list(jobs(stage))
    if export: tasks=[("resnet18",0,100,0)]
    files=[out/('-'.join(map(str,[stage,*job]))+'.json') for job in tasks]
    todo=[(j,f) for j,f in zip(tasks,files) if not f.exists()]
    print(len(todo),'groups remaining of',len(tasks))
    if not todo:return
    src=pd.read_csv('source.csv')
    dst=data.load_deepdrid()
    patients=np.unique(dst.patient)
    assert len(patients)==500 and dst.groupby('patient').size().eq(4).all()
    x=data.load_pixels(dst.path).to(device)
    sx=data.load_pixels(src.path).to(device)
    assert src.split.iloc[:256].eq('train').all()
    y=torch.tensor(dst.label.to_numpy(),dtype=torch.float,device=device)
    sy=torch.tensor(src.label.to_numpy(),dtype=torch.float,device=device)
    val=np.flatnonzero(src.split=='val')
    test=np.flatnonzero(src.split=='test')
    if smoke: test=test[:48];val=val[:48]
    folds=list(KFold(5,shuffle=True,random_state=14).split(patients))
    @torch.no_grad()
    def score(m,pixels):
        return torch.cat([m(b.float()/255)[:,0] for b in pixels.split(32)])
    current=None
    for (net,seed,n,fold),file in todo[:limit]:
        start=time.monotonic()
        pool,held=folds[fold]
        order=np.random.default_rng([14,fold,0]).permutation(patients[pool])
        tr=np.flatnonzero(dst.patient.isin(order[:n]))
        te=np.flatnonzero(dst.patient.isin(patients[held]))
        assert len(tr)==4*n and not np.intersect1d(tr,te).size
        if smoke: te=te[:48]
        if current!=(net,seed):
            teacher=load_model(Path(f'checkpoints/{net}-standard-seed{seed}.pt'),device).requires_grad_(False)
            features=[]
            head=[m for m in teacher.modules() if isinstance(m,torch.nn.Linear)][-1]
            hook=head.register_forward_pre_hook(lambda m,args:features.append(args[0].detach().cpu()))
            raw=score(teacher,x)
            base=score(teacher,sx)
            hook.remove()
            feats=torch.cat(features).numpy()
            cut=choose_threshold(src.label.values[val],base[val].cpu().numpy())
            soft=(base[:256]/2).sigmoid()
            current=(net,seed)
        rows=[]
        def record(method,t,s,threshold):
            recut=choose_threshold(src.label.values[val],s[:len(val)])
            for domain,idx,p,c in [('target',te,t,threshold),('source',test,s[len(val):],threshold),('source_recalibrated',test,s[len(val):],recut)]:
                truth=(dst if domain=='target' else src).label.values[idx]
                assert np.isfinite(p).all()
                rows.append(dict(net=net,seed=seed,patients=n,fold=fold,method=method,domain=domain,
                    balanced=balanced_accuracy_score(truth,p>=c),auc=roc_auc_score(truth,p),cut=float(c),scores=p.tolist()))
        both=np.r_[val,test]
        t=raw[te].cpu().numpy()
        s=base[both].cpu().numpy()
        record('original',t,s,cut)
        record('threshold',t,s,choose_threshold(dst.label.values[tr],raw[tr].cpu().numpy()))
        scale=StandardScaler().fit(feats[tr])
        clf=LogisticRegression(C=.001,class_weight='balanced',max_iter=2000).fit(scale.transform(feats[tr]),dst.label.values[tr])
        def linear(idx):return clf.decision_function(scale.transform(feats[idx]))
        record('linear',linear(te),linear(len(dst)+both),0.)
        configs=[('partial',0,0),('full',0,0),('hard',1,128),('distill',1,128)]
        if stage=='sweep':
            configs=[('weight025',.25,128),('weight4',4,128),('buffer16',1,16),('buffer64',1,64),('buffer256',1,256)]
        for name,w,k in configs:
            if export and name not in ("full","distill"):continue
            torch.manual_seed(14+seed*10+fold)
            model=copy.deepcopy(teacher).requires_grad_(True).eval()
            if name=='partial':model.set_stage('finetune')
            opt=torch.optim.AdamW(model.param_groups(1e-4,1e-5),weight_decay=0)
            for epoch in range(1 if smoke else 5):
                ids=np.random.default_rng([14,fold,epoch]).permutation(tr)
                for i in range(0,len(ids),32):
                    b=ids[i:i+32]
                    loss=F.binary_cross_entropy_with_logits(model(x[b].float()/255)[:,0],y[b])
                    if k:
                        j=torch.randint(k,(32,),device=device)
                        logits=model(sx[j].float()/255)[:,0]
                        loss=loss+w*(F.binary_cross_entropy_with_logits(logits,sy[j]) if name=='hard' else 4*F.binary_cross_entropy_with_logits(logits/2,soft[j]))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    if smoke:break
            record(name,score(model,x[te]).cpu().numpy(),score(model,sx[both]).cpu().numpy(),cut)
            if export:
                Path(export).mkdir(parents=True,exist_ok=True)
                for title,m in [(name,model),("original",teacher)]:
                    torch.save(dict(backbone=net,recipe="standard",state_dict=m.state_dict(),cut=float(cut)),Path(export)/(title+".pt"))
            del opt,model
        tmp=file.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(rows=rows,target_ids=dst.image_id.values[te].tolist(),source_ids=src.image_id.values[test].tolist()),allow_nan=False))
        os.replace(tmp,file)
        print(file.stem,round(time.monotonic()-start,1),'s',flush=True)

def summary(out):
    rows=[]
    for file in Path(out).glob('*.json'):
        for row in json.loads(file.read_text())['rows']:
            row.pop('scores')
            rows.append(row)
    if not rows:return
    df=pd.DataFrame(rows).drop_duplicates(['net','seed','patients','fold','method','domain'])
    df.to_csv(Path(out)/'metrics.csv',index=False)
    return df.groupby(['net','patients','method','domain']).agg(BA=('balanced','mean'),AUROC=('auc','mean'),groups=('fold','size')).round(4).unstack()
