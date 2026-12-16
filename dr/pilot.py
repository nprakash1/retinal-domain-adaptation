import copy, time, os
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from dr import data
from dr.evaluate import load_model
from dr.analyze import choose_threshold

def pilot(out, device='cuda', limit=30, smoke=False):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    run='resnet18-standard-seed0'
    teacher=load_model(Path('checkpoints')/(run+'.pt'),device).requires_grad_(False)
    val=pd.read_csv(f'results/aptos/{run}.csv').query("split=='val'")
    cut=choose_threshold(val.label,val.clean)
    src=pd.read_csv('source.csv')
    target=data.load_deepdrid()
    replay=data.load_pixels(src.query("split=='train'").path).to(device)
    source=src.query("split=='test'").reset_index(drop=True)
    patients=np.unique(target.patient)
    assert len(patients)==500 and len(replay)==128
    x=data.load_pixels(target.path).to(device)
    y=torch.tensor(target.label.values,dtype=torch.float,device=device)
    sx=data.load_pixels(source.path).to(device)
    @torch.no_grad()
    def predict(model,photos):
        return torch.cat([model(b.float()/255)[:,0] for b in photos.split(32)])
    soft=(predict(teacher,replay)/2).sigmoid()
    methods=['partial','full','l2sp','distill','combined']
    for fold,(pool,test) in enumerate(KFold(5,shuffle=True,random_state=14).split(patients)):
        if fold>=3: break
        order=np.random.default_rng([14,fold,0]).permutation(patients[pool])
        test_ids=np.flatnonzero(target.patient.isin(patients[test]))
        if smoke: test_ids=test_ids[:32]
        for n in [25,100]:
            train=np.flatnonzero(target.patient.isin(order[:n]))
            assert len(train)==4*n and not np.intersect1d(train,test_ids).size
            for method in methods:
                file=out/f'{fold}-{n}-{method}.csv'
                if file.exists(): continue
                start=time.monotonic()
                torch.manual_seed(14+fold)
                model=copy.deepcopy(teacher).requires_grad_(True).eval()
                if method=='partial':
                    for name,p in model.net.named_parameters():
                        p.requires_grad_(name.startswith(('layer4.','fc.')))
                opt=torch.optim.AdamW(model.param_groups(1e-4,1e-5),weight_decay=0)
                for epoch in range(1 if smoke else 5):
                    ids=np.random.default_rng([14,fold,epoch]).permutation(train)
                    for i in range(0,len(ids),32):
                        batch=ids[i:i+32]
                        loss=F.binary_cross_entropy_with_logits(model(x[batch].float()/255)[:,0],y[batch])
                        if method in ['distill','combined']:
                            j=torch.randint(128,(32,),device=device)
                            loss=loss+4*F.binary_cross_entropy_with_logits(model(replay[j].float()/255)[:,0]/2,soft[j])
                        if method in ['l2sp','combined']:
                            loss=loss+0.1*sum((a-b).square().sum() for a,b in zip(model.parameters(),teacher.parameters()))
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                        if smoke: break
                rows=[]
                for domain,photos,labels in [('target',x[test_ids],target.label.values[test_ids]),('source',sx,source.label.values)]:
                    if smoke: photos,labels=photos[:32],labels[:32]
                    for stage,m in [('before',teacher),('after',model)]:
                        scores=predict(m,photos).cpu().numpy()
                        assert np.isfinite(scores).all()
                        rows.append(dict(fold=fold,patients=n,method=method,domain=domain,stage=stage,
                            balanced=balanced_accuracy_score(labels,scores>=cut),auc=roc_auc_score(labels,scores)))
                tmp=file.with_suffix('.tmp')
                pd.DataFrame(rows).to_csv(tmp,index=False)
                os.replace(tmp,file)
                print(file.name,round(time.monotonic()-start,1),'seconds',flush=True)
                limit-=1
                if limit==0: return
