"""Paired bootstrap intervals for the report at 100 labeled patients.

    python -m dr.bootstrap PATH_TO_RESULTS_ZIP PATH_TO_SOURCE_CSV

Target draws resample patients within folds and keep their four photos together. Source draws
resample test images. Differences average seeds and folds and condition on the fitted models.
"""
import json,sys,zipfile
import numpy as np
import pandas as pd

nets=['resnet18','convnext_tiny','swin_tiny']
comparisons=[
    ('target','ba','full','original'),('target','auc','full','original'),
    ('target','ba','linear','full'),('target','auc','linear','full'),
    ('source','ba','full','original'),('source_recalibrated','ba','full','original'),('source','auc','full','original'),
    ('target','ba','linear','original'),('target','ba','distill','hard')]

def auc(z,y,w):
    # Weighted AUROC for every row of w, counting ties as one half.
    levels,ix=np.unique(z,return_inverse=True)
    pos,neg=np.zeros((2,len(w),len(levels)))
    np.add.at(pos.T,ix[y==1],w.T[y==1])
    np.add.at(neg.T,ix[y==0],w.T[y==0])
    return (pos*(neg.cumsum(1)-neg/2)).sum(1)/(pos.sum(1)*neg.sum(1))

def ba(hit,y,w):
    return sum((w*(y==c))@(hit==c)/(w@(y==c)) for c in [0,1])/2

def intervals(archive,source_csv,draws=2000):
    target=pd.read_csv('splits/deepdrid.csv').set_index('image_id')
    source=pd.read_csv(source_csv).set_index('image_id').label
    rng=np.random.default_rng(14)
    # Row 0 holds the observed sample.
    wt=[np.vstack([np.ones(100),rng.multinomial(100,np.ones(100)/100,size=draws)]) for _ in range(5)]
    ws=np.vstack([np.ones(364),rng.multinomial(364,np.ones(364)/364,size=draws)])
    rows=[]
    with zipfile.ZipFile(archive) as z:
        for net in nets:
            stats={}
            for fold in range(5):
                for seed in range(3):
                    stage='core' if net=='resnet18' else 'architectures'
                    run=json.loads(z.read(f'dr-expanded-v1/{stage}-{net}-{seed}-100-{fold}.json'))
                    t=target.loc[run['target_ids']]
                    ys=source.loc[run['source_ids']].to_numpy()
                    w=wt[fold][:,np.unique(t.patient,return_inverse=True)[1]]
                    for r in run['rows']:
                        s=np.array(r['scores'])
                        y,v=(t.label.to_numpy(),w) if r['domain']=='target' else (ys,ws)
                        stats.setdefault((r['domain'],'ba',r['method']),[]).append(ba(s>=r['cut'],y,v))
                        stats.setdefault((r['domain'],'auc',r['method']),[]).append(auc(s,y,v))
            mean={k:100*np.mean(v,axis=0) for k,v in stats.items()}
            for domain,metric,left,right in comparisons:
                base='source' if domain=='source_recalibrated' else domain  # new cutoff against the untouched model
                d=mean[domain,metric,left]-mean[base,metric,right]
                rows.append([net,domain,metric,left,right,d[0],*np.quantile(d[1:],[.025,.975])])
    return pd.DataFrame(rows,columns=['net','domain','metric','left','right','difference','lower','upper'])

if __name__=='__main__':
    d=intervals(*sys.argv[1:3])
    d.to_csv('results/intervals_report.csv',index=False)
    print(d.round(2).to_string())
