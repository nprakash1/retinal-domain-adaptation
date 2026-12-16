"""Results by retinopathy grade at 100 labeled patients, from saved per-photograph scores.

    python -m dr.severity PATH_TO_RESULTS_ZIP

Writes results/severity.csv. Run python -m dr.external study first. For each grade from 1 to 4 the rate is
the share flagged at the shipped cutoff, and for grade 0 the share passed. AUROC compares a grade with
grade 0 and does not depend on the cutoff.
"""
import json,sys,zipfile
import numpy as np
import pandas as pd
from dr.bootstrap import auc,nets
from dr.external import load

methods=['original','linear','full','distill']

def rates(z,cut,g,w,keep,key):
    hit=z>=cut
    for grade in range(5):
        m=g==grade
        # A resample can miss a rare grade in one fold, so sums are pooled before dividing.
        num,den=w[:,m]@(hit[m] if grade else ~hit[m]),w[:,m].sum(1)
        a=keep.setdefault((*key,grade,'rate'),[0,0]);a[0]=a[0]+num;a[1]=a[1]+den
        if grade:
            m|=g==0
            with np.errstate(invalid='ignore'):keep.setdefault((*key,grade,'auc'),[]).append(auc(z[m],(g[m]>0).astype(int),w[:,m]))

def study(archive,draws=2000):
    target=pd.read_csv('splits/deepdrid.csv').set_index('image_id')
    rng=np.random.default_rng(14)
    weights=[np.vstack([np.ones(100),rng.multinomial(100,np.ones(100)/100,size=draws)]) for _ in range(5)]
    keep={}
    with zipfile.ZipFile(archive) as z:
        for net in nets:
            stage='core' if net=='resnet18' else 'architectures'
            for fold in range(5):
                for seed in range(3):
                    run=json.loads(z.read(f'dr-expanded-v1/{stage}-{net}-{seed}-100-{fold}.json'))
                    t=target.loc[run['target_ids']]
                    w=weights[fold][:,np.unique(t.patient,return_inverse=True)[1]]
                    for r in run['rows']:
                        if r['domain']=='target' and r['method'] in methods:
                            rates(np.array(r['scores']),r['cut'],t.grade.to_numpy(),w,keep,('DeepDRiD',net,r['method']))
    ext=load()
    saved=pd.read_pickle('local/messidor2_scores.pkl')
    assert saved['image_id']==ext.image_id.tolist()
    blocks=ext.block.max()+1
    w=np.vstack([np.ones(blocks),np.random.default_rng(14).multinomial(blocks,np.ones(blocks)/blocks,size=draws)])[:,ext.block]
    for k,z,cut in saved['kept']:
        if k['patients'] in (0,100) and k['method'] in methods:
            rates(z,cut,ext.grade.to_numpy(),w,keep,('Messidor-2',k['net'],k['method']))
    rows=[]
    for (cohort,net,method,grade,metric),v in keep.items():
        v=100*(v[0]/v[1] if metric=='rate' else np.nanmean(v,axis=0))
        count=((target if cohort=='DeepDRiD' else ext).grade==grade).sum()
        rows.append([cohort,net,method,grade,count,metric,v[0],*np.nanquantile(v[1:],[.025,.975])])
    return pd.DataFrame(rows,columns=['cohort','net','method','grade','photos','metric','value','lower','upper'])

if __name__=='__main__':
    d=study(sys.argv[1])
    d.to_csv('results/severity.csv',index=False)
    print(d[d.metric=='rate'].pivot_table(index=['cohort','net','method'],columns='grade',values='value').round(1).to_string())
    print(d[d.metric=='auc'].pivot_table(index=['cohort','net','method'],columns='grade',values='value').round(1).to_string())
