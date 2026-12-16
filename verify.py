import numpy as np,pandas as pd,json,zipfile,sys
from pathlib import Path
from sklearn.model_selection import KFold
from scipy.stats import rankdata
def ba(y,p):
    return ((p[y==1]).mean()+(~p[y==0]).mean())/2
z=zipfile.ZipFile(sys.argv[1])
s=pd.read_csv(sys.argv[2]).query("split=='test'").set_index('image_id')
d=pd.read_csv('splits/deepdrid.csv').set_index('image_id')
patients=np.unique(d.patient)
folds=list(KFold(5,shuffle=True,random_state=14).split(patients))
keys=['net','seed','patients','fold','method','domain']
m=pd.read_csv(z.open('dr-expanded-v1/metrics.csv')).set_index(keys).sort_index()
assert m.index.is_unique and len(m)==5175 and len(z.namelist())==256
seen=set();quality=[];pred={}
for f in z.namelist():
 if not f.endswith('.json'):continue
 a=json.loads(z.read(f)); t=d.loc[a['target_ids']]; src=s.loc[a['source_ids']]
 assert len(src)==364 and src.index.is_unique and len(t)==400 and t.index.is_unique
 group=Path(f).stem
 assert group not in seen
 seen.add(group)
 r0=a['rows'][0]
 arch,seed,n,k=[r0[j] for j in keys[:4]]
 assert set(t.patient)==set(patients[folds[k][1]])
 stage='sweep' if group.startswith('sweep') else ('core' if arch=='resnet18' else 'architectures')
 assert group==f'{stage}-{arch}-{seed}-{n}-{k}'
 methods=['original','linear','threshold']+(['weight025','weight4','buffer16','buffer64','buffer256'] if stage=='sweep' else ['full','partial','hard','distill'])
 assert sorted((r['method'],r['domain']) for r in a['rows'])==sorted((h,b) for h in methods for b in ['target','source','source_recalibrated'])
 for r in a['rows']:
  key=tuple(r[j] for j in keys)
  assert key[:4]==(arch,seed,n,k)
  v=np.array(r['scores']);p=v>=r['cut']; y=(t if key[-1]=='target' else src).label.values
  assert np.isfinite(v).all() and len(v)==len(y)
  b=y.sum();auc=(rankdata(v)[y==1].sum()-b*(b+1)/2)/(b*(len(y)-b))
  assert np.allclose([ba(y,p),auc],m.loc[key,['balanced','auc']].values,atol=1e-8,rtol=0)
  if key[-1]=='target':
   for good in [0,1]:
    mask=t.good_quality.values==good
    quality.append([*key,good,ba(y[mask],p[mask])])
   if n==100 and stage!='sweep':
    pred[arch,seed,k,key[4]]=(t.patient.values,y,p)
print(len(seen),len(m))
m.reset_index().to_csv('results/metrics.csv',index=False)
pd.DataFrame(quality,columns=keys+['good_quality','balanced']).drop_duplicates().to_csv('results/quality.csv',index=False)
print((m.groupby(level=['net','patients','method','domain']).balanced.mean().unstack().xs(100,level='patients')*100).round(2))
# Paired patient bootstrap conditional on the fitted models and fixed folds.
rng=np.random.default_rng(14)
ci=[]
for arch in sorted(m.index.get_level_values(0).unique()):
 for left,right in [('linear','original'),('linear','distill'),('distill','hard')]:
  draws=[]
  for k in range(5):
   ids,y,_=pred[arch,0,k,left]
   _,ix=np.unique(ids,return_inverse=True)
   w=rng.multinomial(100,np.ones(100)/100,size=2000)[:,ix]
   delta=np.mean([pred[arch,j,k,left][2].astype(float)-pred[arch,j,k,right][2] for j in range(3)],axis=0)
   draws.append(sum((w@(delta*(2*c-1)*(y==c)))/(w@(y==c)) for c in [0,1])/2)
  lo,hi=np.quantile(np.mean(draws,axis=0),[.025,.975])
  ci.append([arch,left,right,lo,hi])
pd.DataFrame(ci,columns=['net','left','right','lower','upper']).to_csv('results/intervals100.csv',index=False)
