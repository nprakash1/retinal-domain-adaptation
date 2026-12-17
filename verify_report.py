"""Recompute every result quoted in the report's text from results/ and compare.

    python verify_report.py

Needs only the public tables. Tables and figures come from report/build.py.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd

rn,cn,sw=nets=['resnet18','convnext_tiny','swin_tiny']
budgets=[10,25,50,100,250]
small=[50,100,250]

def check(tex='report/source/main.tex'):
    text=re.sub(r'\s+',' ',Path(tex).read_text())
    count=0
    def quoted(phrase,values,digits=1):
        # The phrase must appear in the report and its decimals must match the recomputed values.
        nonlocal count
        assert phrase in text,phrase
        found=[float(x) for x in re.findall(r'-?\d+\.\d+',phrase.replace('--',' '))]
        assert len(found)==len(values),phrase
        for said,value in zip(found,values):
            assert abs(said-value)<=.5*10**-digits+1e-6,(phrase,said,value)
            count+=1
    def below(phrase,value):
        # Same for a quoted limit, which the recomputed value must stay under.
        nonlocal count
        assert phrase in text,phrase
        limit,=re.findall(r'\d+\.\d+',phrase)
        assert abs(value)<float(limit),(phrase,value)
        count+=1

    m=pd.read_csv('results/metrics.csv').drop_duplicates(['net','seed','patients','fold','method','domain'])
    m=m.groupby(['domain','net','patients','method'])[['balanced','auc']].mean()*100
    b,a=[m.loc['target'][v].unstack('method') for v in ['balanced','auc']]
    s,re_cut=[m.loc[d].balanced.unstack('method') for d in ['source','source_recalibrated']]
    c=pd.concat([pd.read_csv(f'results/{f}.csv') for f in ['calibration','matched_probe']])
    c=c.groupby(['domain','net','patients','method','mode'])[['ba','auc','brier','ece']].mean()
    def cal(net,n,method,mode,v='ba',domain='target'):return c.loc[(domain,net,n,method,mode),v]
    ci=pd.read_csv('results/intervals_report.csv').set_index(['domain','metric','left','right','net']).sort_index()
    settings=[(net,n) for net in nets for n in small]

    # Abstract and introduction
    quoted(r'lowers its source balanced accuracy from 97.0\% to 81.4\%, but recalibration restores it to 96.0\%',[s.original[rn,100],s.full[rn,100],re_cut.full[rn,100]])
    quoted(r'achieves 97.0\% balanced accuracy on its original test set but only 70.7\%',[s.original[rn,100],b.original[rn,100]])
    lead={mode:np.array([100*(cal(*k,'linear',mode)-cal(*k,'full',mode)) for k in settings]) for mode in ['fixed','affine']}
    quoted('outperforms fine-tuning by an average of 3.2 percentage points',[lead['fixed'].mean()])
    quoted('by up to 8.3 percentage points at default thresholds, but by at most 0.7 points',[lead['fixed'].max(),abs(lead['affine']).max()])
    below('average lead drops below 0.1 percentage points',lead['affine'].mean())

    # Two metrics
    assert (a.full>a.original).all() and (b.full<b.original).sum()==10 and (b.full<b.original)[[cn,sw]].all()
    assert (np.diff(a.full.unstack('patients')[budgets])>0).all() and b.full[cn,250]<b.full[cn,10]
    others=['original','threshold','partial','full','hard','distill']
    assert (b.linear>b[others].max(axis=1)).sum()==(a.linear>a[others].max(axis=1)).sum()==13
    quoted('Balanced accuracy decreases by 3.6 points while AUROC increases by 2.8 points',[b.original[cn,100]-b.full[cn,100],a.full[cn,100]-a.original[cn,100]])
    quoted('leads by 6.7 points of BA on ConvNeXt but only 1.1 points of AUROC',[b.linear[cn,100]-b.full[cn,100],a.linear[cn,100]-a.full[cn,100]])
    sweep=pd.read_csv('results/probe_strength.csv').groupby(['net','C']).ba.mean()*100
    quoted(r'BA ranging from 78.3\% to 82.3\% compared with 80.1\%',[min(sweep[rn]),max(sweep[rn]),b.full[rn,100]])
    assert all(sweep[n].min()>b.full[n,100] for n in [cn,sw])

    # Matched calibration
    methods=['linear','full','distill','rank']
    spread=[np.ptp([100*cal(cn,100,k,mode) for k in methods]) for mode in ['fixed','affine']]
    quoted('differ by up to 6.1 percentage points on ConvNeXt at their default thresholds. After affine calibration, this gap narrows to 0.7',spread)
    quoted('initially outperforms full tuning by an average of 3.2 percentage points',[lead['fixed'].mean()])
    quoted('this advantage falls to just 0.05 points',[lead['affine'].mean()],2)
    assert all(cal(*k,'linear','fixed','auc')>cal(*k,'full','fixed','auc') for k in settings)
    def gain(net,mode):return 100*(cal(net,100,'full','affine')-cal(net,100,'original',mode))
    quoted('by 3.7 points for ResNet, 1.9 for ConvNeXt and 2.6 for Swin',[gain(n,'affine') for n in nets])
    quoted('by 9.6 points for ResNet, 2.0 for ConvNeXt and 2.1 for Swin',[gain(n,'fixed') for n in nets])
    better=pd.DataFrame({n:[100*(cal(net,n,k,'affine')-cal(net,n,k,'threshold')) for net in nets for k in methods] for n in small})
    assert (better[50]>0).all()
    below('the average difference falls below 0.1 points',better[250].mean())
    quoted('averaging a 2.3-point improvement',[better[50].mean()])
    probes=pd.read_csv('results/probe_features.csv')
    colab=pd.read_csv('results/metrics.csv').query("method=='linear' and domain=='target'").drop_duplicates(['net','seed','patients','fold'])
    both=probes[probes.seed!='imagenet'].astype({'seed':int}).merge(colab,on=['net','seed','patients','fold'])
    assert len(both)==225
    below('no BA by more than 0.3 percentage points',100*abs(both.ba-both.balanced).max())

    # Source retention
    quoted('At 250 patients, ResNet loses 19.4 points, yet recalibration restores its accuracy to 95.8',[s.original[rn,250]-s.full[rn,250],re_cut.full[rn,250]])
    quoted(r'ConvNeXt similarly recovers from 94.7\% to 98.7',[s.full[cn,100],re_cut.full[cn,100]])
    quoted("ResNet's source AUROC decreases by 0.41 points",[-ci.loc[('source','auc','full','original',rn),'difference']],2)
    quoted('15.6-point accuracy loss',[s.original[rn,100]-s.full[rn,100]])
    quoted(r'on APTOS falls from 97.0\% to 81.4\%',[s.original[rn,100],s.full[rn,100]])
    quoted('validation images restores its accuracy to 96.0',[re_cut.full[rn,100]])
    quoted('$(96.03-81.39)/',[re_cut.full[rn,100],-s.full[rn,100]],2)
    quoted('/(97.01-81.39)=',[s.original[rn,100],-s.full[rn,100]],2)
    quoted('=0.937$',[(re_cut.full[rn,100]-s.full[rn,100])/(s.original[rn,100]-s.full[rn,100])],3)
    assert max(abs(t.full[sw,n]-s.original[sw,n]) for t in [s,re_cut] for n in budgets)<1.05

    # Feature source
    probes['trained']=probes.seed!='imagenet'
    f=probes.groupby(['trained','net','patients']).ba.mean()*100
    worth=(f[True]-f[False]).unstack('patients')
    assert (worth>0).all().all() and f[False][cn,250]<f[True][cn,25]
    quoted('5.1 to 7.8 points with 10 patients and 0.8 to 2.5 points with 250',[worth[10].min(),worth[10].max(),worth[250].min(),worth[250].max()])

    # Replay, ranking and probabilities
    quoted(r'ResNet retains 95.9\% source BA with hard replay and 96.2\% with distillation, compared with 81.4',[s[k][rn,100] for k in ['hard','distill','full']])
    d=ci.loc[('target','ba','distill','hard')]
    quoted('improves over hard replay by 0.2 points',[d.difference[rn]])
    quoted('The improvements are 0.9 points for ConvNeXt and 1.0 for Swin',[d.difference[cn],d.difference[sw]])
    assert d.lower[rn]<0<min(d.lower[cn],d.lower[sw])
    quoted('Even a buffer of 16 images preserves 95.8',[s.buffer16[rn,100]])
    quoted(r'achieves source BA of 96.1\%, 99.1\% and 98.9',[100*cal(n,100,'full','affine',domain='source') for n in nets])
    rank={dom:np.array([100*(cal(*k,'rank','affine',domain=dom)-cal(*k,'distill','affine',domain=dom)) for k in settings]) for dom in ['source','target']}
    assert (rank['source']>0).sum()==8
    below('its target BA remains within 0.8 points of distillation',abs(rank['target']).max())
    quoted('Brier score decreases from 0.121 to 0.113 and ECE from 0.094 to 0.067',[cal(cn,250,'full',mode,v) for v in ['brier','ece'] for mode in ['fixed','affine']],3)
    quoted('a slight increase in Brier score from 0.104 to 0.106',[cal(cn,250,'linear',mode,'brier') for mode in ['fixed','affine']],3)
    r=pd.read_csv('results/robustness.csv').groupby(['net','recipe'])[['damaged','external']].mean()*100
    quoted('ResNet gains 5.9 percentage points on artificially degraded images but only 0.8 points',list(r.loc[(rn,'damage')]-r.loc[(rn,'standard')]))

    # Messidor-2
    x=pd.read_csv('results/messidor2.csv').query('patients in [0,100]').groupby(['method','mode','net'])[['ba','auc']].mean()*100
    gaps=pd.read_csv('results/messidor2_intervals.csv').set_index(['metric','left','right','net']).sort_index()
    def gap(v,left,right):return gaps.loc[(v,left,right)].loc[nets]
    recut=gap('ba','original new cutoff','original shipped')
    quoted('improves BA by 5.4 points for ResNet, 2.8 for ConvNeXt and 1.1 for Swin, whose confidence interval of $-0.3$ to 2.6 includes zero',[*recut.difference,recut.lower[sw],recut.upper[sw]])
    assert (recut.lower[[rn,cn]]>0).all()
    quoted('recalibration recovers at most 5.4 percentage points',[recut.difference.max()])
    quoted(r'no model exceeds 71.4\%',[x.ba.max()])
    ours=x.auc['original','shipped']
    quoted(r'AUROC ranging from 74.3\% to 78.2\%, compared with 85.5\% to 89.4\% on DeepDRiD',[ours.min(),ours.max(),a.original.min(),a.original.max()])
    lift=(a.linear-a.original).xs(100,level='patients')
    quoted('increases DeepDRiD AUROC by 3.8 to 5.2 points',[lift.min(),lift.max()])
    rank3=gap('auc','linear auc','original auc')
    quoted('reduces Messidor-2 AUROC by 1.1 points for ResNet and 2.8 for ConvNeXt',list(-rank3.difference[[rn,cn]]))
    assert (rank3.upper[[rn,cn]]<0).all() and abs(rank3.difference[sw])<.05
    one=pd.read_csv('results/messidor2_released.csv').set_index('model').auc*100
    quoted(r"AUROC values of 69.4\% and 71.2\% fall below their original model's 73.2\%",[one.full,one.distill,one.original])

    # Severity
    v=pd.read_csv('results/severity.csv')
    level=v[v.metric=='auc'].set_index(['cohort','method','net','grade']).value.sort_index()
    rate=v[v.metric=='rate'].set_index(['cohort','net','method','grade']).value.sort_index()
    quoted(r'with an AUROC of at least 96.0\%',[min(level.xs(g,level='grade').min() for g in [3,4])])
    mild=level.xs(1,level='grade')
    spans=[f(mild[d,k]) for d,k in [('DeepDRiD','original'),('Messidor-2','original')] for f in [min,max]]
    quoted(r'AUROC values of 66.1\% to 67.0\% on DeepDRiD and 58.5\% to 59.6\% on Messidor-2',spans)
    quoted(r'between 77.9\% and 81.3\% on DeepDRiD, while performance on Messidor-2 remains between 55.0\% and 59.0\%',[f(mild[d,'linear']) for d in ['DeepDRiD','Messidor-2'] for f in [min,max]])
    share={d:pd.read_csv(f'splits/{f}.csv').query('grade>0').grade.value_counts(normalize=True).sort_index() for d,f in [('DeepDRiD','deepdrid'),('Messidor-2','messidor2')]}
    assert [round(100*share[d][1]) for d in ['Messidor-2','DeepDRiD']]==[37,20]
    weighted={(d,m):(level[d,'original'].unstack()*share[m]).sum(axis=1)[nets] for d,m in [('DeepDRiD','DeepDRiD'),('Messidor-2','Messidor-2'),('Messidor-2','DeepDRiD')]}
    assert abs(weighted['Messidor-2','Messidor-2']-ours[nets]).max()<1e-6
    quoted(r'AUROC to 83.0\%, 86.3\% and 85.3\%',list(weighted['Messidor-2','DeepDRiD']))
    closed=100*(weighted['Messidor-2','DeepDRiD']-ours[nets])/(a.original.xs(100,level='patients')[nets]-ours[nets])
    assert r'closing 69\% to 78\% of the gap' in text and [round(closed.min()),round(closed.max())]==[69,78],closed
    quoted(r'from 34.1\% to 77.5\%, but also increases false alarms from 16.9\% to 38.0\%',[rate['DeepDRiD',cn,k,1] for k in ['original','full']]+[100-rate['DeepDRiD',cn,k,0] for k in ['original','full']])
    found=[[rate['Messidor-2',n,k,1] for n in nets] for k in ['original','linear']]
    quoted(r'detect only 1.7\% to 10.2\% of mild cases on Messidor-2, compared with 12.9\% to 33.8\% for the probes',[f(v) for v in found for f in [min,max]])
    return count

if __name__=='__main__':
    print(check(),'quoted numbers match results/')
