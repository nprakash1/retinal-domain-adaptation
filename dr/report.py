"""Aggregate public tables and private experiment outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from dr.analyze import Run, balanced
from dr.damage import PROBLEMS

def robustness(root):
    labels=pd.read_csv('splits/deepdrid.csv')
    rows=[]
    for f in sorted((Path(root)/'aptos').glob('*.csv')):
        if f.stem.split('-')[1] not in ('standard','damage'):continue
        r=Run(f,'test',labels)
        damaged=np.stack([r.correct(f'{p}{level}') for p in PROBLEMS for level in (1,2)])
        rows.append(dict(net=r.backbone,recipe=r.recipe,seed=r.seed,
            clean=balanced(r.correct('clean'),r.y),damaged=balanced(damaged,r.y).mean(),
            external=balanced(r.real_correct(),r.real.label)))
    return pd.DataFrame(rows)

def quality(root):
    labels=pd.read_csv('splits/deepdrid.csv').set_index('image_id')
    rows=[]
    for file in sorted(Path(root).glob('*.json')):
        d=json.loads(file.read_text())
        sample=labels.loc[d['target_ids']]
        for row in d['rows']:
            if row['domain']!='target':continue
            correct=(np.array(row.pop('scores'))>=row['cut'])==sample.label.values
            for good in [0,1]:
                mask=sample.good_quality.values==good
                if sample.label[mask].nunique()==2:
                    rows.append({**row,'good_quality':good,'balanced':balanced(correct[mask],sample.label.values[mask])})
    return pd.DataFrame(rows).drop(columns=['auc','cut'],errors='ignore').drop_duplicates()

def tables():
    yield 'Robustness',pd.read_csv('results/robustness.csv').groupby(['net','recipe'])[['clean','damaged','external']].mean()
    yield 'Pilot (three folds)',pd.read_csv('results/pilot.csv').pivot(index=['patients','method'],columns='domain',values='balanced')
    for f in sorted(Path('results/adaptation').glob('*.csv')):
        d=pd.read_csv(f)
        yield f.stem,d.groupby(['patients','method']).balanced.mean().unstack()
    path=Path('results/metrics.csv')
    if path.exists():
        yield 'Expanded',pd.read_csv(path).groupby(['net','patients','method','domain']).balanced.agg(['mean','size'])

def intervals():
    # Conditional on these patients, vary the labelled sample order within each fold.
    rng=np.random.default_rng(14)
    for f in sorted(Path('results/adaptation').glob('*.csv')):
        a=pd.read_csv(f).pivot(index=['patients','fold','repeat'],columns='method',values='balanced')
        for n,g in (a.linear-a.original).groupby(level=0):
            x=g.to_numpy().reshape(5,20)
            means=np.take_along_axis(x[None],rng.integers(20,size=(2000,5,20)),axis=2).mean((1,2))
            yield [f.stem,n,g.mean(),*np.quantile(means,[.025,.975])]
