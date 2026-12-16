import json
from pathlib import Path
import numpy as np
import pandas as pd
from dr.adaptation import jobs
from dr.report import tables,intervals
from dr.analyze import choose_threshold
from verify_report import check
def test_threshold():
    assert choose_threshold([0,1],[1,3])==2
def test_jobs():
    for name,n in [('core',75),('architectures',150),('sweep',30)]:
        assert len(set(jobs(name)))==n
def test_pilot():
    pilot=dict(tables())['Pilot (three folds)']
    assert np.isclose(pilot.loc[(100,'distill'),'source'],.961735)
def test_draws():
    assert len(list(intervals()))==10
def test_notebooks():
    for file in Path('notebooks').glob('*.ipynb'):
        for c in json.loads(file.read_text())['cells']:
            if c['cell_type']=='code':compile(''.join(c['source']),str(file),'exec')
def test_matched_probe():
    # Same 135 groups, three rules and two domains as the calibrated networks.
    probe,cal=[pd.read_csv(f'results/{f}.csv') for f in ['matched_probe','calibration']]
    keys=['net','seed','patients','fold','domain','mode']
    assert len(probe)==810 and set(map(tuple,probe[keys].values))==set(map(tuple,cal[keys].values))
def test_report():
    assert check()>100
def test_messidor():
    # Three original models, then 225 probes and 225 cutoffs per network set, each under two cutoffs.
    d=pd.read_csv('results/messidor2.csv')
    assert len(d)==2*(9+225+225) and not d.duplicated(['net','seed','patients','fold','method','mode']).any()
    assert len(pd.read_csv('splits/messidor2.csv'))==1740
