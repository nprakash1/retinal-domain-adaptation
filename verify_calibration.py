"""Check the private Colab archive and export fold-level calibration metrics."""
import json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

def verify(path):
    keys=['net','patients','method','mode','domain']
    scores=['ba','auc','brier','nll','ece']
    with zipfile.ZipFile(path) as z:
        files=[p for p in z.namelist() if p.endswith('.json')]
        assert len(files)==135
        rows=[]
        for f in files:
            data=json.loads(z.read(f))
            assert len(data)==24
            for r in data:
                assert Path(f).stem=='-'.join(str(r[k]) for k in ['net','seed','patients','fold'])
            rows.extend(data)
        df=pd.DataFrame(rows)
        for name in ['metrics','summary']:
            table=pd.read_csv(z.open(next(p for p in z.namelist() if p.endswith('/'+name+'.csv'))))
            if name=='metrics':
                cols=keys+['seed','fold']
                pd.testing.assert_frame_equal(df.sort_values(cols).reset_index(drop=True),table.sort_values(cols).reset_index(drop=True))
            else:
                means=df.groupby(keys)[scores].mean()
                means['groups']=df.groupby(keys).size()
                pd.testing.assert_frame_equal(means,table.set_index(keys).sort_index())
    expected=pd.MultiIndex.from_product([['resnet18','convnext_tiny','swin_tiny'],[50,100,250],['original','full','distill','rank'],['fixed','threshold','affine'],['source','target'],range(3),range(5)],names=cols)
    assert df.set_index(cols).index.sort_values().equals(expected.sort_values())
    assert (df.cal_patients*5==df.patients).all() and (df.train_patients+df.cal_patients==df.patients).all()
    assert np.isfinite(df[scores]).all().all() and (df.slope>0).all()
    assert df.groupby([k for k in cols if k!='mode']).auc.std().max()<1e-10
    return df

if __name__=='__main__':
    d=verify(sys.argv[1])
    print(len(d),'rows, fallback rows',d.fallback.sum())
    d.to_csv('results/calibration.csv',index=False)
