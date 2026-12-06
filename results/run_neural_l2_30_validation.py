"""Compare CatBoost meta L2 values in the fixed neural ensemble on grouped folds."""
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss

root=Path(__file__).resolve().parents[1]
v=root/'results'/'validation'
train=pd.read_csv(root/'26-fall-stat-3612-group-project'/'train.csv')
y=train.target.to_numpy()
saved_path=v/'neural_128_predictions.csv'
if not saved_path.exists():
    saved_path=v/'neural_architecture_sweep_predictions.csv'
saved=pd.read_csv(saved_path)
saved=saved[saved.architecture.astype(str).eq('128') & saved.weight.eq(20)].set_index('sample_id')
assert saved.index.is_unique
rows=[]
for split in ['fold_1','fold_2','fold_3']:
    d=np.load(v/'diverse_stack_cache'/f'{split}.npz')
    fit=d['outer_fit']; valid=d['valid_ids']
    a=np.column_stack([d['reference_fit'],d['train_design'][:,-1]])
    b=np.column_stack([d['reference_valid'],d['valid_design'][:,-1]])
    p={}
    for l2 in (30,80):
        tree=CatBoostClassifier(depth=2,l2_leaf_reg=l2,iterations=200,learning_rate=.03,
            loss_function='Logloss',verbose=False,allow_writing_files=False,
            thread_count=3,random_seed=2026)
        tree.fit(a,y[fit]);p[l2]=tree.predict_proba(b)[:,1]
    base=saved.reindex(train.sample_id.iloc[valid])
    assert base.prediction.notna().all() and (base.target.to_numpy()==y[valid]).all()
    # Only half of the original stack is CatBoost. That stack has 80% neural blend
    # weight and the full combined stack has 87.5% final weight.
    adjusted=base.prediction.to_numpy()+.875*.8*.5*(p[30]-p[80])
    assert np.isfinite(adjusted).all() and ((adjusted>0)&(adjusted<1)).all()
    rows.extend({'sample_id':train.sample_id.iloc[i],'fold':split,'target':int(y[i]),
        'l2_80_prediction':float(a80),'l2_30_prediction':float(a30)}
        for i,a80,a30 in zip(valid,base.prediction,adjusted))
df=pd.DataFrame(rows)
assert df.sample_id.is_unique and len(df)==len(train)
summary=[]
for name,g in list(df.groupby('fold'))+[('overall',df)]:
    summary.append({'split':name,'n':len(g),'l2_30_log_loss':log_loss(g.target,g.l2_30_prediction),
                    'l2_80_log_loss':log_loss(g.target,g.l2_80_prediction)})
result=pd.DataFrame(summary)
result.to_csv(v/'neural_l2_30_validation_summary.csv',index=False)
print(result.to_string(index=False))
