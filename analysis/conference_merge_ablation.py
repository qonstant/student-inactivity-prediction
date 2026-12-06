"""Training-only CatBoost ablation: preserve vs combine two content-type labels."""
from pathlib import Path
import numpy as np,pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss
import sys
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'results'))
from run_feature_pca_experiments import CATEGORICAL_COLUMNS,CATBOOST_PARAMETERS
p=root/'results/train_rhythm_submission.py';source=p.read_text().split('train_mask = features.target.notna()')[0]
matrices={}; feats=None
for mode in ['separate','merged']:
 code=source
 if mode=='merged':
  needle="events = pd.read_parquet(COMPETITION_DIR / 'vle_events.parquet')"
  assert needle in code
  code=code.replace(needle,needle+"\nevents['content_type'] = events['content_type'].replace({'ouelluminate':'oucollaborate'})",1)
 ns={'__file__':str(p)};exec(compile(code,'feature_pipeline','exec'),ns)
 f=ns['features'].reset_index(drop=True);X=ns['extra'].reset_index(drop=True);mask=f.target.notna().to_numpy();X=X.loc[mask].reset_index(drop=True).drop(columns=['presentation']);f=f.loc[mask].reset_index(drop=True)
 X=X.drop(columns=[c for c in X if c in ['due_mean','submitted_mean'] or 'weight' in c]);matrices[mode]=X
 if feats is None:feats=f
 else:assert feats.sample_id.equals(f.sample_id)
y=feats.target.astype(int).to_numpy();groups=feats.student_group.to_numpy();cats=[c for c in CATEGORICAL_COLUMNS if c!='presentation'];rows=[]
for pres in ['2013B','2013J','2014B']:
 valid=np.flatnonzero(feats.presentation.eq(pres));fit=np.flatnonzero(~np.isin(groups,groups[valid]))
 for mode,X in matrices.items():
  m=CatBoostClassifier(iterations=240,random_seed=3612,**dict(CATBOOST_PARAMETERS,thread_count=4));m.fit(X.iloc[fit],y[fit],cat_features=cats);p=m.predict_proba(X.iloc[valid])[:,1]
  print(pres,mode,log_loss(y[valid],p),flush=True)
  rows.extend({'split':pres,'mode':mode,'sample_id':feats.sample_id.iloc[i],'target':y[i],'prediction':z} for i,z in zip(valid,p))
pd.DataFrame(rows).to_csv(root/'results/validation/conference_merge_holdouts.csv',index=False)
