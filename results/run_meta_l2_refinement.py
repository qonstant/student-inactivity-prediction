"""L2 sensitivity for the existing HMM-stack meta model; fit on training only."""
from pathlib import Path
import numpy as np,pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
p=Path(__file__).resolve().parent;train=pd.read_csv(p.parent/'26-fall-stat-3612-group-project/train.csv');test=pd.read_csv(p.parent/'26-fall-stat-3612-group-project/test.csv');h=pd.read_csv(p/'submissions/submission_discrete_hazard.csv');y=train.target.to_numpy();out=p/'submissions/meta_l2_refinement';out.mkdir(exist_ok=True);rows=[]
for split in ['2013B','2013J','2014B','test']:
 d=np.load(p/'validation/diverse_stack_cache'/f'{split}.npz');fit=d['outer_fit'];v=d['valid_ids'];a=np.column_stack([d['reference_fit'],d['train_design'][:,-1]]);b=np.column_stack([d['reference_valid'],d['valid_design'][:,-1]]);lp=LogisticRegression(C=.2,max_iter=2000).fit(a,y[fit]).predict_proba(b)[:,1]
 for l2 in [1,5,10,15,20,30,40,60,80]:
  for seed in [3612,1507,2026]:
   model=CatBoostClassifier(depth=2,l2_leaf_reg=l2,iterations=200,learning_rate=.03,loss_function='Logloss',verbose=False,allow_writing_files=False,thread_count=3,random_seed=seed).fit(a,y[fit]);z=.5*lp+.5*model.predict_proba(b)[:,1]
   if split=='test':
    assert h.sample_id.equals(test.sample_id);z=.875*z+.125*h.prediction.to_numpy();pd.DataFrame({'sample_id':test.sample_id,'prediction':z}).to_csv(out/f'submission_meta_l2_{l2}_seed_{seed}_hazard12_5.csv',index=False)
   else:rows.append({'split':split,'l2':l2,'seed':seed,'log_loss':log_loss(y[v],z)})
 print(split,'complete',flush=True)
pd.DataFrame(rows).to_csv(p/'validation/meta_l2_refinement_holdouts.csv',index=False)
