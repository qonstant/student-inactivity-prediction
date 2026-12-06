"""Next-click discrete hazard fitted on fully observed earlier origins."""
from pathlib import Path
import numpy as np,pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
root=Path(__file__).resolve().parents[1];folder=root/'26-fall-stat-3612-group-project';tr=pd.read_csv(folder/'train.csv');te=pd.read_csv(folder/'test.csv');f=pd.concat([tr,te],ignore_index=True);events=pd.read_parquet(folder/'vle_events.parquet');events=events[events.day.between(0,28)];daily=events.groupby(['sample_id','day']).clicks.sum().unstack(fill_value=0).reindex(index=f.sample_id,columns=range(29),fill_value=0).fillna(0).to_numpy();n=len(tr);groups=tr.student_group.to_numpy();y=tr.target.to_numpy();rows=[]
for i,click in enumerate(daily):
 for t in [8,10,12,14,28]:
  if i>=n and t<28:continue
  if t<28 and not np.any(click[t-6:t+1]):continue
  past=click[:t+1];last=np.flatnonzero(past);rec=t-last[-1] if len(last) else t+1
  obs=14 if t==28 else (next((k for k in range(1,15) if click[t+k]>0),14))
  for k in range(1,obs+1):
   row={'student_index':i,'origin':t,'day_ahead':k,'module':str(f.module.iloc[i]),'previous_attempts':f.previous_attempts.iloc[i],'studied_credits':f.studied_credits.iloc[i],'recency':rec,'total_log':np.log1p(past.sum()),'active_total':int((past>0).sum()),'event':int(t<28 and click[t+k]>0)}
   for w in [3,7,14]:row[f'clicks_{w}']=np.log1p(past[-w:].sum());row[f'active_{w}']=int((past[-w:]>0).sum())
   rows.append(row)
d=pd.DataFrame(rows);cols=[c for c in d if c not in ['student_index','event']];splits=[(f'fold_{i}',a,b) for i,(a,b) in enumerate(GroupKFold(3).split(tr,y,groups),1)]
for name in ['2013B','2013J','2014B']:
 valid=np.flatnonzero(tr.presentation.eq(name));fit=np.flatnonzero(~np.isin(groups,groups[valid]));splits.append((name,fit,valid))
splits.append(('test',np.arange(n),np.arange(n,len(f))));records=[]
for split,fit,valid in splits:
 a=d[(d.student_index.isin(fit))&(d.origin<28)];b=d[(d.student_index.isin(valid))&(d.origin==28)];model=CatBoostClassifier(iterations=400,depth=5,learning_rate=.03,l2_leaf_reg=20,loss_function='Logloss',verbose=False,allow_writing_files=False,thread_count=4,random_seed=3612);model.fit(a[cols],a.event,cat_features=['module']);b=b.copy();b['survive']=1-model.predict_proba(b[cols])[:,1];p=b.groupby('student_index',sort=False).survive.prod().reindex(valid).clip(1e-6,1-1e-6).to_numpy()
 if split=='test':pd.DataFrame({'sample_id':f.sample_id.iloc[valid].to_numpy(),'prediction':p}).to_csv(root/'results/submissions/submission_discrete_hazard.csv',index=False)
 else:
  print(split,log_loss(y[valid],p),flush=True);records.extend({'split':split,'model':'discrete_hazard','sample_id':tr.sample_id.iloc[i],'target':int(y[i]),'prediction':float(q)} for i,q in zip(valid,p));pd.DataFrame(records).to_csv(root/'results/validation/discrete_hazard_predictions.csv',index=False)
