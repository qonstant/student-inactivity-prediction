"""Compare neural meta-model widths, depths and fixed blend weights."""
from pathlib import Path
import numpy as np, pandas as pd
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root=Path(__file__).resolve().parents[1];r=root/'results';v=r/'validation';sub=r/'submissions'
train=pd.read_csv(root/'26-fall-stat-3612-group-project/train.csv');test=pd.read_csv(root/'26-fall-stat-3612-group-project/test.csv');y=train.target.to_numpy()
hz=pd.read_csv(v/'discrete_hazard_predictions.csv');hz=hz[hz.split.str.startswith('fold_')].set_index('sample_id').prediction
ht=pd.read_csv(sub/'submission_discrete_hazard.csv').set_index('sample_id').prediction
configs={'16':(16,), '32':(32,), '64':(64,), '128':(128,), '64x32':(64,32), '128x64':(128,64), '256x128':(256,128), '128x128x64':(128,128,64), '256x128x64':(256,128,64)}
weights=[5,10,20,35,50];out=sub/'neural_architecture_sweep';out.mkdir(exist_ok=True);rows=[]
for split in ['fold_1','fold_2','fold_3','test']:
 d=np.load(v/'diverse_stack_cache'/f'{split}.npz');fit=d['outer_fit'];valid=d['valid_ids'];a=np.column_stack([d['reference_fit'],d['train_design'][:,-1]]);b=np.column_stack([d['reference_valid'],d['valid_design'][:,-1]])
 lp=LogisticRegression(C=.2,max_iter=2000).fit(a,y[fit]).predict_proba(b)[:,1]
 tp=CatBoostClassifier(depth=2,l2_leaf_reg=80,iterations=200,learning_rate=.03,loss_function='Logloss',verbose=False,allow_writing_files=False,thread_count=3,random_seed=2026).fit(a,y[fit]).predict_proba(b)[:,1];base=.5*(lp+tp)
 hazard=ht.reindex(test.sample_id).to_numpy() if split=='test' else hz.reindex(train.sample_id.iloc[valid]).to_numpy()
 for name,hidden in configs.items():
  m=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),MLPClassifier(hidden_layer_sizes=hidden,activation='relu',alpha=5,learning_rate_init=.0005,max_iter=250,early_stopping=False,random_state=42))
  m.fit(a,y[fit]); pred=m.predict_proba(b)[:,1]; print(split,name,'iterations',m[-1].n_iter_,flush=True)
  for weight in weights:
   p=.875*((1-weight/100)*base+(weight/100)*pred)+.125*hazard;assert np.isfinite(p).all()
   if split=='test':pd.DataFrame({'sample_id':test.sample_id,'prediction':p}).to_csv(out/f'submission_{name}_{weight}.csv',index=False)
   else:rows.extend({'split':split,'architecture':name,'weight':weight,'sample_id':train.sample_id.iloc[i],'target':int(y[i]),'prediction':float(q)} for i,q in zip(valid,p))
 if split!='test':pd.DataFrame(rows).to_csv(v/'neural_architecture_sweep_predictions.csv',index=False)
