"""Exploratory training-only associations with clustered logistic standard errors.

Each exposure is fitted separately, controlling for module and presentation.
Chi-square tests are descriptive and do not correct for repeated student groups.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2_contingency, norm

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'26-fall-stat-3612-group-project'
OUT=ROOT/'results'/'validation'
OUT.mkdir(parents=True,exist_ok=True)
train=pd.read_csv(DATA/'train.csv')
events=pd.read_parquet(DATA/'vle_events.parquet')
events=events[events['day'].between(0,28)&events['sample_id'].isin(train['sample_id'])]
assess=pd.read_parquet(DATA/'past_assessments.parquet')
assess=assess[assess['submitted_day'].le(28)&assess['due_day'].le(28)]
df=train[['sample_id','student_group','module','presentation','target']].copy()
assert df.sample_id.is_unique and df.target.isin([0,1]).all()
last=events.loc[events.clicks.gt(0)].groupby('sample_id')['day'].max()
assert df.sample_id.isin(last.index).all()
df['recent_gap_3plus']=df.sample_id.map(last).rsub(28).ge(3).astype(int)
df['no_assessment_record']=~df.sample_id.isin(assess.sample_id)
df['conference_used']=df.sample_id.isin(events.loc[events.content_type.isin(['ouelluminate','oucollaborate'])&events.clicks.gt(0),'sample_id'])
types=(events[events.content_type.isin(['ouelluminate','oucollaborate'])].merge(df[['sample_id','presentation']],on='sample_id',validate='many_to_one').groupby(['presentation','content_type'],as_index=False).agg(event_rows=('sample_id','size'),students=('sample_id','nunique'),clicks=('clicks','sum')))
types.to_csv(OUT/'conference_category_counts_train.csv',index=False)
group_codes,unique_groups=pd.factorize(df.student_group,sort=True)
y=df.target.to_numpy(dtype=float)
controls=pd.get_dummies(df[['module','presentation']].astype(str),drop_first=True,dtype=float).to_numpy()
rows=[]
for name in ['recent_gap_3plus','no_assessment_record','conference_used']:
 x=df[name].astype(int).to_numpy(); table=pd.crosstab(x,y).reindex(index=[0,1],columns=[0,1],fill_value=0);chi,p,_,expected=chi2_contingency(table.to_numpy(),correction=False)
 X=np.column_stack([np.ones(len(df)),x,controls]);ridge=1e-8
 def fun(beta):
  z=X@beta;return np.logaddexp(0,z).sum()-y@z+ridge*(beta[1:]@beta[1:])/2
 def jac(beta):return X.T@(expit(X@beta)-y)+np.r_[0,ridge*beta[1:]]
 fit=minimize(fun,np.zeros(X.shape[1]),jac=jac,method='BFGS',options={'gtol':1e-5,'maxiter':2000})
 beta=fit.x;prob=expit(X@beta);H=X.T@((prob*(1-prob))[:,None]*X)+np.diag(np.r_[0,np.full(X.shape[1]-1,ridge)])
 bread=np.linalg.pinv(H);scores=X*(y-prob)[:,None];cluster=np.zeros((len(unique_groups),X.shape[1]));np.add.at(cluster,group_codes,scores);cov=bread@(cluster.T@cluster)@bread;cov*=len(unique_groups)/(len(unique_groups)-1)*(len(df)-1)/(len(df)-X.shape[1]);se=np.sqrt(max(cov[1,1],0));z=beta[1]/se;adj_p=2*norm.sf(abs(z))
 n0=int((x==0).sum());n1=int((x==1).sum());y0=int(y[x==0].sum());y1=int(y[x==1].sum())
 rows.append(dict(exposure=name,n0=n0,events0=y0,risk0=y0/n0,n1=n1,events1=y1,risk1=y1/n1,risk_difference=y1/n1-y0/n0,chi2=chi,chi2_p=p,minimum_expected=expected.min(),adjusted_odds_ratio=np.exp(beta[1]),or_ci_low=np.exp(beta[1]-1.96*se),or_ci_high=np.exp(beta[1]+1.96*se),cluster_robust_p=adj_p,optimizer_success=fit.success,gradient_max=np.max(np.abs(jac(beta)))))
res=pd.DataFrame(rows);order=np.argsort(res.cluster_robust_p.to_numpy());adjusted=np.empty(len(res)); running=0
for rank,i in enumerate(order):running=max(running,min(1,(len(res)-rank)*res.cluster_robust_p.iloc[i]));adjusted[i]=running
res['holm_adjusted_p']=adjusted
res.to_csv(OUT/'training_activity_statistics.csv',index=False)
print('training_rows',len(df),'unique_student_groups',len(unique_groups),'positive_events',int(y.sum()))
print('\nTraining presentation counts for activity categories\n',types.to_string(index=False))
print('\nAssociations (0/1 denote absence/presence of named exposure)\n',res.to_string(index=False))
