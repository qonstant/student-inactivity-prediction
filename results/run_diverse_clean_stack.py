"""Nested evaluations of HMM state features and module-specific stacking."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

source = Path(__file__).with_name('run_context_stacking.py').read_text()
env = {'__file__': str(Path(__file__).with_name('run_context_stacking.py'))}
exec(compile(source.split('splits = [(f\'fold_')[0], 'context_stack', 'exec'), env)
X, X_test, y, groups = env['X'], env['X_test'], env['y'], env['groups']
features, mask = env['features'], env['mask']
base_predictions = env['base_predictions']
clean_base=True
experiment='clean' if clean_base else 'recent'

VALIDATION_DIR = env['VALIDATION_DIR']
train_ids = features.loc[mask, 'sample_id'].reset_index(drop=True)
test_ids = features.loc[~mask, 'sample_id'].reset_index(drop=True)
all_ids = pd.concat([train_ids, test_ids], ignore_index=True)
events = env['namespace']['events']
events = events[events.sample_id.isin(all_ids) & events.day.between(0,28)]
daily = events.groupby(['sample_id','day']).clicks.sum().unstack(fill_value=0).reindex(index=all_ids,columns=range(29),fill_value=0).fillna(0).to_numpy()
observations = {'binary': (daily>0).astype(int), 'intensity': np.where(daily==0,0,np.where(daily<=5,1,2))}

# Four observed states use total substantive clicks, with navigation defined explicitly.
non_nav=events[~events.content_type.isin(['homepage','subpage'])]
substantive=non_nav.groupby(['sample_id','day']).clicks.sum().unstack(fill_value=0).reindex(index=all_ids,columns=range(29),fill_value=0).fillna(0).to_numpy()
observations['content']=np.where(daily==0,0,np.where(substantive==0,1,np.where(substantive<=5,2,3)))

def fit_hmm(obs, n_symbols):
    initial=np.array([.5,.5]); transition=np.array([[.85,.15],[.15,.85]])
    emission = {2: np.array([[.8,.2],[.2,.8]]), 3: np.array([[.75,.2,.05],[.15,.25,.6]]), 4: np.array([[.65,.22,.1,.03],[.12,.13,.25,.5]])}[n_symbols]
    for _ in range(20):
        n,t=obs.shape
        likelihood=emission[:,obs].transpose(1,2,0)
        alpha=np.empty((n,t,2)); scale=np.empty((n,t))
        alpha[:,0]=initial*likelihood[:,0]; scale[:,0]=alpha[:,0].sum(axis=1); alpha[:,0]/=scale[:,0,None]
        for k in range(1,t):
            alpha[:,k]=(alpha[:,k-1]@transition)*likelihood[:,k]; scale[:,k]=alpha[:,k].sum(axis=1); alpha[:,k]/=scale[:,k,None]
        beta=np.ones((n,t,2))
        for k in range(t-2,-1,-1): beta[:,k]=(beta[:,k+1]*likelihood[:,k+1])@transition.T/scale[:,k+1,None]
        gamma=alpha*beta; gamma/=gamma.sum(axis=2,keepdims=True)
        xi=np.zeros((2,2))
        for k in range(t-1): xi+=np.einsum('ni,ij,nj->ij',alpha[:,k],transition,beta[:,k+1]*likelihood[:,k+1]/scale[:,k+1,None])
        initial=np.maximum(gamma[:,0].mean(axis=0),1e-8); initial/=initial.sum()
        transition=np.maximum(xi,1e-8); transition/=transition.sum(axis=1,keepdims=True)
        emission=np.stack([(gamma*(obs==symbol)[:,:,None]).sum(axis=(0,1)) for symbol in range(n_symbols)],axis=1)+1e-6
        emission/=emission.sum(axis=1,keepdims=True)
    return initial,transition,emission

def state_features(obs,params):
    initial,transition,emission=params
    high=np.argmax(emission@np.arange(emission.shape[1]))
    state=np.tile(initial,(len(obs),1)); posterior=[]
    for k in range(obs.shape[1]):
        if k: state=state@transition
        state*=emission[:,obs[:,k]].T; state/=state.sum(axis=1,keepdims=True)
        posterior.append(state[:,high].copy())
    posterior=np.array(posterior).T
    return np.column_stack([posterior[:,-1],posterior[:,-7:].mean(axis=1),posterior[:,:14].mean(axis=1),posterior[:,-1]-posterior[:,14]])

def design_fit(base,inputs):
    z=logit(np.clip(base,1e-6,1-1e-6))
    context=inputs[['days_since_last_activity','active_days_total','assessment_count']].replace(-999,np.nan)
    context['assessment_count']=context.assessment_count.fillna(0)
    median=context.median().fillna(0);scaler=StandardScaler().fit(context.fillna(median))
    encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(inputs[['module']])
    return z,scaler.transform(context.fillna(median)),encoder.transform(inputs[['module']]),(median,scaler,encoder)

def design_apply(base,inputs,tools):
    median,scaler,encoder=tools
    context=inputs[['days_since_last_activity','active_days_total','assessment_count']].replace(-999,np.nan)
    context['assessment_count']=context.assessment_count.fillna(0)
    return (logit(np.clip(base,1e-6,1-1e-6)),scaler.transform(context.fillna(median)),encoder.transform(inputs[['module']]))

assessments=env['namespace']['assessments']
submitted_ids=set(assessments.loc[assessments.submitted_day.le(28),'sample_id'])
assessment_flag=all_ids.isin(submitted_ids).to_numpy().astype(int)

def transition_features(fit_ids, query_ids):
    obs=observations['intensity']
    counts=np.zeros((2,3,3), dtype=float)
    for group in (0,1):
        seq=obs[fit_ids[assessment_flag[fit_ids]==group]]
        for a in range(3):
            for b in range(3):
                counts[group,a,b]=np.sum((seq[:,:-1]==a)&(seq[:,1:]==b))
    pooled=counts.sum(axis=0)+1
    pooled/=pooled.sum(axis=1,keepdims=True)
    conditional=counts+50*pooled[None,:,:]
    conditional/=conditional.sum(axis=2,keepdims=True)
    seq=obs[query_ids]
    frequencies=np.stack([np.mean((seq[:,:-1]==a)&(seq[:,1:]==b),axis=1) for a in range(3) for b in range(3)],axis=1)
    pooled_surprise=-np.sum(frequencies*np.log(pooled.reshape(1,-1)),axis=1)
    chosen=conditional[assessment_flag[query_ids]].reshape(-1,9)
    conditional_surprise=-np.sum(frequencies*np.log(chosen),axis=1)
    return np.column_stack([assessment_flag[query_ids],pooled_surprise,conditional_surprise])

def content_surprise(fit_ids,query_ids):
    obs=observations['content'];seq=obs[fit_ids];counts=np.ones((4,4))
    for a in range(4):
        for b in range(4):counts[a,b]+=np.sum((seq[:,:-1]==a)&(seq[:,1:]==b))
    probs=counts/counts.sum(axis=1,keepdims=True);seq=obs[query_ids]
    nll=-np.log(probs[seq[:,:-1],seq[:,1:]])
    return np.column_stack([nll.mean(axis=1),nll[:,21:28].mean(axis=1)])

active=daily>0
last=np.where(active.any(axis=1),28-active[:,::-1].argmax(axis=1),-1)
sub_active=substantive>0
last_sub=np.where(sub_active.any(axis=1),28-sub_active[:,::-1].argmax(axis=1),-1)
last_lookup=pd.DataFrame({'sample_id':all_ids,'last':last})
last_events=events.merge(last_lookup,on='sample_id',validate='many_to_one')
last_events=last_events[last_events.day.eq(last_events['last'])]
last_types=last_events.groupby('sample_id').content_type.nunique().reindex(all_ids).fillna(0).to_numpy()
nav_only=(last>=0)&(last_sub<last)
context_features=np.column_stack([28-last_sub,nav_only.astype(int),last_types])

if clean_base:
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.feature_selection import SelectKBest,f_classif
    from sklearn.pipeline import make_pipeline
    from sklearn.neural_network import MLPClassifier
    from catboost import CatBoostClassifier
    dropped=[c for c in X if c in ['due_mean','submitted_mean'] or 'weight' in c]
    X=X.drop(columns=dropped);X_test=X_test.drop(columns=dropped)
    for j,col in enumerate(['days_since_substantive_click','nav_only_last_day','last_day_types']):
        X[col]=context_features[:len(y),j];X_test[col]=context_features[len(y):,j]
    cats=env['CATEGORICAL_COLUMNS'];numeric=[c for c in X if c not in cats]
    def base_predictions(fit,valid_X):
        train_X=X.iloc[fit].copy();valid_clean=valid_X.copy()
        train_X[numeric]=train_X[numeric].replace(-999,np.nan);valid_clean[numeric]=valid_clean[numeric].replace(-999,np.nan)
        linear_prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),cats),('num',make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),SelectKBest(f_classif,k=50)),numeric)])
        linear=make_pipeline(linear_prep,LogisticRegression(C=.25,max_iter=2000));linear.fit(train_X,y[fit])
        mlp_prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats),('num',make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler()),numeric)])
        mlp=make_pipeline(mlp_prep,MLPClassifier(hidden_layer_sizes=(128,32),alpha=5,max_iter=100,learning_rate_init=.0005,random_state=3612));mlp.fit(train_X,y[fit])
        predictions=[]
        for seed,iterations in env['CATBOOST_SEEDS']:
            cb=CatBoostClassifier(iterations=iterations,random_seed=seed,**dict(env['CATBOOST_PARAMETERS'],thread_count=3));cb.fit(X.iloc[fit],y[fit],cat_features=cats);predictions.append(cb.predict_proba(valid_X)[:,1])
        return np.column_stack([np.mean(predictions,axis=0),linear.predict_proba(valid_clean)[:,1],mlp.predict_proba(valid_clean)[:,1]])


from xgboost import XGBClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
original_base_predictions=base_predictions

def base_predictions(fit,valid_X):
    base=original_base_predictions(fit,valid_X)
    train_X=X.iloc[fit].copy();valid_X=valid_X.copy()
    train_X[numeric]=train_X[numeric].replace(-999,np.nan);valid_X[numeric]=valid_X[numeric].replace(-999,np.nan)
    for col in cats:
        levels=sorted(train_X[col].astype(str).unique())
        dtype=pd.CategoricalDtype(levels)
        train_X[col]=train_X[col].astype(str).astype(dtype);valid_X[col]=valid_X[col].astype(str).astype(dtype)
    extra=[]
    for depth in [3,4]:
        model=XGBClassifier(enable_categorical=True,tree_method='hist',max_depth=depth,n_estimators=300,learning_rate=.03,min_child_weight=20,reg_lambda=20,subsample=.85,colsample_bytree=.85,n_jobs=2,random_state=3612,eval_metric='logloss')
        model.fit(train_X,y[fit]);extra.append(model.predict_proba(valid_X)[:,1])
    enc=OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=np.nan,encoded_missing_value=np.nan)
    train_hist=train_X.copy();valid_hist=valid_X.copy()
    train_hist[cats]=enc.fit_transform(train_X[cats]);valid_hist[cats]=enc.transform(valid_X[cats])
    hist=HistGradientBoostingClassifier(max_iter=250,learning_rate=.03,max_depth=3,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=20,categorical_features=[c in cats for c in X],random_state=3612)
    hist.fit(train_hist,y[fit]);extra.append(hist.predict_proba(valid_hist)[:,1])
    return np.column_stack([base,*extra])

def likelihood(obs,params):
    initial,transition,emission=params
    state=np.tile(initial,(len(obs),1));result=np.zeros(len(obs))
    for t in range(obs.shape[1]):
        if t:state=state@transition
        state*=emission[:,obs[:,t]].T;scale=np.maximum(state.sum(axis=1),1e-300);result+=np.log(scale);state/=scale[:,None]
    return result/obs.shape[1]

def bayes_factor(fit,valid):
    obs=observations['content']
    positive=fit_hmm(obs[fit[y[fit]==1]],4);negative=fit_hmm(obs[fit[y[fit]==0]],4)
    return likelihood(obs[valid],positive)-likelihood(obs[valid],negative)

cache_dir=VALIDATION_DIR/'diverse_stack_cache';cache_dir.mkdir(exist_ok=True)
splits=[(f'fold_{i}',a,b) for i,(a,b) in enumerate(GroupKFold(n_splits=3).split(X,y,groups),1)]
for presentation in ['2013B','2013J','2014B']:
    b=np.flatnonzero(env['presentations'].eq(presentation));a=np.flatnonzero(~np.isin(groups,groups[b]));splits.append((presentation,a,b))
splits.append(('test',np.arange(len(y)),None))
records=[]
for split,outer_fit,outer_valid in splits:
    inner_bayes=np.zeros(len(outer_fit)); inner_content_surprise=np.zeros((len(outer_fit),2)); inner_transition=np.zeros((len(outer_fit),3)); inner_base=np.zeros((len(outer_fit),6)); inner_states={k:np.zeros((len(outer_fit),4)) for k in observations}
    for number,(a,b) in enumerate(GroupKFold(n_splits=3).split(X.iloc[outer_fit],y[outer_fit],groups[outer_fit]),1):
        assert not set(groups[outer_fit[a]]) & set(groups[outer_fit[b]])
        inner_bayes[b]=bayes_factor(outer_fit[a],outer_fit[b])
        inner_content_surprise[b]=content_surprise(outer_fit[a],outer_fit[b])
        inner_transition[b]=transition_features(outer_fit[a],outer_fit[b])
        inner_base[b]=base_predictions(outer_fit[a],X.iloc[outer_fit[b]])
        for kind,obs in observations.items(): inner_states[kind][b]=state_features(obs[outer_fit[b]],fit_hmm(obs[outer_fit[a]], {'binary':2,'intensity':3,'content':4}[kind]))
        print(split,'inner',number,flush=True)
    valid_ids=np.arange(len(y),len(all_ids)) if outer_valid is None else outer_valid
    valid_inputs=X_test if outer_valid is None else X.iloc[outer_valid]
    valid_bayes=bayes_factor(outer_fit,valid_ids)
    valid_content_surprise=content_surprise(outer_fit,valid_ids)
    valid_transition=transition_features(outer_fit,valid_ids)
    valid_base=base_predictions(outer_fit,valid_inputs)
    valid_states={kind:state_features(obs[valid_ids],fit_hmm(obs[outer_fit], {'binary':2,'intensity':3,'content':4}[kind])) for kind,obs in observations.items()}
    z,c,m,tools=design_fit(inner_base[:,:3],X.iloc[outer_fit]); vz,vc,vm=design_apply(valid_base[:,:3],valid_inputs,tools)
    designs={
        'context_reference':(np.column_stack([z,c,m]),np.column_stack([vz,vc,vm])),
        'binary_state_stack':(np.column_stack([z,c,m,inner_states['binary']]),np.column_stack([vz,vc,vm,valid_states['binary']])),
        'intensity_state_stack':(np.column_stack([z,c,m,inner_states['intensity']]),np.column_stack([vz,vc,vm,valid_states['intensity']])),
        'module_interaction':(np.column_stack([z,c,m,m*z[:,[0]]]),np.column_stack([vz,vc,vm,vm*vz[:,[0]]])),
        'intensity_module_stack':(np.column_stack([z,c,m,m*z[:,[0]],inner_states['intensity']]),np.column_stack([vz,vc,vm,vm*vz[:,[0]],valid_states['intensity']])),
    }
    base_fit,base_valid=designs['intensity_state_stack']
    for name,cols in [('assessment_flag',[0]),('pooled_transition',[0,1]),('conditioned_transition',[0,1,2])]:
        designs[name]=(np.column_stack([base_fit,inner_transition[:,cols]]),np.column_stack([base_valid,valid_transition[:,cols]]))
    pooled_fit, pooled_valid=designs['pooled_transition']
    designs['content_state']=(np.column_stack([pooled_fit,inner_states['content'],inner_content_surprise[:,0]]),np.column_stack([pooled_valid,valid_states['content'],valid_content_surprise[:,0]]))
    disagreement=z[:,0]-z[:,1]; valid_disagreement=vz[:,0]-vz[:,1]
    extra=np.column_stack([disagreement,np.abs(disagreement),inner_transition[:,0]*z[:,1]])
    valid_extra=np.column_stack([valid_disagreement,np.abs(valid_disagreement),valid_transition[:,0]*vz[:,1]])
    designs['regime_interactions']=(np.column_stack([pooled_fit,extra]),np.column_stack([pooled_valid,valid_extra]))
    content_fit,content_valid=designs['content_state']
    designs['content_and_regime']=(np.column_stack([content_fit,extra]),np.column_stack([content_valid,valid_extra]))
    combo_fit,combo_valid=designs['content_and_regime']
    recent_fit=np.column_stack([combo_fit,inner_content_surprise[:,1],context_features[outer_fit,:2]])
    recent_valid=np.column_stack([combo_valid,valid_content_surprise[:,1],context_features[valid_ids,:2]])
    tree_logits=logit(np.clip(inner_base[:,3:],1e-6,1-1e-6));valid_tree_logits=logit(np.clip(valid_base[:,3:],1e-6,1-1e-6))
    scaler=StandardScaler().fit(inner_bayes[:,None]);bf=scaler.transform(inner_bayes[:,None]);vbf=scaler.transform(valid_bayes[:,None])
    designs={'reference':(combo_fit,combo_valid),'trees':(np.column_stack([combo_fit,tree_logits]),np.column_stack([combo_valid,valid_tree_logits])),'bayes':(np.column_stack([combo_fit,bf]),np.column_stack([combo_valid,vbf])),'trees_bayes':(np.column_stack([combo_fit,tree_logits,bf]),np.column_stack([combo_valid,valid_tree_logits,vbf]))}
    np.savez(cache_dir/f'{split}.npz',outer_fit=outer_fit,valid_ids=valid_ids,train_design=designs['trees_bayes'][0],valid_design=designs['trees_bayes'][1],reference_fit=combo_fit,reference_valid=combo_valid)
    for name,(fit_design,valid_design) in designs.items():
        linear=LogisticRegression(C=.2,max_iter=2000).fit(fit_design,y[outer_fit]);lp=linear.predict_proba(valid_design)[:,1]
        nonlinear=CatBoostClassifier(depth=2,l2_leaf_reg=80,iterations=200,learning_rate=.03,loss_function='Logloss',verbose=False,allow_writing_files=False,thread_count=2,random_seed=3612)
        nonlinear.fit(fit_design,y[outer_fit]);npred=nonlinear.predict_proba(valid_design)[:,1]
        for kind,prob in [('linear',lp),('mixed',.5*lp+.5*npred)]:
            label=f'{name}_{kind}';p=np.clip(prob,1e-6,1-1e-6)
            if outer_valid is None:pd.DataFrame({'sample_id':test_ids,'prediction':p}).to_csv(Path(__file__).parent/'submissions'/f'submission_diverse_stack_{label}.csv',index=False)
            else:
                print(split,label,round(log_loss(y[outer_valid],p),6),flush=True)
                records.extend({'split':split,'model':label,'sample_id':train_ids.iloc[idx],'target':y[idx],'prediction':value} for idx,value in zip(outer_valid,p))
    if records:pd.DataFrame(records).to_csv(VALIDATION_DIR/'diverse_stack_predictions.csv',index=False)
