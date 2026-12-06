"""Build and execute the public example notebooks from the supplied course data."""
from pathlib import Path
import nbformat as nbf
import os
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'notebooks'; OUT.mkdir(exist_ok=True)
meta={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'}}
intro="""# 01 · Training data and activity

Explore the supplied training rows and summarize activity available by day 28. This notebook avoids displaying student identifiers and uses only labeled training rows for the summaries below.
"""
setup="""from pathlib import Path
import pandas as pd
from IPython.display import display

ROOT = Path.cwd()
if not (ROOT / 'train_final_model.py').exists():
    ROOT = ROOT.parent
DATA = ROOT / '26-fall-stat-3612-group-project'
train = pd.read_csv(DATA / 'train.csv')
print(f'Training records: {len(train):,}')
print(f'Distinct student groups: {train.student_group.nunique():,}')
print(f'Inactive outcomes: {int(train.target.sum()):,} ({train.target.mean():.2%})')
"""
cohort="""summary = (train.groupby('presentation', as_index=False)
           .agg(records=('target', 'size'), inactive=('target', 'sum'),
                inactivity_rate=('target', 'mean')))
summary['inactivity_rate'] = summary['inactivity_rate'].map(lambda x: f'{x:.2%}')
display(summary)
"""
activity="""events = pd.read_parquet(DATA / 'vle_events.parquet')
events = events[events.sample_id.isin(train.sample_id) & events.day.between(0, 28)]
per_student = events.groupby('sample_id').agg(
    clicks=('clicks', 'sum'), active_days=('day', 'nunique'),
    last_active_day=('day', 'max'))
per_student = per_student.reindex(train.sample_id).fillna({'clicks': 0, 'active_days': 0, 'last_active_day': -1})
display(per_student[['clicks', 'active_days']].describe().loc[['mean', '50%', '75%', 'max']].round(2))
"""
nb1=nbf.v4.new_notebook(metadata=meta,cells=[nbf.v4.new_markdown_cell(intro),nbf.v4.new_code_cell(setup),nbf.v4.new_markdown_cell('## Historical presentations\n\nEach presentation is a course run. These counts describe the labeled training set.'),nbf.v4.new_code_cell(cohort),nbf.v4.new_markdown_cell('## Learning platform activity\n\nClick and active day summaries are restricted to the observed window.'),nbf.v4.new_code_cell(activity)])

stats=(ROOT/'analysis/activity_statistics.py').read_text()
stats_imports=stats[stats.index('import numpy'):stats.index("ROOT=Path(__file__)")]
stats_inputs=stats[stats.index("train=pd.read_csv"):stats.index('rows=[]')]
stats_fit=stats[stats.index('rows=[]'):stats.index("res.to_csv")]
stats_setup="""from pathlib import Path
from IPython.display import display
ROOT = Path.cwd()
if not (ROOT / 'train_final_model.py').exists():
    ROOT = ROOT.parent
DATA = ROOT / '26-fall-stat-3612-group-project'
OUT = ROOT / 'results' / 'validation'
OUT.mkdir(parents=True, exist_ok=True)
"""+stats_imports
nbstats=nbf.v4.new_notebook(metadata=meta,cells=[
 nbf.v4.new_markdown_cell('# 02 · Activity and statistical analysis\n\nThis notebook constructs the observed activity signals, compares group rates, performs descriptive chi square tests, and fits adjusted logistic models using training labels. Every calculation below can be rerun.'),
 nbf.v4.new_code_cell(stats_setup),
 nbf.v4.new_markdown_cell('## Construct three candidate signals\n\nThe features are a gap of at least three days since the last recorded click, absence of an eligible assessment record, and use of either conferencing category. Assessment records are restricted to submissions and due dates through day 28. This assessment definition is specific to this statistical analysis.'),
 nbf.v4.new_code_cell(stats_inputs),
 nbf.v4.new_markdown_cell('## Estimate associations\n\nEach chi square test is descriptive. Each adjusted logistic model includes module and presentation, uses student group clustered standard errors, and reports Holm adjusted probabilities for the three comparisons. Statistical association does not establish causality or prove a model improvement.'),
 nbf.v4.new_code_cell(stats_fit+"\nprint(f'Training rows: {len(df):,} | Student groups: {len(unique_groups):,}')\nsummary = res[['exposure','n0','events0','risk0','n1','events1','risk1','chi2_p','adjusted_odds_ratio','or_ci_low','or_ci_high','holm_adjusted_p']].copy()\nfor column in ['chi2_p', 'holm_adjusted_p']:\n    summary[column] = summary[column].map(lambda p: f'{p:.3e}')\ndisplay(summary)\nprint('All optimizers reported success:', bool(res.optimizer_success.all()))"),
 nbf.v4.new_markdown_cell('## How these checks informed features\n\nRecency and assessment availability are candidates because they represent interpretable differences in activity. The checks do not determine their model weights. Those weights are learned from training data, and held out comparisons are needed to assess predictive value.')])

ablation=(ROOT/'analysis/conference_merge_ablation.py').read_text()
ablation=ablation.replace("root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'results'))", "root = Path.cwd()\nif not (root / 'train_final_model.py').exists():\n    root = root.parent\nsys.path.insert(0, str(root / 'results'))")
split=ablation.index("for pres in ['2013B'")
prepare=ablation[:split];run_ablation=ablation[split:]
run_ablation=run_ablation.replace("pd.DataFrame(rows).to_csv(root/'results/validation/conference_merge_holdouts.csv',index=False)","results = pd.DataFrame(rows)\nsummary = results.groupby(['split', 'mode']).apply(lambda g: log_loss(g.target, g.prediction), include_groups=False).unstack()\ndisplay(summary.round(6))")
nbablation=nbf.v4.new_notebook(metadata=meta,cells=[
 nbf.v4.new_markdown_cell('# 03 · Content category ablation\n\nThis experiment compares keeping the two conferencing category labels separate with merging them into one. It is a standalone CatBoost comparison, not a complete retraining of the final stack.'),
 nbf.v4.new_markdown_cell('## Build the two feature matrices\n\nBoth versions use the same rows and model settings. The merged version maps the earlier category label to the later one before feature construction.'),
 nbf.v4.new_code_cell('from IPython.display import display\n'+prepare),
 nbf.v4.new_markdown_cell('## Compare historical presentation holdouts\n\nEach model is trained without student groups present in its holdout. Smaller log loss is better. A gain on one presentation alone does not establish consistent improvement.'),
 nbf.v4.new_code_cell(run_ablation),
 nbf.v4.new_markdown_cell('## Decision\n\nUse these holdouts as evidence about the category representation. The submitted stack retains the original separate labels. This standalone comparison does not establish the outcome of changing the complete stack.')])

selection_setup="""from pathlib import Path
import pandas as pd
from sklearn.metrics import log_loss
from IPython.display import display
ROOT = Path.cwd()
if not (ROOT / 'train_final_model.py').exists():
    ROOT = ROOT.parent
VAL = ROOT / 'results' / 'validation'
"""
selection_l2="""path = VAL / 'meta_l2_refinement_holdouts.csv'
if not path.exists():
    raise FileNotFoundError('Build the stack caches and run results/run_meta_l2_refinement.py first.')
l2 = pd.read_csv(path)
l2 = l2[l2.seed.eq(2026)]
scores = l2.pivot(index='l2', columns='split', values='log_loss')
train = pd.read_csv(ROOT / '26-fall-stat-3612-group-project' / 'train.csv')
counts = train.presentation.value_counts().reindex(scores.columns)
assert counts.notna().all() and not scores.isna().any().any()
scores['overall_weighted'] = scores.mul(counts, axis='columns').sum(axis=1) / counts.sum()
scores['presentation_average'] = scores[counts.index].mean(axis=1)
print('Holdout rows:', counts.to_dict())
display(scores.round(6))
"""
selection_nn="""path = VAL / 'neural_architecture_sweep_predictions.csv'
if not path.exists():
    raise FileNotFoundError('Run results/run_neural_architecture_sweep.py after preparing the caches.')
predictions = pd.read_csv(path)
comparison = (predictions.groupby(['architecture','weight'])
              .apply(lambda g: log_loss(g.target, g.prediction), include_groups=False)
              .rename('grouped_log_loss').reset_index())
display(comparison.sort_values('grouped_log_loss').head(10).round(6))
chosen = comparison[comparison.architecture.astype(str).eq('128') & comparison.weight.eq(20)]
print('128 neuron model at 20% neural weight:')
display(chosen.round(6))
"""
nbselection=nbf.v4.new_notebook(metadata=meta,cells=[
 nbf.v4.new_markdown_cell('# 04 · Validation and model settings\n\nThis notebook computes comparisons from saved training validation predictions. The grouped folds are disjoint by student group. The comparisons are descriptive because model configurations were explored using several forms of evaluation feedback.'),
 nbf.v4.new_code_cell(selection_setup),
 nbf.v4.new_markdown_cell('## CatBoost meta model regularization\n\nThe meta model uses shallow trees. L2 controls shrinkage of tree leaf values. This table compares settings with the same random seed across three historical presentation holdouts. The weighted overall score gives each student equal weight. The presentation average gives each holdout equal weight. L2 = 80 was an exploratory strong regularization setting, not the best setting in every holdout.'),
 nbf.v4.new_code_cell(selection_l2),
 nbf.v4.new_markdown_cell('## Neural widths, depths and weights\n\nThe experiment compares ReLU networks on the same cached stack design. Each neural weight is applied to the stack before the fixed hazard blend. Run `results/run_neural_architecture_sweep.py` to generate these predictions. Sorted results show what grouped validation supports, not a claim that the final 20% weight minimized validation loss.'),
 nbf.v4.new_code_cell(selection_nn),
 nbf.v4.new_markdown_cell('## Model design choices\n\nCatBoost, logistic regression, the base MLP and HMM summaries provide different views of the available features. The base MLP uses hidden layers of 128 and 32 units. The logistic meta model uses C = 0.2, while the CatBoost meta model uses depth 2 and L2 = 80. These were experimental settings. The available records do not establish that every setting was optimal on grouped validation.\n\nThe two original meta model probabilities are averaged equally. A 128 neuron neural meta model with ReLU contributes 20% before the 12.5% hazard blend. The stack with hazard received a public score of 0.1686. A later neural variant received 0.1685 and the 128 neuron, 20% neural variant received 0.1684. Architecture and weight both changed between those neural submissions, so the public comparison does not isolate the effect of either change. In a later comparison of the same neural ensemble, CatBoost meta L2 = 30 scored 0.1685 publicly versus 0.1684 for L2 = 80. Public leaderboard feedback informed several model comparisons alongside training validation and other evaluation feedback. The table above shows that grouped validation worsened after adding the neural branch. These results do not prove the weights are optimal.')])

neural_l2_source=(ROOT/'results'/'run_neural_l2_30_validation.py').read_text()
neural_l2_source=neural_l2_source.replace('root=Path(__file__).resolve().parents[1]', 'root=ROOT')
nbselection.cells.append(nbf.v4.new_markdown_cell('## L2 comparison for the neural blend\n\nThe following calculation keeps the neural model and hazard branch fixed. For each grouped fold, it fits CatBoost meta models with L2 30 and 80 using the same training partition. It replaces only the CatBoost contribution and calculates log loss. Run the final training notebook first to generate the neural fold predictions.'))
nbselection.cells.append(nbf.v4.new_code_cell(neural_l2_source))

parameter_notes="""## Parameter choices and limits

Development time was limited, so the settings below are exploratory rather than a fully optimized configuration. Several L2 values, network architectures, weights and seeds were compared, but there was no exhaustive search over every combination.

| Component | Recorded setting | Interpretation |
|---|---|---|
| Base CatBoost | Depth 7, learning rate 0.03, L2 20, random strength 0.7 | Exploratory ensemble. Three seed and iteration pairs produce predictions that are averaged. |
| Base logistic model | C = 0.25 and 50 numeric features | Exploratory regularization and feature selection. |
| Base MLP | 128 and 32 hidden units, L2 penalty 5, learning rate 0.0005, maximum 100 iterations | Exploratory network. Some fits reached the iteration limit. |
| Activity states | Two hidden states and 20 fitting iterations | Fixed feature design for activity sequences. |
| Logistic meta model | C = 0.2 | Exploratory regularization. |
| CatBoost meta model | Depth 2, L2 80, 200 iterations, learning rate 0.03 | Exploratory shallow model. The L2 table shows differing results across holdouts. |
| Original meta blend | Equal logistic and CatBoost weights | Fixed experimental blend. |
| Neural meta model | One hidden layer of 128 neurons, ReLU, L2 penalty 5, learning rate 0.0005, maximum 250 iterations | Several architectures and weights were explored. The 20% version improved the displayed public score but worsened grouped validation. |
| Hazard model | CatBoost depth 5, L2 20, learning rate 0.03, 400 iterations | Exploratory next click branch. |
| Final weights | 80% original stack and 20% neural model, then 87.5% combined stack and 12.5% hazard | Documented submission weights, not proven optimal for new data. |

The CatBoost base seed and iteration pairs are 3612 and 200, 1507 and 220, and 2026 and 240. The neural meta model uses seed 42. The seeds specify random behavior for reproducibility.
"""
nbselection.cells.append(nbf.v4.new_markdown_cell(parameter_notes))
intro2="""# 02 · Neural stack training and evaluation

This notebook trains the 128 neuron neural meta model on the cached training side stack designs and combines its output with the existing stack and hazard branch. Its 20% neural weight is applied before the 12.5% hazard blend.

The full base model and hazard stages are computationally intensive. Run the commands in the preparation cell if their caches are absent. The neural stage runs by default when the required caches are present.
"""
setup2="""from pathlib import Path
import sys, subprocess
import pandas as pd
from sklearn.metrics import log_loss
from IPython.display import display, Image

ROOT = Path.cwd()
if not (ROOT / 'train_final_model.py').exists():
    ROOT = ROOT.parent
print('Working directory:', ROOT.name)
"""
prep="""# Set to True to recompute all base model and hazard caches on CPU.
RUN_PREPARATION = False
if RUN_PREPARATION:
    for script in ['run_diverse_clean_stack.py', 'run_discrete_hazard.py']:
        subprocess.run([sys.executable, str(ROOT / 'results' / script)], cwd=ROOT, check=True)
else:
    print('Base model preparation skipped. Enable RUN_PREPARATION to rebuild caches.')
"""
neural_source = (ROOT / 'results' / 'run_neural_128.py').read_text()
neural_source = neural_source.replace("root=Path(__file__).resolve().parents[1];", "root=ROOT;")
fit="""# The neural fit uses training labels and cached training side predictions.
RUN_NEURAL_TRAINING = True
required = [ROOT / 'results/validation/diverse_stack_cache' / f'{name}.npz'
            for name in ['fold_1', 'fold_2', 'fold_3', 'test']]
required += [ROOT / 'results/validation/discrete_hazard_predictions.csv',
             ROOT / 'results/submissions/submission_discrete_hazard.csv']
if RUN_NEURAL_TRAINING and all(path.exists() for path in required):
""" + '\n'.join('    ' + line for line in neural_source.splitlines()) + """
else:
    print('Neural training skipped. Prepare the base model and hazard caches first.')
"""
score="""path = ROOT / 'results/validation/neural_128_predictions.csv'
if path.exists():
    oof = pd.read_csv(path)
    selected = oof[oof.architecture.astype(str).eq('128') & oof.weight.eq(20)]
    assert selected.sample_id.is_unique
    print(f'Grouped out of fold rows: {len(selected):,}')
    print(f'Grouped out of fold log loss: {log_loss(selected.target, selected.prediction):.6f}')
else:
    print('Run the neural training cell to produce grouped predictions.')
"""
nb2=nbf.v4.new_notebook(metadata=meta,cells=[nbf.v4.new_markdown_cell(intro2),nbf.v4.new_code_cell(setup2),nbf.v4.new_markdown_cell('## Architecture\n\n![Neural stack](../figures/pipeline_neural.png)'),nbf.v4.new_markdown_cell('## Prepare base models and hazard branch'),nbf.v4.new_code_cell(prep),nbf.v4.new_markdown_cell('## Train the neural meta model'),nbf.v4.new_code_cell(fit),nbf.v4.new_markdown_cell('## Grouped validation\n\nOuter folds are disjoint by student group. The model is fitted to cached training side stack predictions.'),nbf.v4.new_code_cell(score),nbf.v4.new_markdown_cell('Model configurations were explored using validation and evaluation feedback. These results are not an independent estimate of generalization.')])
for name,notebook in [('01_training_data.ipynb',nb1),('02_activity_statistics.ipynb',nbstats),('03_content_category_ablation.ipynb',nbablation),('04_model_selection.ipynb',nbselection),('05_final_training.ipynb',nb2)]:
    os.chdir(ROOT)
    shell=InteractiveShell.instance()
    shell.reset(new_session=True)
    count=0
    for cell in notebook.cells:
        if cell.cell_type!='code': continue
        count+=1
        with capture_output() as captured:
            result=shell.run_cell(cell.source,store_history=False)
        if result.error_before_exec or result.error_in_exec:
            raise RuntimeError(f'Notebook {name}, cell {count} failed') from (result.error_before_exec or result.error_in_exec)
        cell.execution_count=count;cell.outputs=[]
        if captured.stdout: cell.outputs.append(nbf.v4.new_output('stream',name='stdout',text=captured.stdout))
        if captured.stderr: cell.outputs.append(nbf.v4.new_output('stream',name='stderr',text=captured.stderr))
        for obj in captured.outputs: cell.outputs.append(nbf.v4.new_output('display_data',data=obj.data,metadata=obj.metadata))
    nbf.write(notebook,OUT/name)
    print('Wrote',OUT/name,flush=True)
