# Early warning from learning activity

This project predicts the probability that a student records no learning platform clicks during the 14 days after an early course observation period. Predictions use student context, learning platform activity and assessment records available through day 28. Performance is measured by binary log loss, where lower is better.

The model combines tabular predictions, activity state features, a neural meta model and a next click hazard branch. The 128 neuron neural variant received a **0.1684** public leaderboard score.

## Architecture

![Model architecture](figures/pipeline_neural.png)

1. A three model CatBoost ensemble, logistic regression and a base MLP produce separate probabilities. The base MLP has hidden layers of 128 and 32 neurons.
2. Hidden Markov model (HMM) state summaries, transition features, course context and base predictions form the stack inputs.
3. A logistic meta model and a shallow CatBoost meta model each predict a probability. Their outputs are averaged equally.
4. An additional neural meta model with one 128 neuron hidden layer and ReLU activation predicts from the stack inputs. Its output has 20% weight in a blend with the 50/50 meta model average.
5. A separate CatBoost based next click hazard model estimates the probability of no clicks over the next 14 days. Its prediction receives 12.5% weight in the final blend.

The two MLPs are different models. The base MLP predicts from student features. The neural meta model predicts from stack inputs. If `p_stack` is the average of the logistic and CatBoost meta models, `p_neural` is the neural meta model prediction and `p_hazard` is the hazard prediction, the final probability is:

```text
p_final = 0.875 × (0.80 × p_stack + 0.20 × p_neural)
        + 0.125 × p_hazard
```

## Results and evaluation

The training set contains 13,042 labeled rows. Three fold grouped cross validation keeps every `student_group` in one fold. Historical presentation holdouts provide additional checks. Student groups appearing in a holdout are removed from its training partition.

| Submission | Grouped out of fold log loss | Kaggle public log loss |
|---|---:|---:|
| Earlier CatBoost/logistic blend | 0.182919 | 0.1715 |
| Seed 2026 stack + hazard | 0.183357 | 0.1686 |
| Stack + neural meta model, 128 → 64 → 32, 10% | 0.183582 | 0.1685 |
| **Stack + neural meta model, 128, 20%** | 0.183650 | **0.1684** |
| Same neural blend with CatBoost meta L2 = 30 | 0.183578 | 0.1685 |

The public leaderboard uses approximately 30% of the competition test rows. Public scores are rounded and do not establish final private ranking. The neural variants improved the displayed public score but worsened grouped training validation in this comparison.

The seed 2026 stack with L2 = 80 and the hazard branch scored 0.1686 publicly. A later neural blend scored 0.1685, followed by the 128 neuron model with 20% neural weight at 0.1684. Both neural architecture and weight changed between those two submissions, so their individual effects cannot be determined from the public scores alone. L2 = 80 was an exploratory regularization setting. In the historical holdout comparison, L2 = 30 had the lowest weighted loss among the displayed values. In the same neural blend, L2 = 30 achieved grouped validation loss 0.183578 compared with 0.183650 for L2 = 80. The public scores were 0.1685 and 0.1684 respectively.

**Evaluation:** Several model configurations and blend weights were compared using training validation and evaluation feedback, including public leaderboard scores. The public scores helped choose between submitted variants, including the L2 comparison above. These results are exploratory and do not provide an independent estimate of final generalization.

## Parameter choices and limitations

The project used exploratory settings under limited development time. Not every parameter was systematically tuned, and the settings below should not be presented as values proven optimal. Some submitted configurations improved the public score while their grouped validation loss worsened. Several architectures, blend weights, seeds and L2 values were compared, but the comparisons did not cover every combination.

| Component | Setting in the documented submission | Basis and limitation |
|---|---|---|
| CatBoost base ensemble | Depth 7, learning rate 0.03, L2 20, random strength 0.7, three seed and iteration pairs | Exploratory ensemble settings. A complete search for every parameter was not established. |
| Logistic base model | C = 0.25, 50 selected numeric features | Exploratory regularization and feature selection settings. |
| Base MLP | Hidden layers 128 and 32, L2 penalty 5, learning rate 0.0005, maximum 100 iterations | Exploratory settings. Some fits reached the iteration limit. |
| HMM features | Two hidden states and 20 fitting iterations | Fixed feature design used to summarize activity patterns. |
| Logistic meta model | C = 0.2 | Exploratory regularization setting. |
| CatBoost meta model | Depth 2, L2 80, 200 iterations, learning rate 0.03 | Exploratory shallow model. The L2 comparison above shows the validation and public results do not agree on the best displayed value. |
| Original meta blend | 50% logistic and 50% CatBoost | Fixed experimental blend, not an independently established optimum. |
| Neural meta model | One hidden layer with 128 neurons, ReLU, L2 penalty 5, learning rate 0.0005, maximum 250 iterations | Several widths, depths and weights were explored. The documented 20% blend scored 0.1684 publicly, while grouped validation was worse than the version without this branch. |
| Hazard model | CatBoost depth 5, L2 20, learning rate 0.03, 400 iterations | Exploratory next click model trained on earlier observation windows. |
| Final blend | 80% original stack and 20% neural meta model, followed by 87.5% combined stack and 12.5% hazard | Documented submission weights. These were explored with evaluation feedback and are not established as optimal for future cohorts. |

The base CatBoost seed and iteration pairs are 3612 and 200, 1507 and 220, and 2026 and 240. The neural meta model uses seed 42. Seeds make runs reproducible and are not measures of model quality.

## Project layout

```text
.
├── README.md
├── Makefile                        # One command reproduction and checks
├── requirements.txt
├── train_final_model.py
├── figures/
│   ├── pipeline_neural.png
│   └── pipeline_neural.excalidraw
├── notebooks/
│   ├── 01_training_data.ipynb              # Training data exploration
│   ├── 02_activity_statistics.ipynb         # Activity features and statistical tests
│   ├── 03_content_category_ablation.ipynb  # Compare category representations
│   ├── 04_model_selection.ipynb             # Validation of model settings
│   └── 05_final_training.ipynb              # Train the final neural stack
├── scripts/
│   ├── build_notebooks.py          # Rebuild notebook examples and outputs
│   ├── check_inputs.py             # Check the supplied competition files
│   └── check_submission.py         # Check predictions and validation
├── analysis/                       # Training data statistical analyses
└── results/
    ├── run_diverse_clean_stack.py  # Base models, HMM features and stack caches
    ├── run_discrete_hazard.py      # Next-click hazard model
    ├── run_neural_128.py           # Train the submitted neural configuration
    ├── run_neural_l2_30_validation.py # Compare L2 values in the neural blend
    ├── create_neural_l2_30_submission.py # Generate the L2 30 comparison
    ├── run_neural_architecture_sweep.py
    ├── run_context_stacking.py     # Shared stack helpers
    ├── train_rhythm_submission.py  # Shared activity features
    ├── validation/                 # Generated validation outputs and caches
    └── submissions/                # Generated probabilities
```

## Data

Obtain the data supplied through the course competition and place the files below at the repository root:

```text
26-fall-stat-3612-group-project/
├── train.csv
├── test.csv
├── sample_submission.csv
├── vle_events.parquet
└── past_assessments.parquet
```

The competition data, generated probabilities, trained weights and validation caches are excluded by `.gitignore`. Access and redistribution are subject to the competition rules.

## Environment

The experiments used Python 3.11. Install the pinned dependencies in an isolated environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The pipeline runs on CPU. The base model and grouped fold stages can take substantial time. Seeds are specified in the scripts, but small numerical differences can occur across environments.

## Notebooks

The notebooks include saved outputs for GitHub viewing. Run them in order:

1. [Training data and activity](notebooks/01_training_data.ipynb) summarizes historical presentations and activity through day 28.
2. [Activity and statistical analysis](notebooks/02_activity_statistics.ipynb) builds activity features and computes group rates, chi square tests and adjusted logistic associations.
3. [Content category ablation](notebooks/03_content_category_ablation.ipynb) trains the category comparison models and evaluates presentation holdouts.
4. [Validation and model settings](notebooks/04_model_selection.ipynb) compares regularization values, network sizes and blend weights using saved training validation outputs. The notebook explains the limitations of the selection.
5. [Final model training](notebooks/05_final_training.ipynb) documents the architecture, trains the 128 neuron meta model and computes grouped out of fold log loss.

Start Jupyter from the repository root with `jupyter lab`, then open the notebooks. The model selection notebook requires results generated by `run_diverse_clean_stack.py`, `run_discrete_hazard.py`, `run_meta_l2_refinement.py` and `run_neural_architecture_sweep.py` in that order. The final training notebook skips the lengthy base model preparation by default. Set `RUN_PREPARATION = True` in its preparation cell when starting without caches. The neural stage runs when its prerequisites are available.

## Reproduce the neural submission

From the repository root, run one command after setting up the environment and data:

```bash
make reproduce
```

The command checks the inputs, trains the base models and hazard branch, trains the 128 neuron neural meta model and verifies the results. To use a particular Python executable, run `make reproduce PYTHON=/path/to/python`. To reproduce the wider architecture sweep, run `python results/run_neural_architecture_sweep.py` after building the base caches. The 128 neuron, 20% neural weight file is written to:

```text
results/submissions/neural_architecture_sweep/submission_128_20.csv
```

The file contains `sample_id` and `prediction` columns. Check the competition's sample submission and rules before uploading. Generated data and predictions remain local and are ignored by Git. The exact public score may vary if the software environment or pipeline inputs differ.

For a quick input check, run `make check-data`. To verify existing predictions and print grouped validation loss without retraining, run `make verify`.

After training, run `python results/run_neural_l2_30_validation.py` to reproduce the grouped L2 comparison for the neural blend.

To generate the L2 30 submission comparison, first run `python results/run_meta_l2_refinement.py`, then run `python results/create_neural_l2_30_submission.py`. This keeps the neural and hazard predictions fixed and replaces the CatBoost meta model prediction.

## Research context

- Kloft et al., [Predicting MOOC Dropout over Weeks Using Machine Learning Methods](https://aclanthology.org/W14-4111/), motivated summaries of activity over time.
- Kuzilek et al., [Student Drop-out Modelling Using Virtual Learning Environment Behaviour Data](https://doi.org/10.1007/978-3-319-98572-5_13), motivated examination of activity states and transitions. The model here uses HMM-derived features and a different prediction target.
- Prokhorenkova et al., [CatBoost: Unbiased Boosting with Categorical Features](https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html), describes the gradient-boosted tree method used in the ensemble.
- Aljohani et al., [Predicting At-Risk Students Using Clickstream Data in the Virtual Learning Environment](https://doi.org/10.3390/su11247238), motivated an experiment with recurrent models for activity sequences. The paper studies a different prediction target, and the recurrent model is not part of the submitted neural stack.
