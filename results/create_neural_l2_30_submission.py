"""Change the CatBoost meta L2 from 80 to 30 for the fixed neural ensemble."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
sub = root / 'submissions'
neural = pd.read_csv(sub / 'neural_architecture_sweep/submission_128_20.csv')
old = pd.read_csv(sub / 'meta_l2_refinement/submission_meta_l2_80_seed_2026_hazard12_5.csv')
new = pd.read_csv(sub / 'meta_l2_refinement/submission_meta_l2_30_seed_2026_hazard12_5.csv')
assert neural.sample_id.equals(old.sample_id) and neural.sample_id.equals(new.sample_id)
# The neural prediction and hazard remain fixed. The original mixed stack has 80% weight.
pred = neural.prediction + .8 * (new.prediction - old.prediction)
assert np.isfinite(pred).all() and pred.between(0, 1).all()
out = sub / 'submission_neural128_20_meta_l2_30_seed_2026_hazard12_5.csv'
pd.DataFrame({'sample_id': neural.sample_id, 'prediction': pred}).to_csv(out, index=False)
print('saved', out, 'rows', len(pred))
