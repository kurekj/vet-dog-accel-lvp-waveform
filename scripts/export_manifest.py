"""Write run_manifest.csv: one row per trained model with its fold (test dog), validation dog, training dogs,
seed, settings, best validation MAE, test MAE and test correlation, where the run stores them (classifier runs
store no errors and no list of training dogs; ridge runs only the test fold, test MAE and test correlation; runs
trained in units of the anchor recording store the validation MAE in those units and the test MAE in mmHg).
Run in the work directory after all trainings, including the one of master_r2e.sh."""
import csv, glob, json, os

rows = []
for p in sorted(glob.glob('runs/*/metrics.json')):
    m = json.load(open(p)); t = m.get('test') or {}
    rows.append({'run': os.path.basename(os.path.dirname(p)), 'model': m.get('model'), 'test_fold': m.get('fold'),
                 'validation_dog': m.get('val_dog'), 'training_dogs': ' '.join(m.get('train_dogs') or []),
                 'seed': m.get('seed'), 'epochs': m.get('epochs'), 'width': m.get('width'), 'inputs': m.get('inputs'),
                 'window': m.get('win'), 'fraction': m.get('frac'), 'causal_input': m.get('rt') or '',
                 'validation_mae': '' if m.get('best_val') is None else round(m['best_val'], 4),
                 'test_mae': '' if t.get('mae') is None else round(t['mae'], 4),
                 'test_r': '' if t.get('r') is None else round(t['r'], 4)})
w = csv.DictWriter(open('run_manifest.csv', 'w', newline=''), fieldnames=list(rows[0].keys()))
w.writeheader(); w.writerows(rows)
print(len(rows), 'runs')
