"""Run grouped validation and reproduce the original fixed-setting test."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .models import SETUPS, fit_score, save_metrics, select, write_csv

ROOT = Path(__file__).resolve().parents[1]


def load():
    base = ROOT / 'work/data'
    if not (base / 'features.npz').exists():
        base = ROOT / 'data/processed'
    print('Using', base.relative_to(ROOT))
    with np.load(base / 'features.npz', allow_pickle=False) as archive:
        d = {key: archive[key] for key in archive.files}
    # Both sensors share the same row order. Store each column only once.
    if 'X_both' not in d:
        d['X_both'] = np.hstack([d['X_back'], d['X_thigh']])
    split = json.loads((base / 'participant_splits.json').read_text())
    if split != json.loads((ROOT / 'data/processed/participant_splits.json').read_text()):
        raise ValueError('Participant assignments differ from the original experiment.')
    dev = np.isin(d['participant_ids'], split['development'])
    test = np.isin(d['participant_ids'], split['test'])
    assert not (dev & test).any() and dev.sum() == 48153 and test.sum() == 12061
    return d, split, dev, test


def experiment(kind, repeat_validation=False):
    """Optional CV is diagnostic. Test fits always use the archived choices."""
    d, split, dev, test = load()
    ids, y, counts = d['participant_ids'], d['Y'], d['activity_counts']
    frozen = json.loads((ROOT / 'results/settings.json').read_text())
    if kind == 'DNN':
        from .neural_network import train_predict, tune
    summary = []
    for setup in SETUPS:
        key = kind + '_' + setup
        print(key, flush=True)
        out = ROOT / 'work/runs' / key
        out.mkdir(parents=True, exist_ok=True)
        x = d['X_' + setup]
        cfg = frozen[key]
        with threadpool_limits(limits=1):
            if repeat_validation:
                if kind == 'DNN':
                    chosen, _ = tune(x[dev], y[dev], ids[dev], split, out)
                else:
                    chosen, _, rows = select(kind, x[dev], y[dev], counts[dev], ids[dev], split)
                    write_csv(out / 'cv_results.csv', rows)
                (out / 'validation_choice.json').write_text(json.dumps(chosen, indent=2))
            if kind == 'DNN':
                scores, losses, _, _ = train_predict(x, y, dev, test, cfg['learning_rate'])
                write_csv(out / 'final_loss.csv', [dict(epoch=i, loss=l) for i,l in enumerate(losses,1)])
            else:
                _, scores = fit_score(kind, cfg['value'], x, y, counts, dev, test)
        rows = save_metrics(out, kind, setup, y[test], scores, ids[test],
                            d['window_ids'][test], d['label_names'].tolist(), cfg, counts[test])
        summary.extend(rows)
    return pd.DataFrame(summary)
