"""Rebuild features from the 22 bundled recordings."""
import gzip
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .preprocessing import ROOT, prepare
from .experiments import load


def build():
    recordings = sorted((ROOT / 'data/raw').glob('S*.csv.gz'))
    if len(recordings) != 22:
        raise FileNotFoundError('Expected 22 compressed recordings in data/raw.')
    with tempfile.TemporaryDirectory() as folder:
        raw = Path(folder)
        for path in recordings:
            with gzip.open(path, 'rb') as source, (raw / path.stem).open('wb') as target:
                shutil.copyfileobj(source, target)
        audit = prepare(raw)
    d, split, dev, test = load()
    assert np.array_equal(d['Y'], d['activity_counts'] >= 10)
    assert np.array_equal(d['X_both'], np.hstack([d['X_back'],d['X_thigh']]))
    assert len(set(d['window_ids'])) == len(d['Y'])
    assert (d['Y'][test].sum(1)>1).sum() == 764
    people = set(split['development'])
    assert sorted(p for f in split['folds'] for p in f['validation']) == sorted(people)
    for f in split['folds']:
        assert set(f['train']) == people - set(f['validation'])
        assert d['Y'][np.isin(d['participant_ids'], f['validation'])].sum(0).min()>0
    print('Verified 60,214 windows, including 4,035 mixed windows.')
    print('Development:',dev.sum(),' Test:',test.sum())
    return audit
