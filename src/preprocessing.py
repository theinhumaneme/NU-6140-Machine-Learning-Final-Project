"""Rebuild the common HARTH arrays from the original UCI files."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['walking','running','shuffling','stairs','standing','sitting','lying','cycling']
CODES = {1:0, 2:1, 3:2, 4:3, 5:3, 6:4, 7:5, 8:6, 13:7, 14:7, 130:7, 140:7}
AXES = [s+'_'+a for s in ('back','thigh') for a in 'xyz']
STATS = ['mean','std','min','max','median','iqr','rms','dominant_hz',
         'power_0.5_3hz','entropy_bits','mean_q1','mean_q2','mean_q3','mean_q4']
FEATURES = [a+'_'+s for a in AXES for s in STATS]


def extract(x):
    """Input (windows,100,6). Keep gravity for statistics, remove DC for motion spectra."""
    mean = x.mean(axis=1)
    q1, med, q3 = np.percentile(x, [25,50,75], axis=1)
    freq = np.fft.rfftfreq(100, d=.02)[1:]
    power = abs(np.fft.rfft(x-mean[:,None,:], axis=1)[:,1:,:]/100)**2
    power[:,:-1,:] *= 2  # one-sided spectrum, excluding Nyquist
    total = power.sum(axis=1)
    flat = total < 1e-16
    p = power / np.where(flat,1,total)[:,None,:]
    entropy = -(p*np.log2(np.where(p>0,p,1))).sum(axis=1)
    quarter = x.reshape(-1,4,25,6).mean(axis=2)
    values = [mean,x.std(axis=1),x.min(axis=1),x.max(axis=1),med,q3-q1,
              np.sqrt((x*x).mean(axis=1)),np.where(flat,0,freq[power.argmax(axis=1)]),
              power[:,freq<=3,:].sum(axis=1),np.where(flat,0,entropy),
              *quarter.transpose(1,0,2)]
    return np.stack(values,axis=-1).reshape(-1,84).astype('float32')


def starts_and_tails(times):
    cuts = np.r_[0,np.flatnonzero(abs(np.diff(times)-20_000_000)>1000)+1,len(times)]
    starts, tails = [], []
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        stop = lo+100*((hi-lo)//100)
        starts.extend(range(lo,stop,100))
        tails.extend(range(stop,hi))
    return np.array(starts,dtype=int),np.array(tails,dtype=int)


def load(raw):
    blocks, audit = [], []
    files = sorted(raw.glob('S*.csv'))
    if len(files)!=22 or not (raw/'S006.csv').exists():
        raise ValueError('Expected 22 HARTH CSVs including S006 in '+str(raw))
    for file in files:
        df = pd.read_csv(file,usecols=['timestamp',*AXES,'label'],skipinitialspace=True)
        t = pd.to_datetime(df.timestamp,format='mixed').to_numpy(dtype='datetime64[ns]').astype('int64')
        x = df[AXES].to_numpy(dtype=float)
        labels = df.label.map(CODES)
        if df.isna().any().any() or labels.isna().any() or not np.isfinite(x).all():
            raise ValueError('Invalid readings or unmapped activity in '+file.name)
        step = np.median(np.diff(t))/1e6
        row = dict(person=file.stem, rows=len(t), median_ms=step)
        audit.append(row)
        if file.stem=='S006':
            row.update(status='excluded_pending_timestamp_review')
            continue
        if abs(step-20)>.001:
            raise ValueError('Check timestamps in '+file.name)
        y = labels.to_numpy(dtype=int)
        starts,tails = starts_and_tails(t)
        idx = starts[:,None]+np.arange(100)
        counts = np.stack([(y[idx]==i).sum(axis=1) for i in range(8)],axis=1).astype('uint8')
        features = np.vstack([extract(x[idx[i:i+512]]) for i in range(0,len(idx),512)])
        row.update(status='included',windows=len(idx),mixed=((counts>=10).sum(1)>1).sum(),
                   discarded_rows=len(tails))
        row.update({'discarded_'+name:int((y[tails]==i).sum()) for i,name in enumerate(LABELS)})
        blocks.append((features,counts,np.full(len(idx),file.stem),starts+1))
    return (*[np.concatenate(b) for b in zip(*blocks)],pd.DataFrame(audit))


def split_people(ids, targets):
    """Balance activity coverage and mixed-window counts without using model scores."""
    people = np.unique(ids)
    summaries = np.column_stack([targets,targets.sum(1)>1,np.ones(len(ids))])
    support = np.array([summaries[ids==person].sum(0) for person in people])
    rng = np.random.default_rng(6140)
    trials = np.array([rng.permutation(len(people)) for _ in range(5000)])
    parts = np.split(trials,[4,10,16],axis=1)
    cost = np.zeros(len(trials))
    for part in parts:
        counts = support[part].sum(axis=1)
        cost[(counts==0).any(1)] = np.inf
        cost += ((counts/support.sum(0)*len(people)/part.shape[1]-1)**2).mean(axis=1)
    if not np.isfinite(cost).any():
        raise ValueError('No candidate covers all labels')
    test,*validation = [sorted(people[p[cost.argmin()]].tolist()) for p in parts]
    dev = sorted(set(people.tolist())-set(test))
    return dict(test=test,development=dev,folds=[
        dict(train=sorted(set(dev)-set(v)),validation=v) for v in validation])


def prepare(raw=ROOT/'data/raw',out=ROOT/'work/data'):
    """Build the 21-participant dataset from the UCI release."""
    x,c,ids,rows,audit = load(raw)
    y = (c>=10).astype('uint8')
    if (x.shape!=(60214,84) or not np.isfinite(x).all() or
        not (c.sum(1)==100).all() or not (y.sum(1)>=1).all() or
        (y.sum(1)>1).sum()!=4035 or np.unique(ids).size!=21 or
        y.sum(0).tolist()!=[12671,2970,4046,1677,7966,26442,4113,4611]):
        raise ValueError('Inputs differ from audited release. Check the dataset version.')
    splits = split_people(ids,y)
    names = np.array([f'{p}:{r}' for p,r in zip(ids,rows)])
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'features.npz', X_back=x[:,:42],X_thigh=x[:,42:],X_both=x,
                        Y=y,activity_counts=c,participant_ids=ids,window_ids=names,
                        start_rows=rows,label_names=np.array(LABELS),feature_names=np.array(FEATURES))
    audit.to_csv(out/'dataset_summary.csv',index=False)
    for name,data in [('participant_splits',splits),('feature_names',dict(features=FEATURES,labels=LABELS))]:
        (out/(name+'.json')).write_text(json.dumps(data,indent=2)+'\n')
    return audit
