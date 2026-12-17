"""Shared classifiers, validation and scoring for the three sensor setups."""
import csv
import json
import warnings
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SEED = 6140
GRIDS = {'SVM':[.001,.01,.1], 'Baseline':[.001,.01,.1], 'RandomForest':[12,20]}
SETUPS = ['back','thigh','both']
# Model definitions
def build(kind, value):
    if kind=='RandomForest':
        return RandomForestClassifier(n_estimators=80, max_depth=int(value),
                                      min_samples_leaf=2, max_features='sqrt',
                                      random_state=SEED, n_jobs=2)
    svc = LinearSVC(C=value, dual=False, max_iter=15000, random_state=SEED)
    model = OneVsRestClassifier(svc) if kind=='SVM' else svc
    return make_pipeline(StandardScaler(),model)


def fit_score(kind, value, x, y, counts, train, evaluate):
    model = build(kind, value)
    # Ties in the single-label baseline go to the first activity in label_names.
    target = counts[train].argmax(axis=1) if kind=='Baseline' else y[train]
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        model.fit(x[train], target)
    if kind=='Baseline':
        scores = np.eye(8,dtype=float)[model.predict(x[evaluate])]
    elif kind=='SVM':
        scores = model.decision_function(x[evaluate])
    else:
        probs = model.predict_proba(x[evaluate])
        scores = np.column_stack([p[:,1] for p in probs])
    if not np.isfinite(scores).all():
        raise ValueError('Invalid model scores')
    return model, scores


def thresholds_for(kind, truth, scores):
    if kind=='Baseline':
        return np.full(8,.5)
    grid = np.linspace(-1,1,41) if kind=='SVM' else np.linspace(.05,.95,37)
    # Prefer the standard cutoff on ties. Use pooled out-of-fold predictions only.
    grid = sorted(grid,key=lambda t:abs(t-(0 if kind=='SVM' else .5)))
    cut = []
    for j in range(8):
        yes = scores[:,j,None] >= np.array(grid)
        tp = (yes & truth[:,j,None].astype(bool)).sum(0)
        cut.append(grid[np.argmax(2*tp/(yes.sum(0)+truth[:,j].sum()))])
    return np.array(cut)


def classify(scores, cut):
    # Independent decisions. An empty prediction is retained and scored as a miss.
    return (scores>=cut).astype(int)


def macro(y,p):
    return float(f1_score(y,p,average='macro',zero_division=0))


def select(kind,x,y,counts,ids,split):
    all_scores = []
    best = None
    folds = [(np.isin(ids,f['train']),np.isin(ids,f['validation'])) for f in split['folds']]
    for value in GRIDS[kind]:
        scores = np.zeros(y.shape,dtype=float)
        for i,(train,val) in enumerate(folds,1):
            print(' ',value,'fold',i,'of 3',flush=True)
            _,scores[val] = fit_score(kind,value,x,y,counts,train,val)
        cut = thresholds_for(kind,y,scores)
        pred = classify(scores,cut)
        score = macro(y,pred)
        row = dict(parameter='max_depth' if kind=='RandomForest' else 'C',
                   value=value,pooled_tuning_macro_f1=score)
        for i,(_,val) in enumerate(folds,1):
            row['fold_'+str(i)] = macro(y[val],pred[val])
        all_scores.append(row)
        if best is None or score>best[0]:
            best = (score,dict(value=value,thresholds=cut.tolist()),scores)
    return best[1],best[2],all_scores


# Shared evaluation
def write_csv(path, rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_metrics(out,kind,setup,y,scores,ids,windows,names,params,counts):
    pred = classify(scores,np.array(params['thresholds']))
    exact = (pred==y).all(axis=1)
    mixed = y.sum(1)>1
    overall,activities,people = [],[],[]
    for subset,mask in [('all',np.ones(len(y),bool)),('single',~mixed),('mixed',mixed)]:
        if not mask.any():
            raise ValueError('Missing '+subset+' subset')
        precision,recall,f1,support = precision_recall_fscore_support(
            y[mask],pred[mask],average=None,zero_division=0)
        overall.append(dict(model=kind,sensors=setup,subset=subset,windows=int(mask.sum()),
                            macro_f1=f1.mean(),exact_set_accuracy=exact[mask].mean(),
                            empty_predictions=int((pred[mask].sum(1)==0).sum())))
        for j,name in enumerate(names):
            activities.append(dict(subset=subset,activity=name,support=support[j],
                                    precision=precision[j],recall=recall[j],f1=f1[j]))
    for person in np.unique(ids):
        mask = ids==person
        people.append(dict(participant=person,windows=int(mask.sum()),mixed=int(mixed[mask].sum()),
                           macro_f1=macro(y[mask],pred[mask]),exact_set_accuracy=exact[mask].mean(),
                           activities_present=int((y[mask].sum(0)>0).sum())))
    for file,rows in [('overall_metrics',overall),('per_activity_metrics',activities),
                      ('participant_metrics',people)]:
        write_csv(out/(file+'.csv'),rows)
    with (out/'predictions.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['window_id','participant','mixed']+
                   [prefix+name for prefix in ['true_','pred_','score_'] for name in names])
        for i in range(len(y)):
            w.writerow([windows[i],ids[i],int(mixed[i]),*y[i],*pred[i],*scores[i]])
    if kind=='Baseline':
        accuracy = float((pred.argmax(1)==counts.argmax(1)).mean())
        (out/'dominant_accuracy.json').write_text(json.dumps({'dominant_accuracy':accuracy}))
    return overall


