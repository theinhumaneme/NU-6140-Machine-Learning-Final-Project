"""Two hidden layers with independent sigmoid scores for eight activities."""
import time
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from .models import thresholds_for, classify, macro, write_csv, SEED

RATES = [0.0003, 0.001, 0.003]
EPOCHS = 20
BATCH = 512
torch.set_num_threads(1)


def train_predict(x,y,train,val,lr):
    # Learn the scale separately for every training fold.
    torch.manual_seed(SEED)
    scaler = StandardScaler()
    a = torch.tensor(scaler.fit_transform(x[train]),dtype=torch.float32)
    b = torch.tensor(y[train],dtype=torch.float32)
    v = torch.tensor(scaler.transform(x[val]),dtype=torch.float32)
    net = nn.Sequential(nn.Linear(x.shape[1],128), nn.ReLU(), nn.Dropout(.2),
                        nn.Linear(128,64), nn.ReLU(), nn.Linear(64,8))
    optimizer = torch.optim.Adam(net.parameters(),lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    history = []
    for epoch in range(EPOCHS):
        net.train()
        total = 0.
        for ix in torch.randperm(len(a)).split(BATCH):
            optimizer.zero_grad()
            loss = loss_fn(net(a[ix]),b[ix])
            loss.backward()
            optimizer.step()
            total += loss.item()*len(ix)
        history.append(total/len(a))
    net.eval()
    with torch.no_grad():
        scores = net(v).sigmoid().numpy()
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite scores')
    return scores,history,net,scaler


def tune(x,y,ids,split,out):
    rows,curves = [],[]
    best = -1
    for lr in RATES:
        scores = np.full(y.shape,np.nan)
        masks = []
        for i,f in enumerate(split['folds'],1):
            tr = np.isin(ids,f['train'])
            val = np.isin(ids,f['validation'])
            assert not (tr & val).any()
            start = time.time()
            scores[val],history,_,_ = train_predict(x,y,tr,val,lr)
            print(f'lr={lr} fold={i} time={time.time()-start:.2f}s',flush=True)
            masks.append(val)
            curves.extend(dict(rate=lr,fold=i,epoch=e,train_loss=l)
                          for e,l in enumerate(history,1))
        assert np.isfinite(scores).all()
        cut = thresholds_for('DNN',y,scores)
        pred = classify(scores,cut)
        score = macro(y,pred)
        rows.append(dict(learning_rate=lr,pooled_tuning_macro_f1=score,
                         **{f'fold_{i}':macro(y[m],pred[m]) for i,m in enumerate(masks,1)}))
        if score>best:
            best = score
            choice = dict(learning_rate=lr,thresholds=cut.tolist())
            selected = scores
    write_csv(out/'cv_results.csv',rows)
    write_csv(out/'training_loss.csv',curves)
    return choice,selected


