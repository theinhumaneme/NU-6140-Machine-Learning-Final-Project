"""Generate the comparison tables and charts used in notebook 05."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def report(archived=False):
    base = ROOT / 'results'
    out = ROOT / 'work/figures'
    out.mkdir(parents=True, exist_ok=True)
    sensors = ['back','thigh','both']
    models = ['Baseline','SVM','RandomForest','DNN']
    keys = [m+'_'+s for m in models for s in sensors]
    folders = [ROOT / 'work/runs'/key for key in keys]
    fresh = not archived and all((p/'participant_metrics.csv').is_file() for p in folders)
    if not archived and not fresh:
        raise FileNotFoundError('Expected all 12 runs. Use --review for archived metrics.')
    print('Source:', 'all 12 regenerated runs' if fresh else 'archived test results')

    def metrics(name):
        saved = pd.read_csv(base/('final_'+name+'.csv'))
        if not fresh:
            return saved
        current = pd.concat([pd.read_csv(p/(name+'.csv')).assign(configuration=p.name)
                             for p in folders],ignore_index=True)
        index = ['configuration'] + [c for c in ('subset','activity','participant') if c in saved]
        a,b = [t.set_index(index).sort_index() for t in (current,saved)]
        assert a.index.equals(b.index)
        delta = (a.select_dtypes('number') - b.select_dtypes('number')).abs().max().max()
        print(name, 'largest absolute difference from archive:', round(delta,8))
        current.to_csv(out.parent/('final_'+name+'.csv'),index=False)
        return current

    overall = metrics('overall_metrics')
    activities = metrics('per_activity_metrics')
    people = metrics('participant_metrics')
    assert len(overall)==36 and len(activities)==288 and len(people)==48

    def compare(subset,metric):
        rows = overall[overall.subset==subset]
        return 100*rows.pivot(index='model',columns='sensors',values=metric).loc[models,sensors]

    scores = compare('all','macro_f1')
    mixed = compare('mixed','exact_set_accuracy')
    print("\nTest macro-F1 (%)")
    print(scores.round(2))
    print("\nExact-set accuracy across all windows (%)")
    print(compare('all','exact_set_accuracy').round(2))
    print("\nExact-set accuracy on mixed windows (%)")
    print(mixed.round(2))
    fig, axes = plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    for ax,table,title in zip(axes,[scores,mixed],['Macro-F1 across all windows','Exact matches on mixed windows']):
        table.plot.barh(ax=ax,color=['#34619A','#D47831','#138578'],width=.78)
        ax.set(xlim=(0,105),xlabel='Percent',ylabel='',title=title)
        ax.spines[['top','right']].set_visible(False)
        for bars in ax.containers:
            ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
        ax.legend().remove()
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
    fig.savefig(out/'sensor_comparison.png',dpi=180)
    plt.close()

    print("\nActivity F1 (%) and gain over the better single sensor (points)")
    for model in models[1:]:
        rows = activities[(activities.subset=='all') & activities.configuration.str.startswith(model+'_')]
        table = 100*rows.pivot(index='activity',columns='configuration',values='f1')
        table.columns = [c.split('_')[-1] for c in table.columns]
        table = table[sensors]
        table['gain'] = table.both - table[['back','thigh']].max(axis=1)
        print(model,table.round(2),sep='\n')
        if model=='DNN':
            ax=table[sensors].plot.barh(figsize=(8,5),color=['#34619A','#D47831','#138578'])
            ax.set(xlim=(0,100),xlabel='F1 (%)',ylabel='',title='DNN performance by activity')
            ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=3,frameon=False)
            ax.figure.tight_layout()
            ax.figure.savefig(out/'activity_f1.png',dpi=180)
            plt.close()

    print("\nTest macro-F1 by participant (%)")
    print((100*people.pivot(index='configuration',columns='participant',values='macro_f1')).round(2))
