"""Create PNG/SVG research figures from aggregate and detailed evaluation CSVs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

MODES = ['A','B','C','D']
ACTIONS = ['fold','check','call','raise','all_in']
STREETS = ['preflop','flop','turn','river']


def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def render(run, detail, out):
    train = read(run/'train.csv')
    summary = json.loads((run/'summary.json').read_text(encoding='utf-8'))
    hands = read(detail/'hands.csv')
    actions = read(detail/'actions.csv')
    meta = json.loads((detail/'metadata.json').read_text(encoding='utf-8'))
    if meta['training_seed'] != summary['seed'] or meta['rounds'] != summary['rounds'] or meta['batch'] != summary['batch']:
        raise ValueError('Evaluation and training runs differ')
    n = meta['hands_per_match']
    if len(hands) != 20*n:
        raise ValueError('Incomplete detailed evaluation')
    for group in ('baseline','round_robin'):
        for match in {r['match'] for r in hands if r['group']==group}:
            rows = [r for r in hands if r['group']==group and r['match']==match]
            if len(rows)!=2*n or sum(int(r['chips']) for r in rows)!=0:
                raise ValueError(f'Invalid hand records: {match}')
    out.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    def save(name):
        plt.tight_layout()
        for ext in ('png','svg'):
            plt.savefig(out/f'{name}.{ext}', dpi=300, bbox_inches='tight')
        plt.close()
    def axis(title, ylabel):
        plt.title(title); plt.ylabel(ylabel); plt.axhline(0, color='gray', linewidth=.8)
    def base(m):
        return sorted([r for r in hands if r['group']=='baseline' and r['model']==m],key=lambda r:int(r['hand']))
    values = [np.array([int(r['chips']) for r in base(m)]) for m in MODES]
    if any(len(v)!=n for v in values):
        raise ValueError('Missing baseline observations')
    plt.figure(figsize=(9,5))
    for m in MODES:
        rows=sorted([r for r in train if r['model']==m],key=lambda r:int(r['round']))
        x=np.array([int(r['round']) for r in rows]); y=np.array([float(r['mean_chips']) for r in rows])
        line,=plt.plot(x,y,alpha=.18)
        k=min(10,len(y)); plt.plot(x[k-1:],np.convolve(y,np.ones(k)/k,mode='valid'),label=m,color=line.get_color())
    axis('Training reward (10-round moving mean; changing opponents)','Chips / hand'); plt.xlabel('Round'); plt.legend(); save('01_training')
    plt.figure(figsize=(8,5)); x=np.arange(4)
    for offset,key in [(-.18,'initial'),(.18,'final')]:
        plt.bar(x+offset,[summary[key][m]['mean_chips'] for m in MODES],width=.36,label=key)
    plt.xticks(x,MODES); axis('Original evaluation: before vs after training','Chips / hand'); plt.legend(); save('02_before_after')
    plt.figure(figsize=(9,5))
    for m,v in zip(MODES,values): plt.plot(np.arange(1,n+1),np.cumsum(v),label=m)
    axis('Independent evaluation vs common initial A','Cumulative virtual chips'); plt.xlabel('Hand'); plt.legend(); save('03_cumulative')
    plt.figure(figsize=(8,5)); plt.boxplot(values,tick_labels=MODES,showfliers=False)
    axis('Hand reward distribution (outliers hidden in plot only)','Chips / hand'); save('04_distribution')
    plt.figure(figsize=(9,5)); bottom=np.zeros(4)
    for action in ACTIONS:
        ratios=[]
        for m in MODES:
            rows=[r for r in actions if r['group']=='baseline' and r['model']==m]
            ratios.append(100*sum(r['action']==action for r in rows)/max(1,len(rows)))
        plt.bar(MODES,ratios,bottom=bottom,label=action); bottom+=ratios
    plt.ylabel('% of decisions'); plt.title('Realized action mix vs initial A'); plt.legend(ncol=3); save('05_actions')
    plt.figure(figsize=(8,5))
    for i in range(1,4):
        plt.bar(x+(i-2)*.25,[np.mean([int(r[f'agent_{i}']) for r in base(m)]) for m in MODES],width=.25,label=f'Agent {i}')
    plt.xticks(x,MODES); axis('Agent-level mean rewards vs initial A','Chips / hand'); plt.legend(); save('06_agents')
    for metric in ('chips','wins'):
        matrix=np.full((4,4),np.nan)
        for i,m in enumerate(MODES):
            for j,o in enumerate(MODES):
                if i==j: continue
                scores=[int(r['chips']) for r in hands if r['group']=='round_robin' and r['model']==m and r['opponent']==o]
                if len(scores)!=n: raise ValueError('Missing round-robin pair')
                matrix[i,j]=np.mean(scores) if metric=='chips' else 100*np.mean(np.array(scores)>0)
        plt.figure(figsize=(6,5)); center=0 if metric=='chips' else 50
        span=max(1,np.nanmax(np.abs(matrix-center)))
        plt.imshow(matrix,cmap='RdBu',vmin=center-span,vmax=center+span)
        for i in range(4):
            for j in range(4):
                if i!=j: plt.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',color='black',bbox=dict(facecolor='white',alpha=.75,edgecolor='none',pad=2))
        plt.xticks(range(4),MODES); plt.yticks(range(4),MODES); plt.xlabel('Opponent'); plt.ylabel('Model'); plt.colorbar(label='Chips / hand' if metric=='chips' else 'Win % (ties included in denominator)'); plt.title('Independent round-robin'); save('07_match_'+metric)
    plt.figure(figsize=(7,5)); means=[v.mean() for v in values]
    plt.plot([0,1],means[:2],marker='o',label='Independent'); plt.plot([0,1],means[2:],marker='o',label='Central'); plt.xticks([0,1],['No sharing','Sharing']); axis('Central coordination x card sharing vs initial A','Chips / hand'); plt.legend(); save('08_interaction')
    plt.figure(figsize=(10,5)); bottom=np.zeros(16); labels=[f'{m}\n{s}' for m in MODES for s in STREETS]
    for action in ACTIONS:
        ratios=[]
        for m in MODES:
            for s in STREETS:
                rows=[r for r in actions if r['group']=='baseline' and r['model']==m and r['street']==s]
                ratios.append(100*sum(r['action']==action for r in rows)/max(1,len(rows)))
        plt.bar(range(16),ratios,bottom=bottom,label=action); bottom+=ratios
    plt.xticks(range(16),labels,rotation=45,ha='right'); plt.ylabel('% of decisions'); plt.title('Action mix by street (zero = no decisions)'); plt.legend(ncol=3); save('09_streets')
    # Paired deal means: within-run uncertainty, not uncertainty across training seeds.
    plt.figure(figsize=(8,5)); rng=np.random.default_rng(12345); bounds=[]
    for v in values:
        pair=v.reshape(-1,2).mean(axis=1)
        draws=rng.choice(pair,size=(2000,len(pair)),replace=True).mean(axis=1)
        bounds.append(np.quantile(draws,[.025,.975]))
    for i,(mean,(lo,hi)) in enumerate(zip(means,bounds)):
        plt.plot([i,i],[lo,hi],color='gray'); plt.scatter(i,mean)
    plt.xticks(x,MODES); axis('95% paired-deal bootstrap intervals (single training seed)','Chips / hand'); save('10_intervals')
    print(f'Figures saved to {out}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',type=Path,required=True); p.add_argument('--detail',type=Path); p.add_argument('--out',type=Path)
    a=p.parse_args(); render(a.run,a.detail or a.run/'detail',a.out or a.run/'figures')
