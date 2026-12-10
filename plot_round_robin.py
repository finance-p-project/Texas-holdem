"""Presentation charts for the frozen-policy round robin."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    with path.open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    a=p.parse_args()
    out=a.run/'plots'
    out.mkdir(exist_ok=True)
    modes='ABCD'
    summary=read(a.run/'summary.csv')
    grid=np.full((4,4),np.nan)
    for r in summary:
        i,j=modes.index(r['model_a']),modes.index(r['model_b'])
        grid[i,j]=float(r['win_a'])*100
        grid[j,i]=float(r['win_b'])*100
    fig,ax=plt.subplots(figsize=(6,5))
    im=ax.imshow(grid,cmap='RdYlGn',vmin=0,vmax=100)
    for i in range(4):
        for j in range(4):
            ax.text(j,i,'—' if np.isnan(grid[i,j]) else f'{grid[i,j]:.1f}%',
                    ha='center',va='center')
    ax.set(xticks=range(4),yticks=range(4),xticklabels=list(modes),
           yticklabels=list(modes),xlabel='Opponent',ylabel='Model',
           title='Frozen-policy win rate (all matches)')
    fig.colorbar(im,ax=ax,label='Win %')
    fig.tight_layout()
    fig.savefig(out/'win_heatmap.png',dpi=180)
    plt.close(fig)
    behavior=read(a.run/'behavior.csv')
    bins=['0-5','5-15','15-30','30-100','100+']
    actions=['fold','check','call','raise','all_in_call','all_in_raise']
    for m in modes:
        counts=np.zeros((len(actions),len(bins)))
        for r in behavior:
            if r['model']==m:
                counts[actions.index(r['action']),bins.index(r['stack_bb_bin'])]+=int(r['count'])
        denom=counts.sum(axis=0)
        rates=np.divide(counts,denom,out=np.zeros_like(counts),where=denom>0)*100
        fig,ax=plt.subplots(figsize=(8,4.5))
        bottom=np.zeros(len(bins))
        for act,v in zip(actions,rates):
            ax.bar(bins,v,bottom=bottom,label=act)
            bottom+=v
        ax.set(title=f'Model {m}: realized actions by stack',xlabel='Stack / BB',
               ylabel='Action share (%)',ylim=(0,100))
        ax.legend(ncol=3,fontsize=8)
        fig.tight_layout()
        fig.savefig(out/f'stack_behavior_{m}.png',dpi=180)
        plt.close(fig)
    print(out)


if __name__=='__main__':
    main()
