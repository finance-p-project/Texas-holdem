"""Plot intermediate learning results from a completed or ongoing run."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def rows(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    a=p.parse_args()
    out=a.run/'plots'
    out.mkdir(exist_ok=True)
    for filename,key,title,ylabel in [
        ('evaluation.csv','win','Fixed baseline evaluation','Win fraction (all matches)'),
        ('evaluation.csv','truncated','Unresolved matches','Unresolved fraction'),
        ('evaluation.csv','chip_delta','Fixed baseline chip change','Mean chip change'),
        ('evaluation.csv','all_in_rate','Fixed baseline all-in frequency','All-in fraction'),
        ('train.csv','anchor_kl','NashPG anchor divergence','Mean forward KL'),
        ('train.csv','entropy','Policy entropy','Mean entropy'),
        ('train.csv','value_loss','Critic loss','Mean squared error'),
        ('train.csv','hands','Match duration','Mean hands per match')]:
        fig,ax=plt.subplots(figsize=(8,4.5))
        plotted=False
        for mode in 'ABCD':
            file=a.run/mode/filename
            if not file.exists():
                continue
            r=rows(file)
            if not r:
                continue
            ax.plot([int(v['train_hands']) for v in r],[float(v[key]) for v in r],
                    marker='o',markersize=3,label=mode)
            plotted=True
        if plotted:
            ax.set(title=title,xlabel='Cumulative training hands',ylabel=ylabel)
            ax.grid(alpha=.2)
            ax.legend()
            fig.tight_layout()
            fig.savefig(out/f'{key}.png',dpi=180)
        plt.close(fig)
    print(out)


if __name__=='__main__':
    main()
