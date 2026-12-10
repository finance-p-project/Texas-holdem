"""Frozen-policy round robin, six matchups, no learning, virtual chips."""
import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tournament_models import TeamModel
from train_nashpg import play

MODES='ABCD'


def load_models(run):
    models, hashes = {}, {}
    for mode in MODES:
        path=run/mode/'final.pt'
        data=torch.load(path,map_location='cpu',weights_only=True)
        if data['mode']!=mode:
            raise ValueError(f'Checkpoint mode mismatch: {path}')
        model=TeamModel(mode)
        model.load_state_dict(data['model'])
        models[mode]=model.eval().requires_grad_(False)
        hashes[mode]=hashlib.sha256(path.read_bytes()).hexdigest()
    return models,hashes


def stack_bin(x):
    for upper,label in [(5,'0-5'),(15,'5-15'),(30,'15-30'),(100,'30-100')]:
        if x<upper:
            return label
    return '100+'


def behavior(match,a,b,side,counts):
    for x in match.action_log:
        model,opp=(a,b) if x['team']==side else (b,a)
        action=x['action']
        # Mutually exclusive realized action categories.
        if x['all_in']:
            action='all_in_call' if action=='call' else 'all_in_raise'
        counts[(model,opp,x['street'],stack_bin(x['stack_bb']),action)]+=1


def summarize_pair(rows,seed):
    if len(rows)%2 or not rows:
        raise ValueError('Need complete seat-swapped pairs')
    win=np.array([r['win'] for r in rows],dtype=float)
    loss=np.array([r['loss'] for r in rows],dtype=float)
    # Bootstrap paired clusters, NOT individual games.
    pairwin=win.reshape(-1,2).mean(1)
    pairloss=loss.reshape(-1,2).mean(1)
    rng=np.random.default_rng(seed)
    ids=rng.integers(0,len(pairwin),size=(2000,len(pairwin)))
    lo,hi=np.quantile(pairwin[ids].mean(1),[.025,.975])
    blo,bhi=np.quantile(pairloss[ids].mean(1),[.025,.975])
    return dict(model_a=rows[0]['model_a'],model_b=rows[0]['model_b'],
                matches=len(rows),wins_a=int(win.sum()),wins_b=int(loss.sum()),
                unresolved=sum(r['truncated'] for r in rows),
                win_a=float(win.mean()),win_b=float(loss.mean()),
                ci_a_low=float(lo),ci_a_high=float(hi),
                ci_b_low=float(blo),ci_b_high=float(bhi),
                mean_hands=float(np.mean([r['hands'] for r in rows])),
                mean_survivors_a=float(np.mean([r['survivors_a'] for r in rows])),
                mean_survivors_b=float(np.mean([r['survivors_b'] for r in rows])))


def write_csv(path,rows):
    if not rows:
        return
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run_round_robin(run,out,matches,seed,sb,bb,max_hands):
    if matches<2 or matches%2 or seed<0 or not 0<sb<bb or max_hands<1:
        raise ValueError('Require positive even match count, valid blinds and seed')
    models,hashes=load_models(run)
    out.mkdir(parents=True,exist_ok=False)
    config=dict(run=str(run),matches_per_pair=matches,seed=seed,sb=sb,bb=bb,
                max_hands=max_hands,checkpoint_sha256=hashes,
                method='same random seed per two seat-swapped games; frozen policies',
                ci='paired bootstrap, 2000 resamples; conditional on trained checkpoints')
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    allrows,summaries=[],[]
    counts=Counter()
    for k,(a,b) in enumerate(itertools.combinations(MODES,2)):
        rows=[]
        for i in range(matches):
            pair_seed=seed+i//2  # common seeds for all six pairings
            side=i%2
            _,stats,m=play(models[a],models[b],pair_seed,side,sb,bb,max_hands,
                           collect=False)
            row=dict(model_a=a,model_b=b,pair=i//2,seed=pair_seed,side_a=side,
                     win=stats['win'],loss=stats['loss'],truncated=stats['truncated'],
                     hands=stats['hands'],survivors_a=stats['survivors'],
                     survivors_b=sum(s>0 and t!=side for s,t in zip(m.stacks,m.teams)),
                     chip_delta_a=stats['chip_delta'])
            rows.append(row)
            behavior(m,a,b,side,counts)
            if i<2:
                m.save_log(out/f'example_{a}_{b}_{i}.json')
        allrows.extend(rows)
        summary=summarize_pair(rows,seed+k)
        summaries.append(summary)
        write_csv(out/'matches.csv',allrows)
        write_csv(out/'summary.csv',summaries)
        write_csv(out/'behavior.csv',[dict(model=a,opponent=b,street=s,stack_bb_bin=bbin,
                            action=action,count=n) for (a,b,s,bbin,action),n in sorted(counts.items())])
        print(f"{a} vs {b}: {summary['wins_a']} / {summary['wins_b']} / "
              f"{summary['unresolved']} ({a} win {summary['win_a']:.3f})",flush=True)
    return summaries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--matches',type=int,default=1000)
    p.add_argument('--seed',type=int,default=3_000_000_000)
    p.add_argument('--sb',type=int,default=None)
    p.add_argument('--bb',type=int,default=None)
    p.add_argument('--max-hands',type=int,default=None)
    a=p.parse_args()
    c=json.loads((a.run/'config.json').read_text(encoding='utf8'))
    torch.set_num_threads(1)
    run_round_robin(a.run,a.out,a.matches,a.seed,
                    c['sb'] if a.sb is None else a.sb,
                    c['bb'] if a.bb is None else a.bb,
                    c['max_hands'] if a.max_hands is None else a.max_hands)


if __name__=='__main__':
    main()
