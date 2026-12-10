"""Controlled policy probes; no training, no real money."""
import argparse
import csv
import json
from pathlib import Path
from random import Random
from collections import defaultdict
import torch
from poker_env import DECK
from tournament_env import TeamTournament
from tournament_observation import encode
from tournament_models import TeamModel

HANDS = {'AA': ('As','Ah'), 'AKs': ('Ac','Kc'),
         'JTs': ('Jd','Td'), '72o': ('7s','2h')}
STATS = ('fold','check_call','raise_non_allin','allin_raise','allin_call')


def scenario(seat, stack_bb, facing, cards, context_seed):
    """Fixed 6000 chips, 5/10 blinds. Only focal cards vary within context."""
    rng = Random(context_seed)
    suits = list('cdhs')
    rng.shuffle(suits)
    smap = dict(zip('cdhs', suits))
    variants = {k: tuple(c[0]+smap[c[1]] for c in v) for k,v in HANDS.items()}
    excluded = {c for v in variants.values() for c in v}
    others = [c for c in DECK if c not in excluded]
    rng.shuffle(others)
    dealer = (seat - (3 if facing=='unopened' else 4)) % 6
    # Two rounds of six cards; all other hole cards identical across variants.
    position = (seat-dealer-1)%6
    fixed = iter(others)
    deck = [variants[cards][i//6] if i%6==position else next(fixed)
            for i in range(12)]
    tail = [c for c in DECK if c not in deck]
    rng.shuffle(tail)
    deck += tail
    m = TeamTournament(seed=context_seed, dealer=dealer)
    target = stack_bb*10
    q,r = divmod(6000-target, 5)
    remaining = iter([q+int(i<r) for i in range(5)])
    m.stacks = [target if p==seat else next(remaining) for p in range(6)]
    obs = m.start_hand(deck=deck)
    if facing=='shove':
        m.step('raise', obs['legal_actions']['raise'][1])
    obs = m.observation()
    assert obs['player']==seat and set(obs['hole_cards'])==set(variants[cards])
    assert obs['stacks'][seat]==target
    assert sum(obs['stacks'])+obs['pot']==6000
    return m


@torch.no_grad()
def probabilities(model, m):
    o = encode(m, model.mode)
    dist,_ = model(o.local_index,*model.tensors(o))
    obs = m.observation()
    stack = obs['stacks'][obs['player']]
    out = dict.fromkeys(STATS, 0.0)
    for action, prob in zip(o.actions, dist.probs.tolist()):
        if action is None:
            continue
        kind, amount = action
        if kind=='fold':
            key='fold'
        elif kind=='raise':
            key=('allin_raise' if amount-obs['street_bets'][obs['player']]==stack
                 else 'raise_non_allin')
        elif kind=='call' and obs['legal_actions']['call']==stack:
            key='allin_call'
        else:
            key='check_call'
        out[key]+=prob
    assert abs(sum(out.values())-1)<1e-5
    return out


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(runs, out, updates, contexts):
    out.mkdir(parents=True,exist_ok=False)
    summary=[]
    detail=[]
    for root in runs:
        config=json.loads((root/'config.json').read_text(encoding='utf8'))
        if (config['sb'],config['bb'])!=(5,10):
            raise ValueError('Probe assumes training blinds 5/10')
        for mode in 'ABCD':
            for update in updates:
                path=root/mode/f'checkpoint_{update:06d}.pt'
                data=torch.load(path,map_location='cpu',weights_only=True)
                assert data['mode']==mode and data['updates']==update
                model=TeamModel(mode)
                model.load_state_dict(data['model'])
                model.eval().requires_grad_(False)
                groups=defaultdict(list)
                for stack_bb in (5,50,100):
                    for facing in ('unopened','shove'):
                        for seat in range(6):
                            for context in range(contexts):
                                for cards in HANDS:
                                    m=scenario(seat,stack_bb,facing,cards,
                                               800000+seat*10000+context)
                                    p=probabilities(model,m)
                                    row=dict(run=root.name,seed=config['seed'],mode=mode,
                                             update=update,stack_bb=stack_bb,facing=facing,
                                             cards=cards,seat=seat,context=context,**p)
                                    detail.append(row)
                                    groups[(stack_bb,facing,cards)].append(p)
                for (stack_bb,facing,cards), group in groups.items():
                    summary.append(dict(run=root.name,seed=config['seed'],mode=mode,
                                        update=update,stack_bb=stack_bb,facing=facing,
                                        cards=cards,n=len(group),
                                        **{k:sum(p[k] for p in group)/len(group) for k in STATS}))
                print(root.name,mode,update,'done',flush=True)
    write_csv(out/'summary.csv',summary)
    write_csv(out/'contexts.csv',detail)
    (out/'config.json').write_text(json.dumps(dict(runs=[str(p) for p in runs],
        updates=updates,contexts_per_seat=contexts,probe_seed_base=800000,
        stacks_bb=[5,50,100],scenarios=['unopened','shove'],
        note='Synthetic controlled states; all probabilities conditional on legal actions. Not game win rates.'),indent=2),encoding='utf8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',nargs='+',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--updates',nargs='+',type=int,default=[0,150,300,600])
    p.add_argument('--contexts',type=int,default=16)
    a=p.parse_args()
    if a.contexts<1 or min(a.updates)<0:
        p.error('Invalid contexts or updates')
    torch.set_num_threads(1)
    run(a.runs,a.out,a.updates,a.contexts)


if __name__=='__main__':
    main()
