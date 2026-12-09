"""Four neural team policies for research-only virtual-chip Hold'em."""
import argparse
import copy
import csv
import itertools
import json
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.distributions import Categorical
from poker_env import PokerEnv, DECK

MODES = {'A': (False, False), 'B': (False, True),
         'C': (True, False), 'D': (True, True)}  # central, share
ACTIONS = ('fold', 'check_call', 'min_raise', 'half_pot_raise', 'all_in')
PUBLIC, CARD, SIGNAL = 96, 52, 8
LOCAL_DIM = PUBLIC + 3*CARD + SIGNAL
CENTRAL_DIM = PUBLIC + 3*CARD


def cards_vector(cards):
    return [float(c in cards) for c in DECK]


def inputs(env, share):
    """Trusted environment adapter. Policies get tensors, not the environment."""
    obs = env.observation()
    p = obs['player']
    order = [(p+i)%6 for i in range(6)]
    mates = [q for q in order[1:] if obs['teams'][q] == obs['teams'][p]]
    x = cards_vector(obs['board'])
    x += [float(obs['street']==s) for s in ('preflop','flop','turn','river')]
    x += [float(obs['dealer']==q) for q in order]
    for key in ('stacks','street_bets','contributed'):
        x += [obs[key][q]/1000 for q in order]
    x += [float(obs['folded'][q]) for q in order]
    x += [float(obs['teams'][q]==obs['teams'][p]) for q in order]
    lo, hi = obs['legal_actions'].get('raise',(0,0))
    x += [obs['pot']/1000, obs['legal_actions'].get('call',0)/1000, lo/1000, hi/1000]
    own = cards_vector(obs['hole_cards'])
    others = sum((cards_vector(env._hole[q]) for q in mates), []) if share else [0.]*(2*CARD)
    local = torch.tensor(x+own+others, dtype=torch.float32)
    central = torch.tensor(x+(own+others if share else [0.]*(3*CARD)), dtype=torch.float32)
    assert len(x)==PUBLIC and len(local)==CENTRAL_DIM and len(central)==CENTRAL_DIM
    return local, central, action_options(obs)


def action_options(obs):
    legal = obs['legal_actions']
    out = [None]*len(ACTIONS)
    if 'fold' in legal: out[0]=('fold',None)
    if 'check' in legal: out[1]=('check',None)
    elif 'call' in legal: out[1]=('call',None)
    if 'raise' in legal:
        lo,hi=legal['raise']
        half=min(hi,max(lo,max(obs['street_bets'])+obs['pot']//2))
        seen=set()
        for i,n in enumerate((lo,half,hi),2):
            if n not in seen: out[i]=('raise',n); seen.add(n)
    return out


class Team(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode=mode
        central,self.share=MODES[mode]
        self.locals=nn.ModuleList(nn.Sequential(nn.Linear(LOCAL_DIM,32),nn.Tanh(),nn.Linear(32,5)) for _ in range(3))
        self.central=nn.Sequential(nn.Linear(CENTRAL_DIM,32),nn.Tanh(),nn.Linear(32,SIGNAL),nn.Tanh()) if central else None

    def distribution(self, slot, local, central, options):
        signal=self.central(central) if self.central is not None else local.new_zeros(SIGNAL)
        logits=self.locals[slot](torch.cat((local,signal)))
        mask=torch.tensor([o is not None for o in options])
        return Categorical(logits=logits.masked_fill(~mask,-torch.inf))


def play(a,b,deal,pair,side,training=False):
    env=PokerEnv(teams=tuple((p+side)%2 for p in range(6)))
    obs=env.reset(seed=deal,dealer=pair%6)
    seats=[[p for p in range(6) if env.teams[p]==t] for t in (0,1)]
    logs=[]; entropy=[]
    while obs is not None:
        p=obs['player']; t=env.teams[p]; model=(a,b)[t]
        with torch.set_grad_enabled(training and t==0):
            local,central,options=inputs(env,model.share)
            dist=model.distribution(seats[t].index(p),local,central,options)
            choice=dist.sample()
            if training and t==0:
                logs.append(dist.log_prob(choice)); entropy.append(dist.entropy())
        action,amount=options[choice.item()]
        obs=env.step(action,amount)
    score=env.result()['team_rewards'][0]
    loss=(-torch.stack(logs).sum()*(score/1000)-0.01*torch.stack(entropy).sum()) if logs else None
    return score,loss


@torch.no_grad()
def match(a,b,hands,seed):
    scores=[]; rng=Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for i in range(hands):
            if i%2==0: deal=rng.getrandbits(32)
            scores.append(play(a,b,deal,i//2,i%2)[0])
    return dict(hands=hands,mean_chips=sum(scores)/hands,bb_per_100=sum(scores)/hands*10,
                win_rate=sum(s>0 for s in scores)/hands,tie_rate=sum(s==0 for s in scores)/hands)


def frozen(model):
    return copy.deepcopy(model).eval().requires_grad_(False)


def train(seed,rounds,batch,eval_hands,out):
    if not (0<=seed<1000000 and rounds>0 and batch>=8 and batch%8==0 and eval_hands>=2 and eval_hands%2==0):
        raise ValueError('seed 0..999999, positive rounds, batch multiple of 8, even eval-hands')
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    models={}
    for mode in MODES:
        torch.manual_seed(seed)  # identical initial local network weights
        models[mode]=Team(mode)
    opts={m:torch.optim.Adam(net.parameters(),lr=.001) for m,net in models.items()}
    baseline=frozen(models['A'])
    fixed_seed=seed+10000000
    initial={m:match(net,baseline,eval_hands,fixed_seed) for m,net in models.items()}
    rng=Random(seed); torch.manual_seed(seed+1000000)
    with (out/'train.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['round','model','hands','mean_chips','loss'])
        for r in range(1,rounds+1):
            pool=[frozen(net) for net in models.values()]
            deals=[rng.getrandbits(32) for _ in range(batch//2)]
            for m,net in models.items():
                losses=[]; scores=[]
                for i in range(batch):
                    j=i//2
                    score,loss=play(net,pool[(j+r-1)%4],deals[j],(r-1)*(batch//2)+j,i%2,True)
                    scores.append(score)
                    if loss is not None: losses.append(loss)
                loss=torch.stack(losses).sum()/batch
                if not torch.isfinite(loss): raise FloatingPointError(m)
                opts[m].zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.0); opts[m].step()
                w.writerow([r,m,batch,sum(scores)/batch,loss.item()]); f.flush()
            if r==1 or r%5==0 or r==rounds: print(f'round {r}/{rounds}',flush=True)
    for m,net in models.items():
        torch.save(dict(version=1,mode=m,seed=seed,rounds=rounds,batch=batch,state_dict=net.state_dict()),out/f'{m}.pt')
    final={m:match(net,baseline,eval_hands,fixed_seed) for m,net in models.items()}
    pairs=[]
    for a,b in itertools.combinations(MODES,2):
        result=match(models[a],models[b],eval_hands,seed+20000000)
        pairs.append(dict(model_a=a,model_b=b,**result))
    with (out/'matches.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0])); w.writeheader(); w.writerows(pairs)
    summary=dict(seed=seed,rounds=rounds,batch=batch,training_hands_per_model=rounds*batch,
                 baseline='frozen untrained A network',initial=initial,final=final,matches=pairs)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--rounds',type=int,default=20)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--eval-hands',type=int,default=240)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    train(a.seed,a.rounds,a.batch,a.eval_hands,a.out or Path('results/four_models')/f'seed{a.seed}')
