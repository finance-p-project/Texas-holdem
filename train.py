"""Initial REINFORCE experiment for virtual-chip team Hold'em."""
import argparse
import csv
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.distributions import Categorical
from poker_env import PokerEnv, DECK
from app import bot_action

ACTIONS = ('fold', 'check_call', 'min_raise', 'half_pot_raise', 'all_in')
DIM = 148


def encode(obs):
    """Actor-relative private/public state; never reads deck or other hole cards."""
    p = obs['player']
    order = [(p+i) % 6 for i in range(6)]
    x = [float(c in obs['hole_cards']) for c in DECK]
    x += [float(c in obs['board']) for c in DECK]
    x += [float(obs['street'] == s) for s in ('preflop','flop','turn','river')]
    x += [float(obs['dealer'] == q) for q in order]
    for key in ('stacks','street_bets','contributed'):
        x += [obs[key][q]/1000 for q in order]
    x += [float(obs['folded'][q]) for q in order]
    x += [float(obs['teams'][q] == obs['teams'][p]) for q in order]
    lo, hi = obs['legal_actions'].get('raise', (0,0))
    x += [obs['pot']/1000, obs['legal_actions'].get('call',0)/1000, lo/1000, hi/1000]
    assert len(x) == DIM
    return torch.tensor(x, dtype=torch.float32)


def choices(obs):
    legal = obs['legal_actions']
    out = [None]*len(ACTIONS)
    if 'fold' in legal: out[0] = ('fold', None)
    if 'check' in legal: out[1] = ('check', None)
    elif 'call' in legal: out[1] = ('call', None)
    if 'raise' in legal:
        lo, hi = legal['raise']
        half = min(hi, max(lo, max(obs['street_bets']) + obs['pot']//2))
        seen = set()
        for i, amount in enumerate((lo,half,hi), 2):
            if amount not in seen:
                out[i] = ('raise', amount)
                seen.add(amount)
    return out


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(DIM,32), nn.Tanh(), nn.Linear(32,len(ACTIONS)))

    def distribution(self, obs):
        options = choices(obs)
        mask = torch.tensor([a is not None for a in options])
        return Categorical(logits=self.net(encode(obs)).masked_fill(~mask, -torch.inf)), options


def hand(policies, mode, seed, index, training):
    # Each pair uses the same deal and dealer, swapping the learning team's seats.
    side = index % 2
    teams = tuple((p+side)%2 for p in range(6))
    env = PokerEnv(teams=teams)
    obs = env.reset(seed=seed, dealer=(index//2)%6)
    seats = [p for p in range(6) if teams[p]==0]
    rngs = [Random(seed*7+p+1) for p in range(6)]
    logs = [[] for _ in range(3)]
    while obs is not None:
        p = obs['player']
        if p in seats:
            i = seats.index(p)
            dist, options = policies[i].distribution(obs)
            action = dist.sample()
            if training: logs[i].append(dist.log_prob(action))
            a, amount = options[action.item()]
        else:
            a, amount = bot_action(obs, rngs[p])
        obs = env.step(a, amount)
    result = env.result()
    key = 'individual_rewards' if mode=='individual' else 'shared_rewards'
    returns = [result[key][p]/1000 for p in seats]
    return logs, returns, result['team_rewards'][0]


@torch.no_grad()
def evaluate(policies, mode, seed, n):
    # Validation RNG does not change the training RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        rng = Random(seed)
        results = []
        for i in range(n):
            if i%2==0: deal = rng.getrandbits(32)
            results.append(hand(policies,mode,deal,i,False)[2])
    return {'mean_team_chips':sum(results)/n, 'win_rate':sum(r>0 for r in results)/n,
            'tie_rate':sum(r==0 for r in results)/n}


def train(mode, seed, updates, batch, validation_hands, out):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = Random(seed)
    policies = nn.ModuleList(Policy() for _ in range(3))
    optimizer = torch.optim.Adam(policies.parameters(), lr=0.001)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'log.csv').exists() or (out/'final.pt').exists():
        raise FileExistsError(f'Choose a fresh output directory: {out}')
    baseline = evaluate(policies,mode,seed+10_000_000,validation_hands)
    print('Initial validation:',baseline,flush=True)
    with (out/'log.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['update','mean_team_chips','loss'])
        for u in range(1,updates+1):
            losses=[]; chips=[]
            for i in range(batch):
                if i%2==0: deal=rng.getrandbits(32)
                logs, rewards, score=hand(policies,mode,deal,(u-1)*batch+i,True)
                chips.append(score)
                for log,r in zip(logs,rewards):
                    if log: losses.append(-torch.stack(log).sum()*r)
            if not losses: raise RuntimeError('No policy actions sampled')
            loss=torch.stack(losses).sum()/batch
            if not torch.isfinite(loss): raise FloatingPointError('Non-finite loss')
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(policies.parameters(),1.0)
            optimizer.step()
            row=[u,sum(chips)/batch,loss.item()];writer.writerow(row);f.flush()
            if u==1 or u%10==0 or u==updates: print('update, team chips, loss:',row,flush=True)
    final=evaluate(policies,mode,seed+10_000_000,validation_hands)
    torch.save({'version':1,'mode':mode,'seed':seed,'obs_dim':DIM,'actions':ACTIONS,
                'updates':updates,'batch':batch,'validation_seed':seed+10_000_000,
                'state_dict':policies.state_dict()},out/'final.pt')
    print('Final validation:',final,flush=True)
    print('Saved:',out,flush=True)
    return baseline,final


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['individual','shared'],required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--updates',type=int,default=100)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--validation-hands',type=int,default=600)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if not (0<=a.seed<1_000_000 and a.updates>0 and a.batch>0 and a.batch%2==0
            and a.validation_hands>0 and a.validation_hands%2==0):
        p.error('Use seed 0..999999, positive updates and positive even batch/validation-hands')
    train(a.mode,a.seed,a.updates,a.batch,a.validation_hands,
          a.out or Path('results')/a.mode/f'seed{a.seed}')
