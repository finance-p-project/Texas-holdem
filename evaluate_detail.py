"""Post-training evaluation of four neural teams; virtual chips only."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from random import Random

import torch
from poker_env import PokerEnv
from train_four import Team, MODES, ACTIONS, inputs


def load_models(run):
    models = {}
    metadata = []
    for mode in MODES:
        ckpt = torch.load(run / f'{mode}.pt', map_location='cpu', weights_only=True)
        if ckpt['mode'] != mode or ckpt['version'] != 1:
            raise ValueError(f'Invalid checkpoint: {mode}')
        team = Team(mode)
        team.load_state_dict(ckpt['state_dict'])
        models[mode] = team.eval().requires_grad_(False)
        metadata.append(tuple(ckpt[k] for k in ('seed', 'rounds', 'batch')))
    if len(set(metadata)) != 1:
        raise ValueError('Checkpoints must belong to the same training run')
    return models, metadata[0]


def writer(path, fields):
    f = path.open('w', newline='', encoding='utf-8')
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    return f, w


@torch.no_grad()
def evaluate(run, out, hands, seed):
    if hands < 2 or hands % 2 or not 0 <= seed < 2**32:
        raise ValueError('Use an even number of hands >= 2 and a valid seed')
    torch.set_num_threads(1)
    models, (train_seed, rounds, batch) = load_models(run)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(train_seed)
        baseline = Team('A').eval().requires_grad_(False)
    out.mkdir(parents=True, exist_ok=False)
    (out/'metadata.json').write_text(json.dumps(dict(training_seed=train_seed, rounds=rounds,
        batch=batch, evaluation_seed=seed, hands_per_match=hands, big_blind=10,
        baseline='untrained A', paired_deals=True), indent=2), encoding='utf-8')
    specs = [('baseline', m, 'initial_A') for m in MODES]
    specs += [('round_robin', a, b) for a, b in itertools.combinations(MODES, 2)]
    teams = dict(models, initial_A=baseline)
    hfile, hw = writer(out/'hands.csv', ['group','match','hand','pair','side','model','opponent','chips','cumulative','agent_1','agent_2','agent_3'])
    afile, aw = writer(out/'actions.csv', ['group','match','hand','model','opponent','agent','street','action','policy_choice','paid','all_in'])
    try:
        for group, a, b in specs:
            match = f'{a}_vs_{b}'
            totals = [0, 0]
            rng = Random(seed)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                for i in range(hands):
                    if i % 2 == 0:
                        deal = rng.getrandbits(32)
                    env = PokerEnv(teams=tuple((p+i%2)%2 for p in range(6)))
                    obs = env.reset(seed=deal, dealer=(i//2)%6)
                    seats = [[p for p in range(6) if env.teams[p] == t] for t in (0,1)]
                    while obs is not None:
                        p = obs['player']; t = env.teams[p]; slot = seats[t].index(p)
                        mode = (a,b)[t]; net = teams[mode]
                        local, central, options = inputs(env, net.share)
                        choice = net.distribution(slot, local, central, options).sample().item()
                        action, amount = options[choice]
                        paid = amount - obs['street_bets'][p] if action == 'raise' else obs['legal_actions'].get('call',0) if action == 'call' else 0
                        all_in = paid > 0 and paid == obs['stacks'][p]
                        aw.writerow(dict(group=group,match=match,hand=i+1,model=mode,opponent=(b,a)[t],
                            agent=slot+1,street=obs['street'],action='all_in' if all_in else action,
                            policy_choice=ACTIONS[choice],paid=paid,all_in=int(all_in)))
                        obs = env.step(action, amount)
                    result = env.result()
                    for t, mode in enumerate((a,b)):
                        chips = result['team_rewards'][t]; totals[t] += chips
                        personal = [result['individual_rewards'][p] for p in seats[t]]
                        assert sum(personal) == chips
                        hw.writerow(dict(group=group,match=match,hand=i+1,pair=i//2+1,side=i%2,
                            model=mode,opponent=(b,a)[t],chips=chips,cumulative=totals[t],
                            agent_1=personal[0],agent_2=personal[1],agent_3=personal[2]))
                    assert sum(totals) == 0
            hfile.flush(); afile.flush()
            print(f'{match}: {totals[0]:+d} chips / {hands} hands', flush=True)
    finally:
        hfile.close(); afile.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--hands', type=int, default=1200)
    p.add_argument('--seed', type=int, default=30000000)
    a = p.parse_args()
    evaluate(a.run, a.out or a.run/'detail', a.hands, a.seed)
