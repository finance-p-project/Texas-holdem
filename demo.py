from random import Random
from poker_env import PokerEnv


def main():
    env=PokerEnv(); rng=Random(2026)
    totals=[0,0]
    for hand in range(100):
        obs=env.reset(seed=hand,dealer=hand%6)
        while obs is not None:
            legal=obs['legal_actions']; action=rng.choice(list(legal))
            amount=rng.randint(*legal[action]) if action=='raise' else None
            obs=env.step(action,amount)
        result=env.result()
        for t,r in enumerate(result['team_rewards']): totals[t]+=r
        if hand==0:
            print('Hand 1:')
            for event in env.history: print(event)
            print(result)
    print('100 hands, team net chips:',totals)

if __name__=='__main__': main()
