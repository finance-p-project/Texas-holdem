"""Per-hand normalized rewards, independent of the learning algorithm.

A/B: each seat's chip delta / its initial stack.
C/D: total team chip delta / the team's initial stack.
No separate bankruptcy penalty or victory bonus.
"""
from tournament_observation import MODES


def hand_rewards(result, mode, initial, teams):
    if mode not in MODES:
        raise ValueError('Unknown mode')
    delta = result['individual_rewards']
    if mode in ('A','B'):
        return tuple(d/s for d,s in zip(delta,initial))
    return tuple(sum(delta[q] for q in range(6) if teams[q]==teams[p]) /
                 sum(initial[q] for q in range(6) if teams[q]==teams[p])
                 for p in range(6))


def discounted_returns(rewards, gamma=0.99, bootstrap=0.0):
    """Hand-clock returns, including hands with no action by this seat.

    For C/D, retain subsequent team rewards even after a seat is eliminated.
    For A/B, eliminated seats receive zero subsequent chip deltas.
    For an actual terminal match use bootstrap=0. For truncations, caller must
    explicitly decide how to estimate the continuing value; never assign a win.
    """
    if not 0 <= gamma <= 1:
        raise ValueError('gamma must be in [0,1]')
    out = []
    g = float(bootstrap)
    for r in reversed(rewards):
        g = float(r) + gamma*g
        out.append(g)
    return tuple(reversed(out))
