"""Per-hand normalized rewards, independent of the learning algorithm.

A/B: each seat's chip delta / its initial stack.
C/D: total team chip delta / the team's initial stack.
Optional one-time bankruptcy penalty, averaged across seats for team rewards.
No separate victory bonus.
"""
from math import isfinite
from tournament_observation import MODES


def hand_rewards(result, mode, initial, teams, bankruptcy_penalty=0.0):
    if mode not in MODES:
        raise ValueError('Unknown mode')
    if not isfinite(bankruptcy_penalty) or bankruptcy_penalty < 0:
        raise ValueError('Bankruptcy penalty must be finite and nonnegative')
    delta = result['individual_rewards']
    # Engine records only seats transitioning from positive stack to zero.
    # Keep the legacy zero-penalty path compatible with existing reward tests.
    eliminated = set(result['eliminated']) if bankruptcy_penalty else set()
    if mode in ('A','B'):
        return tuple(d/s - bankruptcy_penalty*(p in eliminated)
                     for p,(d,s) in enumerate(zip(delta,initial)))
    return tuple(sum(delta[q] for q in range(6) if teams[q]==teams[p]) /
                 sum(initial[q] for q in range(6) if teams[q]==teams[p])
                 - bankruptcy_penalty*sum(q in eliminated and teams[q]==teams[p]
                                          for q in range(6))/teams.count(teams[p])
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
