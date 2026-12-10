"""Per-hand normalized rewards, independent of the learning algorithm.

A/B: each seat's chip delta / its initial stack.
C/D: total team chip delta / the team's initial stack.
Optional objective-aligned penalty: personal bankruptcy for A/B,
terminal team defeat for C/D. No additional victory bonus.
"""
from math import isfinite
from tournament_observation import MODES


def hand_rewards(result, mode, initial, teams, objective_penalty=0.0):
    if mode not in MODES:
        raise ValueError('Unknown mode')
    if not isfinite(objective_penalty) or objective_penalty < 0:
        raise ValueError('Objective penalty must be finite and nonnegative')
    delta = result['individual_rewards']
    if mode in ('A','B'):
        # Newly eliminated seats only, never repeated on later hands.
        eliminated = set(result['eliminated']) if objective_penalty else set()
        return tuple(d/s - objective_penalty*(p in eliminated)
                     for p,(d,s) in enumerate(zip(delta,initial)))
    base = tuple(sum(delta[q] for q in range(6) if teams[q]==teams[p]) /
                 sum(initial[q] for q in range(6) if teams[q]==teams[p])
                 for p in range(6))
    # Shared team defeat cost, including already eliminated teammates.
    # Administrative truncation never counts as a team defeat.
    if objective_penalty and result['terminated'] and not result['truncated']:
        winner = result['winner']
        if winner not in (0,1):
            raise ValueError('Terminal match must have a valid winner')
        return tuple(r-objective_penalty*(t!=winner) for r,t in zip(base,teams))
    return base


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
