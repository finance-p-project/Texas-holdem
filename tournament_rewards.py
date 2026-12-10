"""Per-hand normalized rewards, independent of the learning algorithm.

A/B: each seat's chip delta / its initial stack.
C/D: total team chip delta / the team's initial stack.
Optional one-time terminal team-loss penalty; no individual bankruptcy penalty.
"""
from math import isfinite
from tournament_observation import MODES


def hand_rewards(result, mode, initial, teams, team_loss_penalty=0.0):
    if mode not in MODES:
        raise ValueError('Unknown mode')
    if not isfinite(team_loss_penalty) or team_loss_penalty < 0:
        raise ValueError('Team-loss penalty must be finite and nonnegative')
    delta = result['individual_rewards']
    if mode in ('A','B'):
        base = tuple(d/s for d,s in zip(delta,initial))
    else:
        base = tuple(sum(delta[q] for q in range(6) if teams[q]==teams[p]) /
                     sum(initial[q] for q in range(6) if teams[q]==teams[p])
                     for p in range(6))
    # Only a genuine terminal team defeat, never truncation or personal bust.
    # Include already eliminated teammates in the terminal reward vector.
    if team_loss_penalty and result['terminated'] and not result['truncated']:
        winner = result['winner']
        if winner not in (0,1):
            raise ValueError('Terminal match must have a valid winner')
        return tuple(r-team_loss_penalty*(t!=winner) for r,t in zip(base,teams))
    return base


def discounted_returns(rewards, gamma=0.99, bootstrap=0.0):
    """Hand-clock returns, including hands with no action by this seat.

    For C/D, retain subsequent team rewards even after a seat is eliminated.
    For A/B, eliminated seats receive zero subsequent chip deltas, but may
    receive the optional terminal team-loss penalty.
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
