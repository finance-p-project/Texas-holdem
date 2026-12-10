"""Trusted feature adapter. Never give a policy the environment or deck.

All vectors are ordered from the acting team's perspective; team seats are
sorted by physical seat ID, including eliminated seats. A/B/C/D use the same
local feature width. Only B and D receive teammate cards.
"""
from dataclasses import dataclass
from math import log1p
from typing import Optional
from poker_env import DECK

MODES = ('A', 'B', 'C', 'D')
ACTION_NAMES = ('fold', 'check_call', 'min_raise', 'third_pot_raise',
                'half_pot_raise', 'pot_raise', 'all_in')
ACTION_DIM = len(ACTION_NAMES)
PUBLIC_DIM = 4 + 52 + 6*16 + 9
LOCAL_DIM = PUBLIC_DIM + 52 + 104
CENTRAL_DIM = PUBLIC_DIM + 156
SIGNAL_DIM = 8
CARD_INDEX = {c:i for i,c in enumerate(DECK)}
STREETS = ('preflop', 'flop', 'turn', 'river')


def _cards(cards):
    out = [0.0]*52
    for c in cards:
        out[CARD_INDEX[c]] = 1.0
    return tuple(out)


def _bb(x, bb):
    # Log scaling keeps very large stack/BB ratios numerically manageable.
    return log1p(x/bb)/10.0


def action_candidates(obs):
    """Fixed seven output slots, with None for unavailable or duplicate moves.

    Raises are raise-to amounts. Fractional pot raises use pot AFTER calling,
    rounded down to integer chips and clipped to the legal interval.
    Reserve the all-in slot for the maximum raise, even if sizes coincide.
    An all-in call remains check_call, not a second copy of the same action.
    """
    legal = obs['legal_actions']
    actions = [None]*ACTION_DIM
    if 'fold' in legal:
        actions[0] = ('fold', None)
    if 'check' in legal:
        actions[1] = ('check', None)
    elif 'call' in legal:
        actions[1] = ('call', None)
    if 'raise' in legal:
        lo, hi = legal['raise']
        p = obs['player']
        due = legal.get('call', 0)
        target = obs['street_bets'][p] + due
        pot_after_call = obs['pot'] + due
        actions[6] = ('raise', hi)
        used = {hi}
        for i, amount in enumerate((lo, target+pot_after_call//3,
                                     target+pot_after_call//2, target+pot_after_call), 2):
            amount = max(lo, min(hi, amount))
            if amount not in used:
                actions[i] = ('raise', amount)
                used.add(amount)
    if not any(a is not None for a in actions):
        raise ValueError('No legal action for actor')
    return tuple(actions)


@dataclass(frozen=True)
class PolicyInput:
    mode: str
    local_index: int
    local: tuple
    central: tuple
    actions: tuple

    @property
    def mask(self):
        return tuple(a is not None for a in self.actions)


def encode(match, mode):
    """Called by trusted runner at an action boundary, not by the policy.

    Public vector: street(4), board(52), 16 values per seat(96), table(9).
    Seat: 3 chip fractions, 3 log BB ratios, folded/alive/actor/button/SB/BB,
    and counts of fold/check/call/raise in this hand (log scaled).
    Table: pot, blinds, call, legal raise bounds, hand index.
    Local adds own cards and two teammate card slots. Central adds three
    teammate slots only for D. Folded teammates retain this hand's cards;
    eliminated seats have empty slots. Opponent cards are never read here.
    """
    if mode not in MODES:
        raise ValueError('Unknown mode')
    obs = match.observation()
    if obs is None:
        raise RuntimeError('Encoding requires an active decision')
    p = obs['player']
    teams = obs['teams']
    own = [q for q in range(6) if teams[q] == teams[p]]
    other = [q for q in range(6) if teams[q] != teams[p]]
    bb = obs['big_blind']
    total = sum(match.initial)
    counts = [[0]*4 for _ in range(6)]
    for _, q, action, _ in obs['history']:
        if action in ('fold','check','call','raise'):
            counts[q][('fold','check','call','raise').index(action)] += 1
    public = [float(obs['street']==s) for s in STREETS] + list(_cards(obs['board']))
    for q in own + other:
        chips = [obs[k][q] for k in ('stacks','street_bets','contributed')]
        public.extend(x/total for x in chips)
        public.extend(_bb(x,bb) for x in chips)
        public.extend(float(x) for x in (
            obs['folded'][q], obs['alive_at_hand_start'][q], q==p,
            q==obs['dealer'], q==obs['small_blind_seat'], q==obs['big_blind_seat']))
        public.extend(log1p(x)/5.0 for x in counts[q])
    due = obs['legal_actions'].get('call',0)
    lo, hi = obs['legal_actions'].get('raise',(0,0))
    public.extend((obs['pot']/total, _bb(obs['pot'],bb),
                   obs['small_blind']/total, bb/total, due/total, _bb(due,bb),
                   lo/total, hi/total, log1p(obs['hand_number'])/10.0))
    own_cards = _cards(obs['hole_cards'])
    shared = mode in ('B','D')
    # Access same-team cards exclusively and only when sharing is permitted.
    teammate_cards = tuple(v for q in own if q!=p
                           for v in (_cards(match.hand._hole[q]) if shared else (0.0,)*52))
    central_cards = tuple(v for q in own
                          for v in (_cards(match.hand._hole[q]) if mode=='D' else (0.0,)*52))
    local = tuple(public) + own_cards + teammate_cards
    central = tuple(public) + central_cards
    assert len(local)==LOCAL_DIM and len(central)==CENTRAL_DIM
    return PolicyInput(mode,own.index(p),local,central,action_candidates(obs))
