"""Tournament boundary, chip conservation, elimination and heads-up regressions."""
import json
import tempfile
import unittest
from pathlib import Path
from random import Random
from poker_env import DECK
from tournament_env import TeamTournament, TournamentHand


def rigged_deck():
    # Button 0, deal order 1,2,3,4,5,0; seat 0 AA beats all other pairs.
    prefix = ['Kc','Qc','Jc','Tc','9c','Ac','Kd','Qd','Jd','Td','9d','Ad',
              '2c','2d','3h','7s','3c','8h','4c','4s']
    return prefix + [c for c in DECK if c not in prefix]


def passive(match):
    while match.observation() is not None:
        legal = match.observation()['legal_actions']
        match.step('check' if 'check' in legal else 'call')


class TournamentTests(unittest.TestCase):
    def test_elimination_and_chip_carryover(self):
        m = TeamTournament(starting_stack=(100,5,100,100,100,100))
        m.start_hand(deck=rigged_deck())
        passive(m)
        self.assertFalse(m.done)
        self.assertEqual(m.last_result['eliminated'], (1,))
        self.assertEqual(m.stacks[1], 0)
        self.assertEqual(sum(m.stacks), 505)
        self.assertEqual(m.stacks[0], 145)
        carried = tuple(m.stacks)
        with self.assertRaises(RuntimeError):
            m.reset()
        m.start_hand()
        self.assertEqual(m.hand.initial, carried)
        self.assertEqual(m.hand.dealer, 2)
        self.assertEqual(m.hand._hole[1], [])
        self.assertNotIn(1, m.hand._live())
        self.assertFalse(m.observation()['alive_at_hand_start'][1])
        passive(m)
        self.assertEqual(sum(m.stacks), 505)
        self.assertEqual(m.stacks[1], 0)

    def test_terminal_and_reset(self):
        m = TeamTournament()
        m.start_hand(deck=rigged_deck())
        m.step('raise', 1000)
        passive(m)
        self.assertTrue(m.terminated)
        self.assertFalse(m.truncated)
        self.assertEqual(m.winner, 0)
        self.assertEqual(m.stacks, [6000,0,0,0,0,0])
        self.assertEqual(len(m.eliminations), 5)
        self.assertTrue(all(a['all_in'] for a in m.action_log))
        with self.assertRaises(RuntimeError):
            m.start_hand()
        m.reset(seed=1)
        self.assertEqual(m.stacks, [1000]*6)
        self.assertFalse(m.done)
        self.assertEqual(m.hand_number, 0)
        self.assertEqual(m.action_log, [])

    def test_heads_up_blinds_and_order(self):
        h = TournamentHand([100,0,0,100,0,0])
        h.reset(seed=1, dealer=0)
        self.assertEqual((h.sb_seat,h.bb_seat,h.actor), (0,3,0))
        h.step('call')
        self.assertEqual(h.actor, 3)
        h.step('check')
        self.assertEqual(h.street, 1)
        self.assertEqual(h.actor, 3)
        while not h.done:
            h.step('check' if 'check' in h.legal_actions() else 'call')
        self.assertEqual(sum(h.stacks), 200)

    def test_short_blind_and_uncalled_refund(self):
        h = TournamentHand([4,16,0,0,0,0])
        h.reset(seed=7, dealer=0)
        self.assertTrue(h.done)
        self.assertEqual(sum(h.stacks), 20)
        self.assertGreaterEqual(h.stacks[1], 12)
        self.assertEqual(sum(p['amount'] for p in h.pots if p['refund']), 6)

    def test_truncation_is_not_victory(self):
        m = TeamTournament(max_hands=1)
        m.start_hand(deck=rigged_deck())
        passive(m)
        self.assertTrue(m.truncated)
        self.assertFalse(m.terminated)
        self.assertIsNone(m.winner)
        m.reset()
        self.assertFalse(m.done)

    def test_random_matches_conserve_chips(self):
        for seed in range(8):
            m = TeamTournament(seed=seed, max_hands=30)
            rng = Random(seed+100)
            while not m.done:
                m.start_hand()
                while m.observation() is not None:
                    o = m.observation()
                    a = rng.choice(list(o['legal_actions']))
                    amount = None
                    if a == 'raise':
                        lo, hi = o['legal_actions'][a]
                        amount = rng.randint(lo, hi)
                    m.step(a, amount)
                self.assertEqual(sum(m.stacks), 6000)
                self.assertGreaterEqual(min(m.stacks), 0)
                self.assertTrue(all(m.stacks[p] == 0 for p in range(6)
                                    if m.last_result['starting_stacks'][p] == 0))
            self.assertTrue(m.terminated or m.truncated)

    def test_log_and_illegal_action(self):
        m = TeamTournament(max_hands=1)
        m.start_hand()
        with self.assertRaises(ValueError):
            m.step('bogus')
        self.assertEqual(m.action_log, [])
        passive(m)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'match.json'
            m.save_log(path)
            d = json.loads(path.read_text(encoding='utf8'))
            self.assertEqual(d['big_blind'], 10)
            self.assertEqual(d['hands'][0]['final_stacks'], m.stacks)
            self.assertEqual(len(d['actions']), len(m.action_log))
            self.assertNotIn('hole_cards', d['actions'][0])
            with self.assertRaises(FileExistsError):
                m.save_log(path)


if __name__ == '__main__':
    unittest.main()
