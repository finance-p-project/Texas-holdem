"""Regression tests for four neural team configurations (virtual chips only)."""
import unittest
import torch
from poker_env import PokerEnv
from train_four import Team, inputs, MODES, PUBLIC, CARD, frozen, play


class FourModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.env = PokerEnv()
        self.env.reset(seed=9)

    def test_information_boundaries(self):
        e = self.env
        p = e.actor
        own_team = e.teams[p]
        mates = [q for q in range(6) if q != p and e.teams[q] == own_team]
        rival = next(q for q in range(6) if e.teams[q] != own_team)
        before = {share: inputs(e, share)[:2] for share in (False, True)}
        self.assertEqual(int(before[False][0][PUBLIC:PUBLIC+CARD].sum()), 2)
        self.assertEqual(int(before[False][0][PUBLIC+CARD:].sum()), 0)
        self.assertEqual(int(before[False][1][PUBLIC:].sum()), 0)
        self.assertEqual(int(before[True][0][PUBLIC:].sum()), 6)
        self.assertEqual(int(before[True][1][PUBLIC:].sum()), 6)
        # Swap a hidden opponent card with a future card; observation is invariant.
        e._hole[rival][0], e._deck[0] = e._deck[0], e._hole[rival][0]
        for share in (False, True):
            for x, y in zip(before[share], inputs(e, share)[:2]):
                self.assertTrue(torch.equal(x, y))
        # Swap a teammate card with a hidden future card. Only shared views change.
        q = mates[0]
        e._hole[q][0], e._deck[1] = e._deck[1], e._hole[q][0]
        for x, y in zip(before[False], inputs(e, False)[:2]):
            self.assertTrue(torch.equal(x, y))
        for x, y in zip(before[True], inputs(e, True)[:2]):
            self.assertFalse(torch.equal(x, y))

    def test_architectures_and_action_masks(self):
        for mode, (central, share) in MODES.items():
            with self.subTest(mode=mode):
                team = Team(mode)
                self.assertEqual(len(team.locals), 3)
                self.assertEqual(team.central is not None, central)
                self.assertEqual(team.share, share)
                local, pub, options = inputs(self.env, share)
                d = team.distribution(0, local, pub, options)
                self.assertAlmostEqual(float(d.probs.detach().sum()), 1.0, places=6)
                for prob, opt in zip(d.probs.detach(), options):
                    if opt is None:
                        self.assertEqual(float(prob), 0.0)
                    else:
                        self.assertGreater(float(prob), 0.0)
                # Test a state where a raise is forbidden, rather than relying
                # on the initial preflop mask alone.
                check_only = [('check', None), None, None, None, None]
                d = team.distribution(0, local, pub, check_only)
                self.assertEqual(d.probs.tolist(), [1., 0., 0., 0., 0.])

    def test_training_gradients_and_frozen_opponent(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                team = Team(mode)
                opponent = frozen(Team('A'))
                saved = [p.detach().clone() for p in opponent.parameters()]
                before = [p.detach().clone() for p in team.parameters()]
                opt = torch.optim.Adam(team.parameters(), lr=.001)
                losses = []
                for i in range(8):
                    score, loss = play(team, opponent, i//2+21, i//2, i%2, True)
                    if loss is not None:
                        losses.append(loss)
                loss = torch.stack(losses).sum()/8
                self.assertTrue(torch.isfinite(loss))
                opt.zero_grad(); loss.backward()
                if team.central is not None:
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0
                                        for p in team.central.parameters()))
                opt.step()
                self.assertTrue(any(not torch.equal(p, q) for p, q in zip(team.parameters(), before)))
                self.assertTrue(all(torch.equal(p, q) and p.grad is None
                                    for p, q in zip(opponent.parameters(), saved)))
                reloaded = Team(mode)
                reloaded.load_state_dict(team.state_dict())
                self.assertTrue(all(torch.equal(p, q) for p, q in zip(team.parameters(), reloaded.parameters())))


if __name__ == '__main__':
    unittest.main()
