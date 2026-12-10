"""Regression tests for feature privacy, legal actions and neural architecture."""
import unittest
import torch
from tournament_env import TeamTournament
from tournament_observation import (
    encode, action_candidates, PUBLIC_DIM, LOCAL_DIM, CENTRAL_DIM, ACTION_DIM, MODES
)
from tournament_models import TeamModel
from tournament_rewards import hand_rewards, discounted_returns


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.match = TeamTournament(seed=42)
        self.match.start_hand()

    def test_feature_shapes_and_card_permissions(self):
        for mode in MODES:
            o = encode(self.match,mode)
            self.assertEqual(len(o.local),LOCAL_DIM)
            self.assertEqual(len(o.central),CENTRAL_DIM)
            self.assertEqual(len(o.mask),ACTION_DIM)
            self.assertEqual(sum(o.local[PUBLIC_DIM:PUBLIC_DIM+52]),2)
            self.assertEqual(sum(o.local[PUBLIC_DIM+52:]),4 if mode in ('B','D') else 0)
            self.assertEqual(sum(o.central[PUBLIC_DIM:]),6 if mode=='D' else 0)

    def test_opponent_cards_never_change_features(self):
        m = self.match
        before = {mode:encode(m,mode) for mode in MODES}
        p = m.hand.actor
        enemy = next(q for q in range(6) if m.teams[q]!=m.teams[p])
        m.hand._hole[enemy] = ['Ac','Ad']
        for mode in MODES:
            self.assertEqual(before[mode],encode(m,mode))

    def test_hidden_teammate_cards_and_eliminated_slots(self):
        m = self.match
        before = {mode:encode(m,mode) for mode in MODES}
        p = m.hand.actor
        friend = next(q for q in range(6) if m.teams[q]==m.teams[p] and q!=p)
        m.hand._hole[friend] = ['Ac','Ad'] if set(m.hand._hole[friend]) != {'Ac','Ad'} else ['2c','2d']
        for mode in ('A','C'):
            self.assertEqual(before[mode],encode(m,mode))
        for mode in ('B','D'):
            self.assertNotEqual(before[mode].local,encode(m,mode).local)
        m.hand._hole[friend] = []  # simulate empty eliminated card slot
        self.assertEqual(sum(encode(m,'D').central[PUBLIC_DIM:]),4)

    def test_action_mask_and_duplicate_raises(self):
        obs = self.match.observation()
        moves = action_candidates(obs)
        valid = [a for a in moves if a is not None]
        self.assertEqual(len(valid),len(set(valid)))
        for a,n in valid:
            self.assertIn(a,obs['legal_actions'])
            if a=='raise':
                lo,hi = obs['legal_actions'][a]
                self.assertTrue(lo<=n<=hi)
        short = dict(obs,legal_actions={'fold':None,'call':5,'raise':(15,15)})
        moves = action_candidates(short)
        self.assertEqual(moves[6],('raise',15))
        self.assertEqual(sum(a is not None for a in moves),3)

    def test_initial_policy_uniform_and_local_networks_independent(self):
        torch.manual_seed(1)
        for mode in MODES:
            model = TeamModel(mode)
            o = encode(self.match,mode)
            dist,v = model(o.local_index,*model.tensors(o))
            mask = torch.tensor(o.mask)
            self.assertTrue(torch.allclose(dist.probs[mask],
                                          torch.ones_like(dist.probs[mask])/sum(o.mask)))
            self.assertTrue(torch.all(dist.probs[~mask]==0))
            self.assertNotEqual(model.locals[0].actor.weight.data_ptr(),
                                model.locals[1].actor.weight.data_ptr())
            self.assertEqual(model.central is not None,mode in ('C','D'))
            for _ in range(5):
                a,logp,value = model.choose(o)
                self.assertTrue(o.mask[a])
                self.assertTrue(torch.isfinite(torch.tensor([logp,value])).all())

    def test_central_gradient_reaches_network(self):
        model = TeamModel('D')
        o = encode(self.match,'D')
        # Actor starts at uniform zero logits; make a nonzero actor head to test
        # differentiable signal path after the first optimizer updates.
        torch.manual_seed(17)
        torch.nn.init.normal_(model.locals[o.local_index].actor.weight,std=0.1)
        dist,value = model(o.local_index,*model.tensors(o))
        a = next(i for i,v in enumerate(o.mask) if v)
        loss = -dist.log_prob(torch.tensor(a))
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum().item()>0
                            for p in model.central.parameters()))

    def test_reward_definitions_and_return(self):
        delta=(-300,200,-200,-100,800,-400)
        result={'individual_rewards':delta}
        initial=(1000,)*6
        teams=(0,1,0,1,0,1)
        for mode in ('A','B'):
            self.assertEqual(hand_rewards(result,mode,initial,teams),
                             tuple(x/1000 for x in delta))
        for mode in ('C','D'):
            self.assertEqual(hand_rewards(result,mode,initial,teams),
                             (0.1,-0.1,0.1,-0.1,0.1,-0.1))
        self.assertEqual(discounted_returns([1,0,-2],0.5),(0.5,-1.0,-2.0))
        self.assertEqual(discounted_returns([1,0],0.5,bootstrap=4),(2.0,2.0))


if __name__=='__main__':
    unittest.main()
