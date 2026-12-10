"""Regression tests for objective-aligned optional penalties."""
import unittest
import torch
from tournament_rewards import hand_rewards
from tournament_models import TeamModel
from train_nashpg import play, frozen

INITIAL=(1000,)*6
TEAMS=(0,1,0,1,0,1)


class ObjectivePenaltyTests(unittest.TestCase):
    def test_penalty_events(self):
        cases=[
            (dict(individual_rewards=(-1000,1000,0,0,0,0),eliminated=(0,),
                  terminated=False,truncated=False,winner=None),
             {0},set()),
            (dict(individual_rewards=(0,10,-10,0,0,0),eliminated=(),
                  terminated=False,truncated=False,winner=None),
             set(),set()),
            (dict(individual_rewards=(0,1000,-1000,0,0,0),eliminated=(2,),
                  terminated=True,truncated=False,winner=1),
             {2},{0,2,4}),
            (dict(individual_rewards=(0,-1000,1000,0,0,0),eliminated=(1,),
                  terminated=True,truncated=False,winner=0),
             {1},{1,3,5}),
            (dict(individual_rewards=(0,1000,-1000,0,0,0),eliminated=(2,),
                  terminated=False,truncated=True,winner=None),
             {2},set())]
        for result,individual,team in cases:
            for mode in 'ABCD':
                base=hand_rewards(result,mode,INITIAL,TEAMS)
                self.assertEqual(base,hand_rewards(result,mode,INITIAL,TEAMS,0))
                actual=hand_rewards(result,mode,INITIAL,TEAMS,.5)
                affected=individual if mode in 'AB' else team
                for p in range(6):
                    self.assertAlmostEqual(base[p]-actual[p],.5*(p in affected))

    def test_invalid_penalty(self):
        for x in (-.5,float('nan'),float('inf')):
            for mode in 'ABCD':
                with self.assertRaises(ValueError):
                    hand_rewards(dict(individual_rewards=(0,)*6),mode,INITIAL,TEAMS,x)

    def test_rollout_returns_and_game_unchanged(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        for mode in 'ABCD':
            model=TeamModel(mode)
            opponent=frozen(model)
            found=False
            for seed in range(42,72):
                old,stats,m=play(model,opponent,seed,max_hands=30,gamma=1.0)
                new,stats2,m2=play(model,opponent,seed,max_hands=30,gamma=1.0,
                                  objective_penalty=.5)
                self.assertEqual(stats,stats2)
                self.assertEqual(m.hand_log,m2.hand_log)
                self.assertEqual(m.action_log,m2.action_log)
                self.assertEqual(len(old),len(new))
                for x,y in zip(old,new):
                    self.assertEqual(x[:4],y[:4])
                    if mode in 'AB':
                        seat=2*x[0].local_index
                        expected=.5*(m.stacks[seat]==0)
                    else:
                        expected=.5*stats['loss']
                    self.assertAlmostEqual(x[4]-y[4],expected)
                    found=found or expected>0
                if found:
                    break
            self.assertTrue(found,mode)


if __name__=='__main__':
    unittest.main()
