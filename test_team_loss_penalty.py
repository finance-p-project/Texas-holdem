"""Regression tests for optional terminal team-loss penalty."""
import unittest
import torch
from tournament_rewards import hand_rewards
from tournament_models import TeamModel
from train_nashpg import play, frozen

INITIAL=(1000,)*6
TEAMS=(0,1,0,1,0,1)


class TeamLossPenaltyTests(unittest.TestCase):
    def test_only_terminal_defeat(self):
        result=dict(individual_rewards=(-1000,1000,0,0,0,0),
                    eliminated=(0,),terminated=False,truncated=False,winner=None)
        for mode in 'ABCD':
            base=hand_rewards(result,mode,INITIAL,TEAMS)
            self.assertEqual(hand_rewards(result,mode,INITIAL,TEAMS,.5),base)
            result.update(truncated=True)
            self.assertEqual(hand_rewards(result,mode,INITIAL,TEAMS,.5),base)
            result.update(terminated=True,truncated=False,winner=1)
            new=hand_rewards(result,mode,INITIAL,TEAMS,.5)
            for p in range(6):
                self.assertAlmostEqual(new[p],base[p]-(.5 if TEAMS[p]==0 else 0))
            result.update(winner=0)
            new=hand_rewards(result,mode,INITIAL,TEAMS,.5)
            for p in range(6):
                self.assertAlmostEqual(new[p],base[p]-(.5 if TEAMS[p]==1 else 0))
            result.update(terminated=False,winner=None)

    def test_invalid_penalty(self):
        for x in (-.5,float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                hand_rewards(dict(individual_rewards=(0,)*6),'A',INITIAL,TEAMS,x)

    def test_rollout_penalty_reaches_all_losing_agents(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        for mode in 'ABCD':
            model=TeamModel(mode)
            opponent=frozen(model)
            found=False
            for seed in range(42,72):
                old,stats,m=play(model,opponent,seed,max_hands=30,gamma=1.0)
                new,stats2,m2=play(model,opponent,seed,max_hands=30,gamma=1.0,
                                  team_loss_penalty=.5)
                self.assertEqual(stats,stats2)
                self.assertEqual(m.hand_log,m2.hand_log)
                self.assertEqual(m.action_log,m2.action_log)
                self.assertEqual(len(old),len(new))
                for x,y in zip(old,new):
                    self.assertEqual(x[:4],y[:4])
                    self.assertAlmostEqual(x[4]-y[4],.5*stats['loss'])
                if stats['loss']:
                    found=True
                    break
            self.assertTrue(found,mode)


if __name__=='__main__':
    unittest.main()
