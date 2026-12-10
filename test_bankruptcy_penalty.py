"""Regression tests for optional one-time elimination cost."""
import unittest
import torch
from tournament_rewards import hand_rewards
from tournament_models import TeamModel
from train_nashpg import play, frozen, update

INITIAL=(1000,)*6
TEAMS=(0,1,0,1,0,1)


class BankruptcyPenaltyTests(unittest.TestCase):
    def test_personal_and_team_rewards(self):
        result=dict(individual_rewards=(-1000,1500,-500,0,0,0),eliminated=(0,))
        for mode in 'AB':
            old=hand_rewards(result,mode,INITIAL,TEAMS)
            new=hand_rewards(result,mode,INITIAL,TEAMS,.5)
            self.assertEqual(new,(-1.5,1.5,-.5,0,0,0))
            self.assertEqual(old,hand_rewards(result,mode,INITIAL,TEAMS,0))
        for mode in 'CD':
            new=hand_rewards(result,mode,INITIAL,TEAMS,.5)
            for p,v in enumerate(new):
                self.assertAlmostEqual(v,-.5-.5/3 if p%2==0 else .5)
        result['individual_rewards']=(-1000,2000,-1000,0,0,0)
        result['eliminated']=(0,2)
        self.assertAlmostEqual(hand_rewards(result,'D',INITIAL,TEAMS,.5)[0],-1.0)

    def test_no_repeat_penalty(self):
        result=dict(individual_rewards=(0,0,-10,10,0,0),eliminated=())
        for mode in 'ABCD':
            self.assertEqual(hand_rewards(result,mode,INITIAL,TEAMS,.5),
                             hand_rewards(result,mode,INITIAL,TEAMS))

    def test_invalid_penalty(self):
        for x in (-.5,float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                hand_rewards(dict(individual_rewards=(0,)*6),'A',INITIAL,TEAMS,x)

    def test_rollout_changes_returns_not_game(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        for mode in 'ABCD':
            model=TeamModel(mode)
            opponent=frozen(model)
            found=False
            for seed in range(42,52):
                old,stats,m=play(model,opponent,seed,max_hands=1,gamma=1.0)
                new,stats2,m2=play(model,opponent,seed,max_hands=1,gamma=1.0,
                                  bankruptcy_penalty=.5)
                self.assertEqual(stats,stats2)
                self.assertEqual(m.hand_log,m2.hand_log)
                self.assertEqual(m.action_log,m2.action_log)
                self.assertEqual(len(old),len(new))
                eliminated=set(m.last_result['eliminated'])
                for x,y in zip(old,new):
                    self.assertEqual(x[:4],y[:4])
                    expected=(.5*(2*x[0].local_index in eliminated) if mode in 'AB'
                              else .5*len(eliminated & {0,2,4})/3)
                    self.assertAlmostEqual(x[4]-y[4],expected)
                    found=found or expected>0
                if found:
                    break
            self.assertTrue(found,mode)
            optimizer=torch.optim.Adam(model.parameters(),lr=.0003)
            result=update(model,frozen(model),optimizer,new,epochs=1)
            self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in result.values()))


if __name__=='__main__':
    unittest.main()
