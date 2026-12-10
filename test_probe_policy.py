import unittest
from probe_policy import scenario, probabilities, HANDS
from tournament_models import TeamModel
from tournament_observation import encode


class TestPolicyProbe(unittest.TestCase):
    def test_controlled_state(self):
        for seat in range(6):
            for stack in (5,50,100):
                for facing in ('unopened','shove'):
                    states=[scenario(seat,stack,facing,k,123) for k in HANDS]
                    first=states[0]
                    for m in states[1:]:
                        self.assertEqual(m.hand.public_observation(),first.hand.public_observation())
                        for p in range(6):
                            if p!=seat:
                                self.assertEqual(m.hand._hole[p],first.hand._hole[p])
                        self.assertEqual(len(set(c for h in m.hand._hole for c in h)),12)
                    self.assertEqual(first.observation()['stacks'][seat],stack*10)
                    for mode in 'ABCD':
                        a=encode(first,mode)
                        b=encode(states[-1],mode)
                        self.assertEqual(a.actions,b.actions)
                        self.assertNotEqual(a.local,b.local)

    def test_initial_policy(self):
        for mode in 'ABCD':
            model=TeamModel(mode).eval()
            m=scenario(3,100,'unopened','AA',123)
            p=probabilities(model,m)
            self.assertAlmostEqual(sum(p.values()),1,places=6)
            self.assertAlmostEqual(p['allin_raise'],p['fold'],places=6)
            m=scenario(3,50,'shove','72o',123)
            p=probabilities(model,m)
            self.assertAlmostEqual(p['fold'],.5,places=6)
            self.assertAlmostEqual(p['allin_call'],.5,places=6)


if __name__=='__main__':
    unittest.main()
