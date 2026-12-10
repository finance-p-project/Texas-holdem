import unittest
import torch
from train_nashpg import frozen, policy_kl, play, update, summarize
from tournament_models import TeamModel
from tournament_observation import encode
from tournament_env import TeamTournament


class NashTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_masked_kl(self):
        m=TeamTournament(seed=3)
        m.start_hand()
        model=TeamModel('D')
        anchor=frozen(model)
        o=encode(m,'D')
        x,c,mask=model.tensors(o)
        d,_=model(o.local_index,x,c,mask)
        with torch.no_grad():
            r,_=anchor(o.local_index,x,c,mask)
        self.assertAlmostEqual(float(policy_kl(d,r,mask)),0.0,places=6)
        with torch.no_grad():
            model.locals[o.local_index].actor.bias[1]+=2
        d,_=model(o.local_index,x,c,mask)
        kl=policy_kl(d,r,mask)
        self.assertGreater(float(kl),0)
        kl.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all()
                            for p in model.parameters()))

    def test_real_rollout_and_update_all_modes(self):
        for mode in 'ABCD':
            model=TeamModel(mode)
            opponent=frozen(model)
            anchor=frozen(model)
            initial={k:v.clone() for k,v in model.state_dict().items()}
            samples,stats,m=play(model,opponent,42,max_hands=8)
            self.assertTrue(samples)
            self.assertEqual(sum(m.stacks),6000)
            self.assertEqual(stats['win']+stats['loss']+stats['truncated'],1)
            self.assertTrue(all(o.mode==mode for o,*_ in samples))
            optimizer=torch.optim.Adam(model.parameters(),lr=.0003)
            result=update(model,anchor,optimizer,samples,epochs=2,minibatch=64)
            self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in result.values()))
            self.assertIn('total_loss',result)
            self.assertFalse(set(summarize([stats])) & set(result))
            merged = dict(**summarize([stats]), **result)
            self.assertIn('loss',merged)
            self.assertIn('total_loss',merged)
            self.assertTrue(any(not torch.equal(v,initial[k])
                                for k,v in model.state_dict().items()))
            for copy in (anchor,opponent):
                self.assertTrue(all(torch.equal(v,initial[k])
                                    for k,v in copy.state_dict().items()))
                self.assertTrue(all(p.grad is None for p in copy.parameters()))

    def test_evaluation_does_not_collect(self):
        a=TeamModel('A')
        d=TeamModel('D')
        samples,stats,m=play(a,d,11,side=1,max_hands=5,collect=False)
        self.assertEqual(samples,[])
        self.assertAlmostEqual(sum(summarize([stats])[k]
                                   for k in ('win','loss','truncated')),1)
        self.assertTrue(m.done)


if __name__=='__main__':
    unittest.main()
