import unittest
from random import Random
from poker_env import PokerEnv, DECK, hand_rank


def deck_for(holes,board):
    # dealer 0: deal clockwise from seat 1; insert three burn cards.
    used=set(sum((list(h) for h in holes),[])+list(board))
    rest=[c for c in DECK if c not in used]
    front=[holes[p][i] for i in range(2) for p in (1,2,3,4,5,0)]
    front += [rest.pop(0),*board[:3],rest.pop(0),board[3],rest.pop(0),board[4]]
    return front+rest


class TestPoker(unittest.TestCase):
    def test_ranks(self):
        examples=['As Ks Qs Js Ts','Ac Ad Ah As 2d','Ac Ad Ah Kc Kd','As Js 9s 5s 2s','As 2c 3d 4h 5s','Ac Ad Ah 2s 3c','Ac Ad Kc Kd 2s','Ac Ad Kc Qd 2s','Ac Kd Qh 9s 2c']
        r=[hand_rank(s.split()) for s in examples]
        self.assertEqual(r,sorted(r,reverse=True))
        self.assertEqual(hand_rank('As 2c 3d 4h 5s'.split()),(4,5))
        self.assertGreater(hand_rank('Ac Ad Kc Qd 2s'.split()),hand_rank('Ac Ad Jc Qd 2s'.split()))
    def test_blinds_and_order(self):
        e=PokerEnv(); o=e.reset(dealer=0); self.assertEqual(o['actor'],3)
        self.assertEqual(o['stacks'],(1000,995,990,1000,1000,1000))
        for p in [3,4,5,0,1]:
            self.assertEqual(e.actor,p); e.step('call')
        self.assertEqual(e.actor,2);e.step('check')
        self.assertEqual((e.street,e.actor,len(e.board)),(1,1,3))
        while not e.done: e.step('check')
        self.assertEqual(len(e.board),5)
        self.assertEqual(sum(e.result()['individual_rewards']),0)
    def test_fold_win(self):
        e=PokerEnv();e.reset()
        for _ in range(4):e.step('fold')
        e.step('fold'); self.assertTrue(e.done)
        self.assertEqual(e.result()['individual_rewards'],(0,-5,5,0,0,0))
        self.assertEqual(e.result()['revealed_cards'],{})
    def test_side_pots(self):
        holes=[('2c','3c'),('4c','5c'),('6c','7c'),('As','Ad'),('Ks','Kd'),('Qs','Qd')]
        board=['8h','9d','Jh','4s','2d']
        e=PokerEnv(starting_stack=(1000,1000,1000,100,300,500));e.reset(deck=deck_for(holes,board))
        e.step('raise',100);e.step('raise',300);e.step('raise',500)
        for _ in range(3):e.step('fold')
        self.assertTrue(e.done);r=e.result()
        self.assertEqual(r['final_stacks'][3:],(315,400,200))
        self.assertEqual(sum(r['team_rewards']),0)
    def test_tie_odd_chip(self):
        # Royal flush on board, 3 live players; one folded small blind gives odd chip.
        holes=[('2c','3c'),('4c','5c'),('6c','7c'),('8c','9c'),('Tc','Jc'),('Qc','Kc')]
        board=['As','Ks','Qs','Js','Ts']
        e=PokerEnv();e.reset(deck=deck_for(holes,board))
        e.step('call');e.step('call');e.step('fold');e.step('fold');e.step('fold');e.step('check')
        while not e.done:e.step('check')
        self.assertEqual(e.result()['final_stacks'],(1000,995,1002,1002,1001,1000))
    def test_no_future_information(self):
        e=PokerEnv();a=e.reset(seed=4);public=e.public_observation()
        self.assertNotIn('hole_cards',public);self.assertNotIn('seed',public);self.assertNotIn('deck',public)
        self.assertEqual(a['board'],());self.assertEqual(len(a['hole_cards']),2)
        old=a['stacks'];e.step('call');self.assertEqual(a['stacks'],old)
    def test_illegal_raise(self):
        e=PokerEnv();e.reset(); before=e.public_observation()
        with self.assertRaises(ValueError):e.step('raise',19)
        self.assertEqual(before,e.public_observation())
    def test_short_all_in_does_not_reopen(self):
        e=PokerEnv(starting_stack=(1000,1000,1000,1000,25,1000));e.reset()
        e.step('raise',20);e.step('raise',25)
        for _ in range(4):e.step('call')
        self.assertEqual(e.actor,3);self.assertNotIn('raise',e.legal_actions())
        e.step('call');self.assertEqual(e.street,1)
    def test_cumulative_short_all_ins_reopen(self):
        e=PokerEnv(starting_stack=(1000,1000,1000,1000,25,30));e.reset()
        e.step('raise',20);e.step('raise',25);e.step('raise',30)
        for _ in range(3):e.step('call')
        self.assertEqual(e.actor,3);self.assertEqual(e.legal_actions()['raise'][0],40)
    def test_short_opening_bet(self):
        e=PokerEnv(starting_stack=(1000,15,1000,1000,1000,1000));e.reset()
        while e.street==0:e.step('call' if 'call' in e.legal_actions() else 'check')
        e.step('raise',5);self.assertEqual(e.legal_actions()['raise'][0],15)
    def test_repeat_seed(self):
        e=PokerEnv();a=e.reset(seed=13,dealer=5);b=e.reset(seed=13,dealer=5);self.assertEqual(a,b)
    def test_random_hands(self):
        rng=Random(123)
        for i in range(1000):
            e=PokerEnv(starting_stack=tuple(rng.randint(1,1000) for _ in range(6)))
            obs=e.reset(seed=i,dealer=i%6);steps=0
            while obs is not None:
                self.assertEqual(sum(obs['stacks'])+obs['pot'],sum(e.initial))
                legal=obs['legal_actions'];a=rng.choice(list(legal))
                obs=e.step(a,rng.randint(*legal[a]) if a=='raise' else None)
                steps+=1;self.assertLess(steps,6001)
            r=e.result();self.assertEqual(sum(r['final_stacks']),sum(e.initial));self.assertEqual(sum(r['team_rewards']),0)
            self.assertTrue(all(x>=0 for x in r['final_stacks']))

if __name__=='__main__':unittest.main()
