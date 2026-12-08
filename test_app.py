import json
import threading
import unittest
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
from app import Game, make_handler, bot_action


class PlayableTests(unittest.TestCase):
    def test_multiple_hands_and_private_cards(self):
        game = Game(seed=123)
        for hand in range(1,101):
            self.assertEqual(game.hand,hand)
            while not game.env.done:
                s=game.state()
                self.assertEqual(game.env.actor,0)
                self.assertEqual(len(s['seats'][0]['cards']),2)
                self.assertTrue(all(not p['cards'] for p in s['seats'][1:]))
                self.assertEqual(sum(p['stack'] for p in s['seats'])+s['pot'],6000)
                action,amount=bot_action(game.env.observation(),game.rng)
                game.apply(dict(revision=s['revision'],action=action,amount=amount))
            s=game.state()
            self.assertEqual(sum(s['totals']),0)
            self.assertEqual(sum(p['stack'] for p in s['seats']),6000)
            self.assertEqual(sum(p['cumulative'] for p in s['seats'] if p['team']==0),s['totals'][0])
            game.apply(dict(revision=s['revision'],action='next'))

    def test_stale_and_illegal_action(self):
        game=Game(seed=123)
        s=game.state()
        if s['done']:
            game.apply(dict(revision=s['revision'],action='next'))
        s=game.state()
        with self.assertRaises(ValueError): game.apply(dict(revision=s['revision'],action='raise',amount=-1))
        self.assertEqual(game.state(),s)
        action='check' if 'check' in s['legal'] else 'call'
        command=dict(revision=s['revision'],action=action)
        game.apply(command)
        after=game.state()
        with self.assertRaises(ValueError): game.apply(command)
        self.assertEqual(game.state(),after)

    def test_http_game(self):
        game=Game(seed=123)
        with ThreadingHTTPServer(('127.0.0.1',0),make_handler(game)) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            url=f'http://127.0.0.1:{server.server_port}'
            try:
                with urlopen(url,timeout=3) as r: self.assertIn(b'TEAM HOLD',r.read())
                with urlopen(url+'/state',timeout=3) as r: s=json.load(r)
                action='next' if s['done'] else 'check' if 'check' in s['legal'] else 'call'
                def request():
                    return Request(url+'/action',data=json.dumps(dict(revision=s['revision'],action=action)).encode(),headers={'Content-Type':'application/json'})
                with urlopen(request(),timeout=3) as r: after=json.load(r)
                self.assertEqual(after['revision'],s['revision']+1)
                with self.assertRaises(HTTPError) as error: urlopen(request(),timeout=3)
                self.assertEqual(error.exception.code,400)
            finally: server.shutdown();thread.join()

if __name__=='__main__': unittest.main()
