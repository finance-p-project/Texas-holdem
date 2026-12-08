"""Local browser UI for the virtual-chip team poker research prototype."""
import json
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from random import Random
from poker_env import PokerEnv, hand_rank

NAMES = ('나', 'AI B1', 'AI A2', 'AI B2', 'AI A3', 'AI B3')
HAND_NAMES = ('하이카드', '원페어', '투페어', '트리플', '스트레이트', '플러시', '풀하우스', '포카드', '스트레이트 플러시')


def bot_action(obs, rng):
    """Temporary stochastic baseline, not trained. Only actor observation enters."""
    legal = obs['legal_actions']
    if 'check' in legal:
        action = 'raise' if 'raise' in legal and rng.random() < .18 else 'check'
    else:
        due = legal['call']
        p = obs['player']
        ratio = due / max(1, obs['stacks'][p])
        fold_prob = min(.70, .20 + .60 * ratio)
        x = rng.random()
        action = 'fold' if x < fold_prob else ('raise' if 'raise' in legal and x < fold_prob + .12 else 'call')
    if action == 'raise':
        lo, hi = legal['raise']
        return action, min(hi, max(lo, max(obs['street_bets']) + max(10, obs['pot']//2)))
    return action, None


class Game:
    def __init__(self, seed=None):
        self.env = PokerEnv()
        self.rng = Random(secrets.randbits(64) if seed is None else seed)
        self.hand = 0
        self.revision = 0
        self.totals = [0, 0]
        self.personal = [0]*6
        self._new_hand()

    def _new_hand(self):
        self.hand += 1
        self.env.reset(seed=self.rng.getrandbits(64), dealer=(self.hand-1)%6)
        self._advance_bots()

    def _advance_bots(self):
        while not self.env.done and self.env.actor != 0:
            action, amount = bot_action(self.env.observation(), self.rng)
            self.env.step(action, amount)
        if self.env.done:
            result = self.env.result()
            self.totals = [a+b for a,b in zip(self.totals, result['team_rewards'])]
            self.personal = [a+b for a,b in zip(self.personal, result['individual_rewards'])]

    def apply(self, command):
        if type(command.get('revision')) is not int or command['revision'] != self.revision:
            raise ValueError('이미 처리되었거나 오래된 입력입니다. 현재 화면을 확인하세요.')
        action = command.get('action')
        if action == 'next':
            if not self.env.done: raise ValueError('현재 핸드를 먼저 종료하세요.')
            self._new_hand()
        else:
            if self.env.done or self.env.actor != 0: raise ValueError('현재 플레이할 차례가 아닙니다.')
            self.env.step(action, command.get('amount'))
            self._advance_bots()
        self.revision += 1

    def state(self):
        e = self.env
        obs = e.public_observation()
        revealed = e.result()['revealed_cards'] if e.done else {}
        seats = []
        for p in range(6):
            cards = tuple(e._hole[0]) if p == 0 else revealed.get(p, ())
            rank = None
            if len(cards)==2 and len(e.board)>=3 and not e.folded[p]:
                r = hand_rank((*cards, *e.board))
                rank = '로열 플러시' if r == (8,14) else HAND_NAMES[r[0]]
            seats.append(dict(name=NAMES[p], team=e.teams[p], stack=e.stacks[p],
                              bet=e.street_bets[p], folded=e.folded[p], cards=cards,
                              rank=rank, dealer=p==e.dealer, sb=p==(e.dealer+1)%6,
                              bb=p==(e.dealer+2)%6, active=p==e.actor,
                              allin=not e.done and e.stacks[p]==0 and not e.folded[p],
                              cumulative=self.personal[p]))
        return dict(hand=self.hand, revision=self.revision, street=obs['street'],
                    board=obs['board'], seats=seats, pot=obs['pot'],
                    history=obs['history'], legal=obs['legal_actions'] if e.actor==0 else {},
                    done=e.done, result=e.result() if e.done else None,
                    totals=self.totals, sb=e.sb, bb=e.bb)


def make_handler(game):
    lock = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, value, status=200):
            data=json.dumps(value, ensure_ascii=False).encode('utf-8')
            self.send_response(status); self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Cache-Control','no-store'); self.send_header('Content-Length',str(len(data)))
            self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            if self.path == '/':
                data=Path(__file__).with_name('index.html').read_bytes()
                self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8')
                self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
            elif self.path == '/state':
                with lock: self.send_json(game.state())
            else: self.send_error(404)
        def do_POST(self):
            if self.path != '/action': self.send_error(404); return
            # Local-only UI; reject cross-origin writes and non-JSON requests.
            if self.headers.get('Origin') not in (None, f'http://{self.headers.get("Host")}') or self.headers.get('Content-Type') != 'application/json':
                self.send_json({'error':'Invalid origin or content type'},403); return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=4096: raise ValueError('Invalid request size')
                command=json.loads(self.rfile.read(size))
                if not isinstance(command,dict): raise ValueError('Invalid request')
                with lock:
                    try: game.apply(command)
                    except (ValueError, TypeError) as error:
                        self.send_json({'error':str(error),'state':game.state()},400); return
                    self.send_json(game.state())
            except (ValueError, TypeError) as error:
                self.send_json({'error':str(error)},400)
        def log_message(self,*args): pass
    return Handler


if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',0),make_handler(Game())) as server:
        url=f'http://127.0.0.1:{server.server_port}/'
        print('팀 포커:',url,'\n종료: Ctrl+C',flush=True)
        webbrowser.open(url)
        try: server.serve_forever()
        except KeyboardInterrupt: print('\n게임을 종료합니다.')
