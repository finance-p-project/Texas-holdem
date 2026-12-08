# Team Hold’em Lab — 직접 플레이 가능한 팀 포커

## 바로 실행 (Windows / VS Code)

1. 저장소를 클론합니다: `git clone -b feat/playable-holdem https://github.com/finance-p-project/Texas-holdem.git` (PR 병합 후에는 `-b feat/playable-holdem` 생략 가능).
2. VS Code에서 `Texas-holdem` 폴더를 엽니다.
3. 터미널에 `python app.py`를 입력합니다. Python 3.11 이상 권장.
4. 기본 브라우저에 게임 화면이 열립니다. 자동으로 열리지 않으면 터미널의 `http://127.0.0.1:.../` 주소를 브라우저에 복사합니다.
5. 종료하려면 터미널에서 Ctrl+C를 누릅니다.

별도 패키지 설치가 필요 없습니다. 서버는 127.0.0.1의 임시 포트에서만 실행되며, 인터넷에 공개하지 않습니다. 한 서버 프로세스는 한 게임을 관리합니다. 재시작하면 누적 점수가 초기화됩니다.

## 게임 화면

- A팀: 나, AI A2, AI A3. B팀: AI B1, AI B2, AI B3.
- 나의 차례에만 가능한 행동 버튼이 활성화됩니다. AI는 자동으로 진행하며 베팅 기록에 행동을 남깁니다.
- 베팅/레이즈 금액은 **이번 베팅 라운드에 낸 총액**입니다. 콜은 추가 납입액입니다.
- 올인은 유효한 레이즈의 최대 금액 또는 잔여 칩 전액 콜로 처리됩니다.
- 상대와 팀원의 개인 카드는 플레이 도중 숨기고 쇼다운에서 폴드하지 않은 플레이어의 카드만 공개합니다.
- 매 핸드 1,000칩을 지급하며, 팀과 개인의 순손익은 별도로 누적됩니다. 실제 돈을 사용하지 않습니다.
- AI는 임시 확률 정책이며 학습된 모델이나 중앙 에이전트가 아닙니다. `app.py`의 `bot_action(obs, rng)`을 추후 정책망으로 교체할 수 있습니다.
- 서버는 중복·오래된 행동 요청을 거절합니다. 페이지를 새로고침해도 같은 서버의 게임 상태는 유지됩니다.

## 검증

`python -m unittest -v` : 기존 엔진 12개 테스트와 UI 서버 3개 테스트 (15개 통과). HTTP 요청, 중복 입력 방지, 100핸드 진행/칩 보존/비공개 카드 검사. JavaScript 구문 검사를 통과했습니다. 브라우저 직접 클릭 검증은 실행 환경의 localhost 탐색 제한으로 수행하지 못했습니다. 실제 사용자 화면 검증 및 포커 전문 엔진과의 교차 검증은 남아 있습니다.

---

# 3:3 Team Poker — 환경 프로토타입

가상 칩만 사용하는 연구용 6인 노리밋 텍사스 홀덤입니다. Python 3.11+ 표준 라이브러리만 필요합니다. 외부 패키지, 주가/뉴스 데이터는 필요 없습니다. 기존 낭만추 저장소와 별개입니다.

## 실행 (VS Code PowerShell)

VS Code에서 클론한 `Texas-holdem` 폴더를 열고 터미널에서 실행합니다.

```powershell
python demo.py
python -m unittest -v
```

`demo.py`는 무작위로 유효한 행동을 골라 100판을 실행합니다. 출력 튜플의 첫 값은 베팅 라운드(0~3), 두 번째는 좌석 번호, 세 번째는 행동, 마지막은 금액입니다. raise 금액은 현재 라운드에 낸 총액(raise-to)이며 call/blind 금액은 추가 납입액입니다. 100판 결과는 학습 성능이 아닙니다.

## 기본 설정 (팀 합의 전 제안값)

- 6좌석(0~5), 팀 A=0,2,4 / 팀 B=1,3,5. 팀 배치는 `teams`로 변경 가능.
- 52장, 개인 카드 2장, 공용 카드 5장. 번 카드 사용.
- 시작 칩 1000, SB 5, BB 10. 매 핸드 칩 초기화. 수수료/앤티 없음.
- 딜러 위치는 reset 호출 시 지정. demo에서는 매 판 교대.
- 프리플랍/플랍/턴/리버, 폴드/체크/콜/노리밋 베팅·레이즈, 올인, 메인 팟/사이드 팟, 동률 정산. 올인은 raise-to 최댓값이나 잔여 칩보다 큰 콜을 통해 처리.
- 일반적인 핸드 규칙을 목표로 한 초기 엔진입니다. 실제 대회 운영 규칙(실수 베팅, 미스딜, 시간 제한, 칩 단위 정책 등)은 구현하지 않았습니다. 동점 나머지 칩은 딜러 왼쪽부터 지급합니다. 쇼다운에서는 폴드하지 않은 패를 공개합니다. 포커 전문 엔진과의 교차검증이 필요합니다.

## 학습 및 UI 연결

```python
from poker_env import PokerEnv

env = PokerEnv()
obs = env.reset(seed=42, dealer=0)
while obs is not None:
    public = env.public_observation()  # 중앙 에이전트에는 이 정보만 전달
    legal = obs['legal_actions']
    action = 'check' if 'check' in legal else 'call'
    obs = env.step(action)
result = env.result()
print(result['individual_rewards'])
print(result['team_rewards'])
print(result['shared_rewards'])
```

`reset`/`step`은 현재 행동 플레이어의 관측값을 반환하며 종료 시 None을 반환합니다. `legal_actions`는 행동명→금액 또는 raise-to (최소, 최대)입니다. `step('raise', 40)`은 현재 라운드 총 베팅액을 40칩으로 만듭니다. 정책망의 이산 행동 후보는 나중에 이 유효 범위에서 생성하면 됩니다.

`obs`에는 자신의 카드만 포함되며 중앙 관측값에는 개인 카드가 없습니다. `board`, `history`, `stacks`, `street_bets`, `actor`, `teams`, `legal_actions`는 공개 정보입니다. 원본 환경 객체, 내부 덱, seed, 다른 플레이어의 obs 또는 종료 후 결과를 정책망에 전달하지 마세요. Python 객체 자체는 보안 샌드박스가 아닙니다. UI 관전자용 정보와 정책 입력은 반드시 분리하세요.

`result()`는 종료 후 개인 손익, 팀 손익, 팀별 공동 보상, 종료 칩, 공개 카드, 팟 정산 기록을 반환합니다. 칩 손익 합계는 0입니다. 중앙 에이전트 자체는 아직 구현하지 않았습니다.

## 검증

`python -m unittest -v`의 12개 테스트: 족보/키커, 블라인드 및 순서, 폴드 승리, 사이드 팟, 동률 분배, 관측 정보, 불법 레이즈 거절, 짧은 올인과 재레이즈 권리, 누적 짧은 올인, 짧은 첫 베팅, 시드 재현, 1000판 무작위 칩 보존 테스트.

참고: Poker TDA 규칙 https://www.pokertda.com/view-poker-tda-rules/ 및 PokerKit 문서 https://pokerkit.readthedocs.io/en/stable/ (PokerKit 설치가 실행 환경에서 불가능하여 이 프로토타입은 자체 구현). 정식 엔진으로 확정하기 전에 팀원과 규칙·테스트를 검토하세요.
