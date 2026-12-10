# 3대3 팀 생존형 노리밋 홀덤 환경

기존 한 핸드용 `poker_env.py`와 학습 코드는 변경하지 않습니다. `tournament_env.py`는 그 엔진의 베팅, 족보, 사이드 팟 및 정산을 재사용하는 별도 경기 환경입니다.

## 규칙

- 6인, 교대로 앉은 두 팀 각 3명. 기본 1인 1,000칩, 전체 6,000칩.
- 고정 SB 5 / BB 10. 블라인드 증가는 추후 실험.
- 핸드가 끝나면 최종 스택을 그대로 다음 핸드에 전달. 칩 0인 좌석은 이후 카드·블라인드·행동에서 제외. 핸드 도중 올인한 좌석은 쇼다운까지 탈락하지 않습니다.
- 딜러는 다음 생존 좌석으로 이동하는 moving-button 방식. 헤즈업에서는 버튼이 SB, 프리플랍 먼저 행동, 포스트플랍 마지막 행동.
- 한 팀의 세 좌석이 모두 칩 0이면 상대 팀 승리. 승리한 팀의 생존자 수는 무관. 종료 전에는 초기화할 수 없습니다.
- 안전장치: 최대 2,000핸드(조정 가능). 두 팀이 남아 한도에 도달하면 승자 없는 미결착(`truncated`)으로 분리하고 새 경기 초기화를 허용합니다.
- 가상 칩 연구 전용, 추가 칩 지급 및 실제 금전 거래 없음.

## 테스트

```powershell
git fetch origin
git switch feat/team-elimination-tournament
python -m unittest -v test_tournament_env
python -m unittest -v test_poker_env test_app
```

## 사용 예시

```python
from tournament_env import TeamTournament

match = TeamTournament(seed=42)
while not match.done:
    obs = match.start_hand()
    while obs is not None:
        legal = obs["legal_actions"]
        # 예시 작동 확인용 체크/콜 정책. 강화학습 모델 아님.
        obs = match.step("check" if "check" in legal else "call")
    print(match.last_result)

print(match.winner, match.terminated, match.truncated)
match.save_log("match42.json")
# 다음 경기를 시작할 때만 초기화
match.reset(seed=43)
```

`start_hand()`나 `step()`이 None을 반환하면 해당 핸드가 끝났다는 의미입니다. 경기 종료 여부는 반드시 `match.terminated`와 `match.truncated`로 확인합니다. `legal_actions`의 raise 범위는 기존 엔진과 동일하게 스트리트 총 베팅액(raise-to)입니다. 관측값은 행동자 자신의 카드와 공개 정보만 제공하며, 패 공유 정책에 대한 별도 신뢰된 입력 어댑터는 후속 구현 범위입니다.

## 데이터

- `hand_log`: 시작/종료 스택, 개인·팀 칩 변화량, 딜러·블라인드 좌석, 생존자 수, 탈락자 및 종료 상태.
- `action_log`: 행동자, 팀, 핸드·스트리트, 행동, 레이즈 금액, 납입 칩, 행동 직전 스택 및 Stack/BB, 팟, 실제 올인 여부. 강제 블라인드는 행동 비율에 포함하지 않습니다.
- `eliminations`: 탈락 좌석 및 발생 핸드.
- `save_log(path)`: 핸드 경계에서 공개 기록을 JSON으로 저장. 기존 파일 덮어쓰기 금지.

올인은 별도 규칙으로 억제하지 않습니다. 칩 보존과 정확한 정산을 우선 확인하고, 추후 모델별 Stack/BB 구간별 행동 비율과 승률을 분석할 수 있습니다.

## 후속 작업

- A/B 독립 정책 3개(개인 보상, 패 공유 X/O), C/D 공유 정책 1개(팀 보상, 패 공유 X/O) 등 팀에서 합의한 모델을 새 환경에 맞추어 재학습.
- 핸드 단위의 칩 변화량을 장기 에피소드 보상으로 연결; 무작위 상대 사전학습 → 동일 유형 복제본. 이전 한 핸드 체크포인트를 그대로 평가하지 않습니다.
- 에피소드 단위 학습 및 평가, 풀리그/토너먼트 대진, 학습 결과 시각화, 블라인드 증가 실험은 별도 PR.
- 기존 베팅 엔진은 체크 가능한 경우 폴드를 후보에 두지 않는 등 연구용 단순화가 있으며 전문 엔진과의 교차검증 및 실제 토너먼트의 dead-button 규칙은 아직 적용하지 않았습니다.
