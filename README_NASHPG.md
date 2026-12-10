# NashPG 기반 팀전 학습

논문: Yu et al., *NashPG: A Policy Gradient Method with Iteratively Refined Regularization for Finding Nash Equilibria* (2026), https://arxiv.org/abs/2510.18183v3, Eq. 12 및 Algorithm 4.
공개 구현: https://github.com/ntu-agents/nashpg

## 알고리즘 및 차이

일반 PPO와 달리 정책 업데이트에 현재 정책과 기준 정책(anchor) 간 forward KL을 추가합니다.
최소화 손실 = -mean(min(ratio*A, clip(ratio,1-epsilon,1+epsilon)*A)) + c_v MSE(V,G) + alpha KL(pi||anchor) - c_e H(pi).
실제 코드에서는 각 표본에 gamma^hand_index를 곱합니다. Advantage는 핸드 단위 Monte Carlo return G에서 수집 당시 가치 V를 뺀 후 개별 에이전트별로 정규화합니다. 같은 핸드 안 행동은 동일 핸드 시점의 보상을 사용합니다. C/D의 중앙 신호 네트워크에도 손실이 역전파됩니다. 합법 행동만 KL 계산에 포함합니다.

원 논문의 양쪽 정책 공동 갱신과 달리 이 실험에서는 학습자 한쪽만 갱신하고 상대는 고정 복제본입니다. 원 논문의 실험은 2인 제로섬 게임이고 우리의 A/B는 개인 보상 6인 게임입니다. 따라서 **NashPG-inspired adaptation**으로 명시하며 내시 균형 수렴 보장이나 원 논문 성능 재현을 주장하지 않습니다. 유한 경기 한도에서 zero bootstrap을 사용하는 별도 유한시간 목적입니다. 미결착은 승리로 처리하지 않습니다.

## 단계

1. 각 유형을 같은 유형의 초기 미학습 모델(균등 합법 행동)과 학습.
2. 학습자와 Adam 상태 유지. 학습자 복제본을 고정 상대 및 anchor로 설정.
3. 자기대결에서 상대 스냅샷과 anchor를 별도 주기로 갱신. 두 객체는 항상 독립적이고 frozen.
4. 초기/중간/단계 종료 체크포인트마다 동일한 미학습 A 평가 상대, 동일 평가 시드 및 좌석 교대 사용. 평가에서 업데이트하지 않음.
5. 추후 네 유형의 여섯 대결과 블라인드 변경 평가를 별도 구현.

기본 pilot 값: warmup 2 update, selfplay 4 update, batch 4 matches, 평가 4 matches, anchor/opponent/evaluation 주기 2 updates, alpha .2, gamma .99, lr .0003, clip .2, epoch 4, minibatch 256, entropy .01, critic .5. 원 논문의 대규모 학습 설정을 복제한 것이 아니라 작동 점검용입니다. CPU 단일 스레드 사용. 학습 경기 수, 핸드 수, 행동 수 및 실제 경과 시간을 함께 기록합니다.

## 실행

```powershell
python -m unittest -v test_train_nashpg
python train_nashpg.py --mode all --warmup 2 --selfplay 4 --batch-matches 4 --eval-matches 4 --max-hands 50 --out results/nashpg_smoke
python plot_nashpg.py --run results/nashpg_smoke
```

위 명령은 빠른 검증을 위해 50핸드로 제한한 smoke test입니다. 승률 해석 및 본학습에는 기본 2,000핸드 또는 동일한 별도 한도에서 미결착률을 검토해야 합니다. 기존 출력 폴더를 덮어쓰지 않습니다.

## 기록 및 발표

- config.json: 설정과 버전. A/B/C/D/model.json: 실제 구조와 파라미터 수.
- train.csv: 손실, 엔트로피, anchor KL, old-policy KL 근사, gradient norm, clip fraction, 학습량, 상대/anchor 버전, 학습 경기 통계.
- evaluation.csv: 고정 상대 승/패/미결착률(전체 경기 분모), 칩 변화, 생존자, 올인 비율, 경기 길이.
- matches.csv: 개별 학습 경기 요약.
- checkpoint_*.pt: 모델/optimizer/anchor/opponent 상태와 카운터; 이 단계에서는 자동 재개 기능 미제공.
- example_*.json: 각 평가 시점 대표 경기 전체 핸드·행동 로그. 전체 경기의 action 로그를 일괄 보존하는 기능은 후속 단계.
- final.pt: 최종 모델.
- plots/*.png: 실제 CSV 기반 학습/평가 그래프 8종.

아직 풀리그, 본학습 결과, 복수 시드, 전략의 블라인드별 분석, 자동 재개는 제공하지 않습니다.
