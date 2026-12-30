# ch03_modern_dpo_orpo_grpo_safety

## 1. 단원 학습 목표 & 아키텍처 위치

- Policy vs Reference 로그 확률 마진을 이용한 **DPO(Direct Preference Optimization) 손실**을 NumPy로 구현합니다.
- 별도 Reference 모델이 필요 없는 **ORPO(Odds Ratio Preference Optimization) 손실**을 구현하고 비교합니다.
- 추론 모델 학습의 핵심인 **GRPO(Group Relative Policy Optimization) 그룹 상대 이점(Advantage)** 정규화와 프롬프트 인젝션/탈옥 방어 게이트를 구축합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    A["Preference Pairs (chosen / rejected)"] --> B["DPO Loss (Policy vs Ref)"]
    A --> C["ORPO Loss (Reference-Free Odds Ratio)"]
    D["Group Rollout Rewards (G=6)"] --> E["GRPO Group Advantage (mean=0, std=1)"]
    F["User Prompt"] --> G["Injection / Jailbreak Defense Gate"]
```

## 3. 디렉터리 및 소스 파일 구조

| 파일 | 설명 |
| :--- | :--- |
| `01_beginner.py` | DPO 손실과 GRPO 그룹 상대 이점 최소 구현 |
| `02_expert.py` | DPO vs ORPO 손실 비교, GRPO 정규화, 다중 시그널 탈옥 방어 분류기 게이트 |
| `lab_minimal.ipynb` | Beginner vs Expert 비교 실행 노트북 |
| `test_ch03.py` | DPO 단조성, ORPO 양수성, GRPO 평균 0/표준편차 1, 탈옥 탐지 재현율 테스트 |

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers && ./run.sh exec app python chapters/ch03_modern_dpo_orpo_grpo_safety/01_beginner.py
cd dockers && ./run.sh exec app python chapters/ch03_modern_dpo_orpo_grpo_safety/02_expert.py
cd dockers && ./run.sh exec app pytest chapters/ch03_modern_dpo_orpo_grpo_safety -v
```

### 로컬 실행
```bash
PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch03_modern_dpo_orpo_grpo_safety/01_beginner.py
PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch03_modern_dpo_orpo_grpo_safety/02_expert.py
PYTHONPATH=. /tmp/lecture_venv/bin/pytest chapters/ch03_modern_dpo_orpo_grpo_safety -v
```

### AI CLI 실습 프롬프트 예시
1. `"ch03 02_expert.py에서 DPO beta 값을 0.1 -> 0.5로 올릴 때 손실과 implicit reward margin 변화를 확인해줘."`
2. `"ORPO가 Reference 모델 메모리를 절약하는 원리를 DPO VRAM 요구량과 비교해줘."`
3. `"탈옥 방어 게이트에 새로운 다국어 우회 패턴 2개를 추가하고 탐지 점수를 점검해줘."`

## 5. 핵심 체크리스트 & 실무 팁

- [ ] DPO에서 `chosen` 로그 확률이 `rejected`보다 커질수록 손실이 단조 감소함을 확인했는가?
- [ ] ORPO는 SFT와 선호도 정렬을 단일 단계로 결합해 **Reference 모델 서빙 비용을 0**으로 만드는가?
- [ ] GRPO는 Critic(Value) 네트워크 없이 **그룹 내 평균/표준편차 정규화**만으로 상대 이점을 계산하는가?
