# ch01_classic_full_ft_forgetting_sync

## 1. 단원 학습 목표 & 아키텍처 위치

- Full Fine-tuning 시 **VRAM 사용량 내역(Parameters + Gradients + Adam m/v Optimizer States)** 을 정량 계산합니다.
- 소량 도메인 적응 학습 시 기존 태스크 정확도가 급락하는 **치명적 망각(Catastrophic Forgetting)** 을 NumPy 선형 모델로 재현합니다.
- 단순 규칙 기반 금지어 안전 필터의 한계와 동기식 순차 디코딩(Synchronous Sequential Decode)의 **GPU 유휴 병목**을 측정합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    A["Base Model (FP16 Params)"] --> B["Full FT Memory Breakdown (Params+Grads+Adam)"]
    A --> C["Domain Overwrite (Catastrophic Forgetting)"]
    C --> D["Rule-based Banned-Word Filter"]
    D --> E["Sync Sequential Decode (GPU Idle Bottleneck)"]
```

## 3. 디렉터리 및 소스 파일 구조

| 파일 | 설명 |
| :--- | :--- |
| `01_beginner.py` | 7B 모델 기준 Full FT VRAM 계산 및 금지어 필터 최소 예제 |
| `02_expert.py` | 파라미터 규모별 VRAM 표, 치명적 망각 수치 실험, 동기 디코딩 유휴율 시뮬레이션 |
| `lab_minimal.ipynb` | Beginner vs Expert 비교 실행 노트북 |
| `test_ch01.py` | VRAM 16B/param 공식, 망각 발생 여부, 동기 디코딩 유휴율 불변식 테스트 |

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers && ./run.sh exec app python chapters/ch01_classic_full_ft_forgetting_sync/01_beginner.py
cd dockers && ./run.sh exec app python chapters/ch01_classic_full_ft_forgetting_sync/02_expert.py
cd dockers && ./run.sh exec app pytest chapters/ch01_classic_full_ft_forgetting_sync -v
```

### 로컬 실행
```bash
PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch01_classic_full_ft_forgetting_sync/01_beginner.py
PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch01_classic_full_ft_forgetting_sync/02_expert.py
PYTHONPATH=. /tmp/lecture_venv/bin/pytest chapters/ch01_classic_full_ft_forgetting_sync -v
```

### AI CLI 실습 프롬프트 예시
1. `"ch01 02_expert.py에서 7B, 14B, 70B 모델의 AdamW Full FT VRAM 요구량을 비교해줘."`
2. `"망각 실험에서 기존 태스크 리플레이 비율을 0% -> 20%로 바꾸면 오차가 어떻게 변하는지 확인해줘."`
3. `"동기식 순차 디코딩이 요청 길이가 불균형할 때 GPU 유휴율을 얼마나 키우는지 설명해줘."`

## 5. 핵심 체크리스트 & 실무 팁

- [ ] Mixed-precision AdamW Full FT 기준 파라미터당 약 **16 bytes**(2+2+4+8) 이상이 필요함을 이해했는가?
- [ ] Activation 메모리와 KV-Cache까지 더하면 추론 대비 학습 VRAM이 수 배 이상 증가함을 고려했는가?
- [ ] 규칙 기반 금지어 필터는 우회 표현(띄어쓰기, 동의어)에 취약하므로 `ch03`의 분류기 게이트가 필요함을 확인했는가?
