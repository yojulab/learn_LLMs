# ch04_modern_awq_pagedattention_serving

## 1. 단원 학습 목표 & 아키텍처 위치

- 활성치(Activation) 크기에 따라 중요 채널을 보호하는 **AWQ(Activation-aware Weight Quantization) 스케일링 양자화**의 오차 감소 효과를 검증합니다.
- vLLM 스타일 **PagedAttention 가상 KV 블록 매니저**와 **Continuous Batching(Iteration-level Scheduling)** 시뮬레이터로 처리량 개선을 측정합니다.
- OpenAI 호환 `/v1/chat/completions` **FastAPI 앱**을 구축하고 `TestClient`로 계약 및 TTFT/TPS 리포트를 검증합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    A["Weight Matrix + Activation Scale"] --> B["AWQ Channel Scaling (INT4 보호)"]
    C["Concurrent Requests"] --> D["PagedAttention Block Manager (KV 페이징)"]
    D --> E["Continuous Batching Scheduler (Iteration-level)"]
    E --> F["FastAPI /v1/chat/completions (TTFT / TPS)"]
```

## 3. 디렉터리 및 소스 파일 구조

| 파일 | 설명 |
| :--- | :--- |
| `01_beginner.py` | AWQ 채널 스케일링 INT4 vs 단순 INT4 오차 비교 최소 예제 |
| `02_expert.py` | PagedAttention 블록 매니저 + Continuous Batching + OpenAI 호환 FastAPI `TestClient` 검증 |
| `lab_minimal.ipynb` | Beginner vs Expert 비교 실행 노트북 |
| `test_ch04.py` | AWQ 오차 개선, KV 블록 재사용, Continuous Batching 처리량, FastAPI 응답 계약 테스트 |

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers && ./run.sh exec app python chapters/ch04_modern_awq_pagedattention_serving/01_beginner.py
cd dockers && ./run.sh exec app python chapters/ch04_modern_awq_pagedattention_serving/02_expert.py
cd dockers && ./run.sh exec app pytest chapters/ch04_modern_awq_pagedattention_serving -v
```

### 로컬 실행
```bash
PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch04_modern_awq_pagedattention_serving/01_beginner.py
PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch04_modern_awq_pagedattention_serving/02_expert.py
PYTHONPATH=. /tmp/lecture_venv/bin/pytest chapters/ch04_modern_awq_pagedattention_serving -v
```

### AI CLI 실습 프롬프트 예시
1. `"ch04 02_expert.py에서 KV block_size를 4 -> 16으로 늘릴 때 내부 단편화(fragmentation)가 어떻게 변하는지 확인해줘."`
2. `"FastAPI /v1/chat/completions 엔드포인트에 usage.total_tokens 검증 테스트를 하나 더 추가해줘."`
3. `"Static Batching 대비 Continuous Batching의 TPS 향상 폭이 요청 길이 편차에 따라 어떻게 커지는지 설명해줘."`

## 5. 핵심 체크리스트 & 실무 팁

- [ ] AWQ는 모든 가중치를 동일하게 양자화하지 않고 **활성치가 큰 소수 Salient 채널**을 보호 스케일링하는가?
- [ ] PagedAttention은 연속 VRAM 할당 대신 **고정 크기 물리 블록 테이블**을 써서 KV 단편화를 제거하는가?
- [ ] OpenAI 호환 API는 `choices[0].message.content`와 `usage` 필드를 반드시 준수해 클라이언트 교체가 용이한가?
