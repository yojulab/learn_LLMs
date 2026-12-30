# Ch04. GGUF Q4_K · AWQ · PagedAttention · OpenAI 호환 서빙

## 1. 학습 목표 & 데이터

- `data/serving/chat_workload.json` 기반으로 **GGUF 슈퍼블록 양자화(Q4_K, 4.5 bpw)** 및 AWQ 활성치 스케일링을 비교합니다.
- PagedAttention 가상 블록 매니저, Continuous Batching 처리량 가속, FastAPI `/v1/chat/completions` (`TestClient`) 계약을 검증합니다.
- 결과 리포트: `data/outputs/ch04_serving_metrics.json`

## 2. 4가지 실행 모드

```bash
# 1) 직접 실행 (PYTHONPATH 불필요)
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch04_modern_awq_pagedattention_serving/01_beginner.py
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch04_modern_awq_pagedattention_serving/02_expert.py

# 2) pytest
/tmp/lecture_venv/bin/pytest chapters/ch04_modern_awq_pagedattention_serving -v

# 3) 노트북: lab_minimal.ipynb 실행 (cwd = ch04 폴더)
# 4) Docker: cd dockers && ./run.sh exec app pytest chapters/ch04_modern_awq_pagedattention_serving -v
```
