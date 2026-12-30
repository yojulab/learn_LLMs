# learn_LLMs

> **Part 3-1. LLM 5~7일차: PEFT · 선호도 정렬 · 양자화 및 고성능 서빙**

Full Fine-tuning의 VRAM 한계와 치명적 망각(Catastrophic Forgetting) 실험부터 SFT/LoRA/QLoRA, DPO/ORPO/GRPO 선호도·추론 정렬 및 탈옥 방어, AWQ 양자화·PagedAttention·Continuous Batching, 그리고 OpenAI 호환 FastAPI 서빙까지 NumPy·Pydantic·FastAPI `TestClient`로 완전 오프라인에서 재현하는 실습 저장소입니다.

## 아키텍처 개요

```mermaid
flowchart LR
    A["ch01: Full FT & Sync Decode (VRAM / 망각 분석)"] --> B["ch02: SFT · LoRA · QLoRA (NF4 양자화)"]
    B --> C["ch03: DPO · ORPO · GRPO (Safety Gate)"]
    C --> D["ch04: AWQ · PagedAttention (OpenAI 호환 서빙)"]
```

## 실습 데이터 (`data/`)

- `data/sft/ko_instruction_sft.jsonl`: 한국어 Instruction SFT 프롬프트/응답 쌍 (6건, tracked)
- `data/alignment/preference_pairs_and_attacks.json`: DPO/ORPO 선호 쌍, GRPO 보상 그룹, 탈옥/인젝션 페이로드 (tracked)
- `data/serving/chat_workload.json`: 동시 요청 프롬프트/출력 토큰 길이 워크로드 (tracked)
- `data/outputs/`: 챕터 실행 리포트 JSON (`ch01_classic_ft_rlhf.json` ~ `ch04_serving_metrics.json`, `.gitignore` 제외)

```bash
/tmp/lecture_venv/bin/python -m shared.lecture_data
```

## 4가지 실행 모드

1. **직접 실행 (`PYTHONPATH` 불필요)**
   ```bash
   env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch01_classic_full_ft_forgetting_sync/01_beginner.py
   env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch01_classic_full_ft_forgetting_sync/02_expert.py
   ```
2. **자동 검증 (`pytest`)**
   ```bash
   /tmp/lecture_venv/bin/pytest chapters -v
   ```
3. **경량 노트북 (`lab_minimal.ipynb`)**
   각 챕터 폴더 기준으로 코드 셀을 순서대로 실행합니다.
4. **Docker 실행**
   ```bash
   cd dockers
   ./run.sh --profile app up -d --build
   ./run.sh exec app pytest -v
   ```

## 실습 파일 구성 가이드

| 파일 | 역할 | 권장 학습 방식 |
| :--- | :--- | :--- |
| `01_beginner.py` | 핵심 수식·개념 최소 동작 코드 | VRAM, 어댑터, 손실 함수 직관 확보 |
| `02_expert.py` | 정량 벤치마크·검증·예외 처리 구현 | 병합 등가성, 양자화 오차, 처리량 지표 확인 |
| `lab_minimal.ipynb` | Beginner vs Expert 비교 실행 노트북 | 수치 비교 및 하이퍼파라미터 실험 |
| `test_chXX.py` | pytest 정량 불변식 자동 검증 | 수식·메모리·API 계약 회귀 검증 |

## 챕터 목록 (`chapters/`)

| 챕터 | 주제 | 핵심 기술 |
| :--- | :--- | :--- |
| `ch01_classic_full_ft_forgetting_sync` | Full FT·망각·금지어 필터·동기 디코딩 | VRAM 내역 분해, Catastrophic Forgetting, GPU 유휴 병목 |
| `ch02_modern_sft_lora_qlora` | Instruction SFT·LoRA·QLoRA | `ignore_index=-100`, `B=0` 병합/해제 등가성, NF4 Double Quant |
| `ch03_modern_dpo_orpo_grpo_safety` | DPO·ORPO·GRPO·안전 게이트 | Reference-free ORPO, 그룹 상대 이점, 탈옥 방어 분류기 |
| `ch04_modern_awq_pagedattention_serving` | AWQ·PagedAttention·Continuous Batching | 활성치 스케일링, 가상 블록 매니저, `/v1/chat/completions` FastAPI |
