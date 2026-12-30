# `learn_LLMs` 실습 데이터 (`data/`)

100% 오프라인·결정론적(`seed=42`)으로 재현 가능한 LLM 파인튜닝·정렬·양자화·서빙 실습 데이터입니다.

## 디렉터리 구성

| 경로 | 설명 | Git 추적 |
| :--- | :--- | :--- |
| `data/sft/ko_instruction_sft.jsonl` | 한국어 Instruction SFT 프롬프트/응답 쌍 (6건) | 추적 (Tracked) |
| `data/alignment/preference_pairs_and_attacks.json` | DPO/ORPO 선호 쌍, GRPO 보상 그룹, 프롬프트 인젝션 페이로드 | 추적 (Tracked) |
| `data/serving/chat_workload.json` | 동시 요청 프롬프트/출력 토큰 길이 워크로드 | 추적 (Tracked) |
| `data/outputs/` | 챕터 실행 시 생성되는 JSON 리포트 (`ch01_classic_ft_rlhf.json` ~ `ch04_serving_metrics.json`) | 무시 (`.gitignore`) |

## 재생성 명령

```bash
/tmp/lecture_venv/bin/python -m shared.lecture_data
```
