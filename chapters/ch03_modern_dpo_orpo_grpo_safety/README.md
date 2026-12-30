# Ch03. DPO · ORPO · GRPO 정렬 & 탈옥 방어 게이트

## 1. 학습 목표 & 데이터

- `data/alignment/preference_pairs_and_attacks.json`을 로드해 DPO/ORPO 선호도 손실, GRPO 그룹 상대 이점, 프롬프트 인젝션/탈옥 방어 게이트를 검증합니다.
- 결과 리포트: `data/outputs/ch03_alignment_safety.json`

## 2. 4가지 실행 모드

```bash
# 1) 직접 실행 (PYTHONPATH 불필요)
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch03_modern_dpo_orpo_grpo_safety/01_beginner.py
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch03_modern_dpo_orpo_grpo_safety/02_expert.py

# 2) pytest
/tmp/lecture_venv/bin/pytest chapters/ch03_modern_dpo_orpo_grpo_safety -v

# 3) 노트북: lab_minimal.ipynb 실행 (cwd = ch03 폴더)
# 4) Docker: cd dockers && ./run.sh exec app pytest chapters/ch03_modern_dpo_orpo_grpo_safety -v
```
