# Ch01. Full FT VRAM · 치명적 망각 · Bradley-Terry RM & Clipped PPO

## 1. 학습 목표 & 데이터

- Mixed-precision Full Fine-tuning VRAM 분해(Weights + Grads + Adam FP32 States + Activations)와 치명적 망각을 재현합니다.
- **Bradley-Terry 보상 모델 손실**과 **Clipped PPO 대리 목적함수** 수치 데모, 규칙 기반 금지어 우회, 동기 디코딩 유휴율을 측정합니다.
- 결과 리포트: `data/outputs/ch01_classic_ft_rlhf.json`

## 2. 4가지 실행 모드

```bash
# 1) 직접 실행 (PYTHONPATH 불필요)
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch01_classic_full_ft_forgetting_sync/01_beginner.py
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch01_classic_full_ft_forgetting_sync/02_expert.py

# 2) pytest
/tmp/lecture_venv/bin/pytest chapters/ch01_classic_full_ft_forgetting_sync -v

# 3) 노트북: lab_minimal.ipynb 실행 (cwd = ch01 폴더)
# 4) Docker: cd dockers && ./run.sh exec app pytest chapters/ch01_classic_full_ft_forgetting_sync -v
```
