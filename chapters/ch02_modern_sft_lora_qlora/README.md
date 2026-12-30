# Ch02. Instruction SFT · LoRA · QLoRA (NF4 Double Quant)

## 1. 학습 목표 & 데이터

- `data/sft/ko_instruction_sft.jsonl`(한국어 SFT 6쌍)을 로드해 응답 전용 손실 마스킹(`ignore_index=-100`)을 계산합니다.
- LoRA `B=0` 초기화 및 병합/해제(merge/unmerge) 등가성과 QLoRA 4-bit NF4 Double Quantization 압축률을 검증합니다.
- 결과 리포트: `data/outputs/ch02_lora_qlora.json`

## 2. 4가지 실행 모드

```bash
# 1) 직접 실행 (PYTHONPATH 불필요)
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch02_modern_sft_lora_qlora/01_beginner.py
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch02_modern_sft_lora_qlora/02_expert.py

# 2) pytest
/tmp/lecture_venv/bin/pytest chapters/ch02_modern_sft_lora_qlora -v

# 3) 노트북: lab_minimal.ipynb 실행 (cwd = ch02 폴더)
# 4) Docker: cd dockers && ./run.sh exec app pytest chapters/ch02_modern_sft_lora_qlora -v
```
