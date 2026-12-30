# ch02_modern_sft_lora_qlora

## 1. 단원 학습 목표 & 아키텍처 위치

- Instruction SFT에서 프롬프트 토큰을 제외하고 응답 토큰에만 손실을 계산하는 **Response-Only Loss Masking(`ignore_index=-100`)** 을 구현합니다.
- LoRA 저랭크 어댑터(`B=0` 초기화, `ΔW = (alpha/r) * B @ A`)의 **Merge / Unmerge 수치 등가성**을 검증합니다.
- QLoRA의 **4-bit NF4 분위수 코드북 양자화**와 **Double Quantization** 메모리 절감 효과를 NumPy로 구현합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    A["Instruction + Response Tokens"] --> B["Response-Only Mask (ignore_index=-100)"]
    C["Frozen Base Weight W (NF4 4-bit)"] --> D["LoRA Adapter (alpha/r * B @ A)"]
    D --> E["Merge / Unmerge 등가성 검증"]
    C --> F["Double Quantization (메모리 절감률)"]
```

## 3. 디렉터리 및 소스 파일 구조

| 파일 | 설명 |
| :--- | :--- |
| `01_beginner.py` | SFT `ignore_index=-100` 마스킹 및 기본 LoRA `B=0` 초기화 예제 |
| `02_expert.py` | LoRA Merge/Unmerge 오차 검증 + NF4 코드북 양자화 + Double Quant 메모리 절감 |
| `lab_minimal.ipynb` | Beginner vs Expert 비교 실행 노트북 |
| `test_ch02.py` | `B=0` 항등성, 병합/해제 오차(<1e-6), NF4 압축률·복원 오차 테스트 |

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers && ./run.sh exec app python chapters/ch02_modern_sft_lora_qlora/01_beginner.py
cd dockers && ./run.sh exec app python chapters/ch02_modern_sft_lora_qlora/02_expert.py
cd dockers && ./run.sh exec app pytest chapters/ch02_modern_sft_lora_qlora -v
```

### 로컬 실행
```bash
PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch02_modern_sft_lora_qlora/01_beginner.py
PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch02_modern_sft_lora_qlora/02_expert.py
PYTHONPATH=. /tmp/lecture_venv/bin/pytest chapters/ch02_modern_sft_lora_qlora -v
```

### AI CLI 실습 프롬프트 예시
1. `"ch02 02_expert.py에서 LoRA rank r을 4 -> 16으로 늘릴 때 학습 파라미터 비율이 어떻게 변하는지 확인해줘."`
2. `"NF4 4-bit 양자화 block_size를 32 vs 64 vs 128로 바꿀 때 RMSE와 메모리 절감률을 비교해줘."`
3. `"SFT에서 prompt 토큰에 마스킹을 빼면 왜 모델 성능이 떨어지는지 설명해줘."`

## 5. 핵심 체크리스트 & 실무 팁

- [ ] LoRA `B=0` 초기화로 **Step 0에서 사전학습 출력과 100% 동일**함을 확인했는가?
- [ ] 추론 시 `W_merged = W + (alpha/r) B @ A`로 병합하면 추가 지연(Latency)이 0이 되는가?
- [ ] QLoRA Double Quantization은 블록별 FP32 스케일 팩터까지 FP8로 재양자화해 추가 VRAM을 아끼는 원리임을 이해했는가?
