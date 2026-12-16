# 로컬 CPU 실행

`baseline_cpu.py`는 Windows의 VS Code에서 Qwen/Qwen2.5-0.5B-Instruct를 CPU로 학습·평가하는 별도 스크립트입니다. 기존 `baseline.py`, `reward.py`와 CSV는 보존합니다. GPU를 사용하지 않고 모델과 adapter를 float32로 실행하며, prompt·parser·reward는 `reward.py`를 공유합니다.

확인된 PC는 Core Ultra 7 155H, RAM 약 32 GiB입니다. 메모리 사용량과 학습 속도는 실제 실행으로 확인해야 합니다. 모델 다운로드와 패키지 설치를 포함한 전체 과제의 3시간 완료는 보장하지 않습니다.

## 환경 준비

프로젝트 폴더에서 PowerShell을 열고 실행합니다. 기존 Miniconda의 CPU용 PyTorch를 공유하는 전용 환경을 만듭니다. 다른 PC에서는 설치된 Python 경로로 바꾸세요.

```powershell
& 'C:\Users\krisb\miniconda3\python.exe' -m venv --system-site-packages .venv-cpu
$cpuPython = '.\.venv-cpu\Scripts\python.exe'
& $cpuPython -m pip install -r requirements.txt
& $cpuPython -c "import sys, torch; print(sys.executable); print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
& $cpuPython reward.py
```

`--system-site-packages`는 기존 PyTorch 설치를 재사용합니다. 따라서 이 환경의 실제 패키지 버전도 실험 결과와 함께 보관해야 합니다. `requirements.txt`는 Transformers·TRL·PEFT 등의 버전을 고정하며 PyTorch는 별도 설치 항목입니다.

VS Code의 **Python: Select Interpreter**에서 `.venv-cpu\Scripts\python.exe`를 선택합니다. 아래 명령은 활성화 상태와 관계없이 같은 Python을 사용합니다. 첫 모델 로딩에는 Hugging Face 다운로드를 위한 인터넷과 디스크 여유가 필요합니다.

## 속도부터 확인

```powershell
& $cpuPython baseline_cpu.py train --steps 3 --threads 8 --output runs/cpu/smoke
& $cpuPython baseline_cpu.py predict --data validation.csv --limit 20 --batch 4 --threads 8 --output runs/cpu/base_probe.csv
```

3-step 학습은 생성·역전파·adapter 저장의 동작 확인용입니다. `base_probe.csv`의 앞 20문항은 추론 속도 측정용이며, 난이도별 균형을 갖춘 공식 validation 평가가 아닙니다. 처음 실행에는 모델 로딩과 초기화 비용이 포함되므로 학습 로그와 `stats.json`의 실제 시간을 함께 확인하세요.

이 측정으로 150-step 학습과 전체 validation/test 추론 시간을 가늠합니다. CPU의 첫 단계와 이후 단계 속도가 다를 수 있고, 응답 길이에 따라서도 시간이 바뀝니다. 3-step smoke 결과를 최종 모델 성능으로 보고하지 않습니다.

CPU thread 기본값은 8이며 `--threads`로 조정할 수 있습니다. thread 수가 많다고 반드시 빨라지는 것은 아니므로 비교할 때 같은 모델·데이터·생성 길이를 사용합니다.

## 기준 실험

기본 학습 설정은 rank 8, alpha 16, learning rate 2e-5, seed 42, microbatch 2, gradient accumulation 4, 질문당 4개 생성, 최대 completion 64토큰입니다. frozen base와 GRPO의 기준 추론은 같은 prompt·parser와 최대 64토큰의 greedy 생성으로 비교합니다.

각 명령이 성공한 뒤 다음 단계를 실행합니다. 이전 결과가 있는 경로 대신 새 출력 경로를 사용하세요.

```powershell
# 학습 전 frozen Qwen: validation 300문항 전체
& $cpuPython baseline_cpu.py predict --data validation.csv --threads 8 --output runs/cpu/reference/base_validation.csv

# smoke adapter를 이어 쓰지 않고 원본 Qwen에서 새로 시작
& $cpuPython baseline_cpu.py train --data train.csv --steps 150 --rank 8 --lr 2e-5 --seed 42 --threads 8 --output runs/cpu/reference/grpo150

# 학습한 adapter: 같은 validation 300문항 전체
& $cpuPython baseline_cpu.py predict --adapter runs/cpu/reference/grpo150/adapter --data validation.csv --threads 8 --output runs/cpu/reference/grpo_validation.csv
```

150-step 학습은 총 300개 prompt group과 1,200개 completion을 사용하는 기준 실험입니다. 전체 train 1,800문항을 한 바퀴 학습하는 예산과 다릅니다. CPU에서도 반복 생성과 역전파가 필요합니다. 기본 실험 한 번의 완료만으로 개선 실험과 보고서까지 모두 완료되는 것은 아닙니다.

학습에는 `train.csv`만 사용합니다. validation은 평가·설정 선택용이고 test에는 정답 생성용 계산기나 풀이 코드를 사용하지 않습니다.

## 저장과 재개

학습은 기본적으로 25 step마다 중간 checkpoint를 보관합니다. 간격은 `--save-every`로 지정합니다. 실제로 저장된 checkpoint 경로를 사용하면 중단된 학습을 재개할 수 있습니다.

```powershell
& $cpuPython baseline_cpu.py train --steps 150 --threads 8 --output runs/cpu/reference/grpo150 --resume-from-checkpoint runs/cpu/reference/grpo150/checkpoint-25
```

재개할 때는 원래의 데이터·rank·학습 설정을 유지하고, 목표 `--steps`는 전체 optimizer step 수로 지정합니다. 짧은 smoke가 저장 간격에 도달하지 않아도 정상 종료 시 최종 adapter는 저장됩니다. 최종 `adapter`와 학습을 그대로 재개하는 중간 checkpoint는 용도가 다릅니다.

## 결과 해석과 다음 실험

학습 폴더의 `run_config.json`, `history.json`, `stats.json`, `adapter/`와 checkpoint를 보관합니다. 추론은 예측 CSV, 같은 stem의 JSONL 원문 생성 기록, `.metrics.json` 평가 기록을 저장합니다. CPU 실행에서 GPU 종류와 GPU 메모리 항목은 적용되지 않으므로 null로 기록하며, 프로세스 RSS는 CPU 메모리 사용 지표입니다. RSS를 GPU의 allocated-memory 지표와 직접 비교하지 않습니다.

validation 결과는 ID로 연결해 전체·난이도별 정답 수와 정확도, invalid 수, 유효하지만 틀린 수, base에서 개선·퇴보한 사례를 확인합니다. `history.json`으로 optimizer step에 따른 평균 reward 그래프를 만듭니다. 실행 명령, 실제 환경 버전과 실행 출력이 남은 노트북도 보관합니다.

개선 실험은 기준 결과를 확인한 뒤 한 가지씩 변경합니다. 예를 들어 학습 step만 늘리거나, 동일한 checkpoint에서 추론 `--max-new-tokens 64`와 `--max-new-tokens 128`을 비교합니다. 학습 길이는 `--max-completion-tokens`로 지정하며 기본값은 64입니다. test 추론은 최대 128토큰을 지키고 validation에서 선택한 설정을 그대로 사용합니다.

## 최종 제출

아래 예시는 최종 선택이 `grpo150`이고 추론 길이가 64토큰일 때입니다. 개선 adapter를 선택했다면 해당 경로로 바꾸세요.

```powershell
& $cpuPython baseline_cpu.py predict --adapter runs/cpu/reference/grpo150/adapter --data test.csv --max-new-tokens 64 --threads 8 --output runs/cpu/submission.csv
```

제출 전에 정확히 600행인지, ID가 `sample_submission.csv`와 일치하고 중복이 없는지, 컬럼 순서가 `id,answer`인지 확인합니다. Kaggle에는 예측 CSV를 제출하고, 재현용 코드·adapter·실험 기록과 보고서용 자료는 별도로 보관합니다.

개발 도구 표기: ChatGPT/Codex가 CPU 실행 코드와 실행 안내 작성에 도움을 주었습니다. 성능과 실행 시간은 실제 실행 결과로 보고합니다.
