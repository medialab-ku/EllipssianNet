# Soft 학습 데이터셋 추가 생성 작업 로그

- **작업일**: 2026-07-05 (KST)
- **목표**: 기존 soft 학습 데이터셋 5,000개(idx 0~4999)는 보존하고, **idx 5000번부터 이어서 45,000개 추가 생성 (총 50,000개)**
- **제약**: 학습에 불필요한 자료(시각화 및 cov_raw/cov_cholesky)는 생성하지 않음, 압축 미사용
- **대상 경로**: `/home/mg/work/dataset/ellinetsoft`

---

## 1. 배경 확인

### 학습에 실제로 사용되는 데이터
`train_soft.py`가 읽는 디렉토리는 4개뿐임 ([train_soft.py:96-107](../train_soft.py#L96-L107)):

- `voronoi/` — RGB 입력
- `gradient/` — gradient map GT
- `center/` — center 확률맵 GT
- `cov_cholesky_norm/` — 공분산 GT (log 정규화 Cholesky)

→ **`cov_raw`, `cov_cholesky`는 학습에 불필요** (참고: `cov_raw`는 평가 스크립트에서만 사용).

### 파일당 크기 (기존 5,000개 실측)
| 디렉토리 | 파일당 | 학습 필요 |
|---|---|---|
| voronoi | 26 KB | O |
| gradient | 200 KB | O |
| center | 73 KB | O |
| cov_cholesky_norm | **3.52 MB** | O |
| cov_raw | 4.69 MB | X |
| cov_cholesky | 3.52 MB | X |

- 학습용 4개만: **약 3.81 MB/샘플** → 45,000개 ≈ **167 GiB**
- 수정 전 스크립트(cov 3종 모두 저장): 약 12 MB/샘플 → 45,000개 ≈ 540 GB (디스크 부족)
- 확보된 디스크: **199 GB** → 학습용 4개만 생성 시 여유 있게 수용 가능

---

## 2. 스크립트 수정 (`create_soft_dataset.py`)

기존 스크립트는 `--optional_data False`, `--render False`를 줘도 `cov_raw`/`cov_cholesky`/`cov_cholesky_norm`을 **무조건 모두 저장**했음. 이를 옵션으로 제어 가능하도록 수정.

### 추가된 인자
| 인자 | 기본값 | 설명 |
|---|---|---|
| `--start_idx` | 0 | 출력 파일 인덱스에 더해지는 오프셋 (기존 데이터셋에 이어붙이기용) |
| `--save_cov_raw` | True | `cov_raw/` 저장 여부. 학습 불필요 → False로 디스크 절약 |
| `--save_cov_cholesky` | True | `cov_cholesky/` 저장 여부. 학습 불필요 → False로 디스크 절약 |

### 주요 변경점
- 인덱스 계산: `idx = start_idx + tqdm_total * iteration + j` (기존 `start_idx=0`이면 동작 동일)
- `cov_raw`, `cov_cholesky`는 플래그가 True일 때만 디렉토리 생성 및 저장
- 시각화 디렉토리(`ellipsses`, `seeds`, `edges`)는 `--optional_data True`일 때만 생성
- `cov_cholesky_norm`은 항상 저장 (학습 필수)
- 기본값을 모두 True로 유지 → **기존 사용법과 하위 호환**

### 스모크 테스트 (2개)
```bash
python create_soft_dataset.py --batch 2 --start_idx 5000 --save_path <tmp> \
  --render False --optional_data False --save_cov_raw False --save_cov_cholesky False
```
결과: `center/`, `gradient/`, `voronoi/`, `cov_cholesky_norm/` 4개 디렉토리만 생성되고 파일명이 `*_005000`, `*_005001`로 시작함을 확인 (넘버링·디렉토리 필터 정상).

---

## 3. 실행 명령 (2분할)

기존 0~4999 보존, idx 5000~49999를 두 번에 나눠 생성.

**1차 분할 — idx 5000~27499 (22,500개)**
```bash
python create_soft_dataset.py \
  --save_path /home/mg/work/dataset/ellinetsoft \
  --batch 22500 --start_idx 5000 \
  --render False --optional_data False \
  --save_cov_raw False --save_cov_cholesky False
```

**2차 분할 — idx 27500~49999 (22,500개)**
```bash
python create_soft_dataset.py \
  --save_path /home/mg/work/dataset/ellinetsoft \
  --batch 22500 --start_idx 27500 \
  --render False --optional_data False \
  --save_cov_raw False --save_cov_cholesky False
```

> 실행 시 conda 환경 `ellipssianNet` 활성화 필요.
> 러너 스크립트: `scratchpad/gen_soft_append.sh` (1차→2차 순차 실행).

---

## 4. 속도 / ETA 측정

- 실측 생성 속도: **17~19 초/샘플** (변동 큼, 정상 범위)
- 45,000개 예상 소요: **약 9~10일**
- 백그라운드 시작: 2026-07-05 00:47:45 KST
- 예상 완료: 2026-07-14 ~ 07-15경 (중단 시점 기준 추정)

### GPU 사용 여부
- GPU **사용 중** (프로세스가 compute 타입으로 약 2.2 GB 점유, [dataset_creator_soft.py:18,34](../model/dataset_creator_soft.py#L18)에서 `.cuda()` 사용)
- 그러나 **GPU 사용률 6% 수준** — 병목은 CPU 순차 작업:
  - 보로노이 생성 (OpenCV `Subdiv2D`) — CPU
  - BFS 색상 보간 — CPU
  - 픽셀별 Cholesky 분해 (`convert_cov_cholesky_abc`, 480×640 파이썬 이중 루프) — CPU/numpy
  - 공분산/센터맵 텐서 연산 — GPU (이 부분만)
- → GPU 성능 향상으로 속도 개선 어려움. 필요 시 **픽셀별 Cholesky 루프 벡터화**(2×2 해석적 공식)로 큰 단축 가능 (출력 동일, 압축 무관).

---

## 5. 현재 상태 (작업 종료 시점)

- 사용자 요청으로 백그라운드 생성 **중지** (부모 bash `bq09zpfli` + 자식 python 모두 종료, GPU 점유 해제 확인).
- `cov_cholesky_norm` 현재 개수: **5,077개** (기존 5,000 + 이번 생성 77개, idx 5000~5076).

### 재개 시 선택지
1. **이어서 생성**: `--start_idx 5077 --batch <남은 개수>`로 5077부터 계속.
2. **깨끗이 재시작**: idx 5000~5076 파일 삭제 후 `--start_idx 5000`부터 다시.
   - 삭제 대상: `voronoi/`, `gradient/`, `center/`, `cov_cholesky_norm/`의 `*_005000`~`*_005076`

---

## 참고 파일
- 수정된 스크립트: [create_soft_dataset.py](../create_soft_dataset.py)
- 데이터 생성 로직: [model/dataset_creator_soft.py](../model/dataset_creator_soft.py)
- 학습 스크립트: [train_soft.py](../train_soft.py)
- 관련 논문/실험 정리: [thesis_ellinetsort.md](../thesis_ellinetsort.md)
