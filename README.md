# 🚑 119 신고 통화 기반 환자 증상 조기 예측

> **DCC(Data Creator Camp) 2026 대학부 본선 🏆 대상**
> Team **데이터 파수꾼** (4인) · 2026.11 · [예선 레포](https://github.com/yuummiin/dcc2026-preliminary-round)

119 신고 통화가 **발화 단위로 한 조각씩 들어오는 상황**에서
① 매 순간 환자 증상 9종을 예측하고 (Mission 4-1)
② **언제 판단을 멈추고 증상을 확정할지** 결정하는 (Mission 4-2) 시스템입니다.

| | Mission 4-1 · 매 순간 예측 | Mission 4-2 · 중단 시점 결정 |
|---|:---:|:---:|
| 평가 지표 | 순간별 Jaccard 평균 | Macro F1 × 조기판단력 |
| **최종 점수** | **0.5272** (키워드 규칙 0.29 대비 1.8배) | **0.5008** (Macro F1 0.619 · 조기판단력 0.810) |
| 비고 | 빈 예측 비율 12.4% → **1.2%** | 통화의 **38% 지점**(평균 11.1번째 발화)에서 판단 |

<sub>공식 Validation 3,640통화 기준 · Training 전체(29,200통화)로 재학습한 최종 모델</sub>

---

## 📌 Problem

- **입력**: 119 대원과 신고자의 통화를 발화 조각 단위로 **스트리밍** (전체 통화 길이는 알 수 없음)
- **출력**: 증상 9종 — 고열 · 구토 · 두통 · 복통 · 어지러움 · 열상 · 오심 · 전신쇠약 · 호흡곤란
- **어려운 점**
  - 증상이 늦게, 간접적으로 나옴: 처음 언급되는 위치는 주로 7~10번째 조각 (통화 중앙값 29조각)
  - 인사말만 오간 순간에도 정답은 통화 전체의 증상이라서 **빈 예측을 하면 0점**
  - 판정 기준이 0.5로 고정되어 있어 threshold 튜닝이 불가능함

## 🏗️ Pipeline

```
발화 누적 입력
   │
   ├─▶ [4-1] 5개 모델 가중 앙상블 (1:2:1:3:3)
   │        qwen4b · kanana · kobart · kanana+Lovász(J) · kanana+Lovász
   │        └─▶ 동반 증상 보정 (β=0.2) ─▶ 증상 확률 9개 ─▶ 0.5 판정
   │
   └─▶ [4-2] LLM hidden state ─▶ Ridge probe (신호 3개)
            └─▶ Longstaff–Schwartz 중단 정책 (확률 이력 10 + probe 3) ─▶ 멈춤/대기
```

| Stage | 기법 | 효과 |
|---|---|---|
| 1. 문맥 읽기 | 한국어 인과 LLM **Kanana 2.1B + LoRA(r16)**, 앞쪽 발화만 보고 모든 시점을 한 번에 학습 | 4-1 0.5049 |
| 2. 0.5 경계 맞추기 | **Lovász 손실**: 0.5로 자른 예측의 Jaccard를 직접 최적화 (세그멘테이션 IoU 손실에서 차용) | +0.020 → 0.5249 |
| 3. 앙상블 | 오류 양상이 다른 5개 모델 + **동반 증상 β 보정** | +0.0023 → 0.5272 |
| 4. 멈출 시점 | **Longstaff–Schwartz** (옵션 행사 시점 결정 알고리즘) + **hidden state probe** | 4-2 0.4946 → 0.5008 |

## 🙋‍♀️ My Contribution

팀원 4명이 4개 모델 계열을 같은 기준으로 비교하는 구조로 진행했고, 저는 다음을 맡았습니다.

- **공통 실험 틀 구축**: 데이터 분할(Train 80/20), 공식 채점 코드 연동, 실험 기록 체계를 만들어 4명이 같은 기준으로 결과를 비교·재검증할 수 있게 함
- **KoBART seq2seq 모델**: 학습 설정을 개선해 앙상블 멤버로 제공. 생성형 모델이라 다른 멤버와 오류 양상이 달라 앙상블에 기여
- **Hidden state probe** (4-2 핵심 개선)
  - 확률 9개만 쓰던 LS 정책이 정답 기준 이상적 시점보다 늦게 멈추는 문제(평균 11.7 vs 6.3번째 발화)를 해결하려고 도입
  - LLM 마지막 층 hidden state(1,792차원) 위에 Ridge 선형 probe를 학습해 신호 3개를 추출
    ① 지금 예측이 맞는가 (r=0.60) ② 더 들으면 나아지는가 (r=0.54) ③ 판단이 굳었는가 (r=0.70)
  - 5-fold 교차 적합으로 누수를 방지하고, 추가 추론 비용은 선형 계산 1번
  - **개발 단계 4-2: 0.4901 → 0.5001 (+0.0100)**, 팀 기여 중 가장 큰 개선 폭
- **동반 증상 β 보정**: 드문 증상(오심 등)을 함께 나타나는 증상(구토 등)의 확률로 보정 → **+0.0029**

## 🔍 Error Analysis

- 대화 전체를 들어도 4-1 점수의 상한은 약 0.64. 실제 Macro F1 0.647은 키워드 기반 상한 0.658에 근접함
- 놓친 정답의 **92%는 증상 단어가 대화에 아예 없음**. 오차의 86%는 그 시점 대화로는 근거가 없던 경우
- → 접수 기록 같은 **대화 밖 정보**를 쓰면 추가 개선 여지가 있음

## 🧪 Tried but Dropped

| 시도 | 결과 |
|---|---|
| 초반 가중치 낮추기 / soft label / TD(λ) | 빈 예측 해결 실패 (0.5011 → 0.4906~0.5004) |
| 8B 모델 | 추론 1.6~1.8배, 이득 +0.002뿐 |
| Stacking | 빈 예측 2% → 19~21%로 증가 |
| 오디오 활용 | 텍스트 대비 이득 없음 |

## 🛠️ Tech Stack

`PyTorch` `Transformers` `LoRA` `Kanana` `Qwen3` `KoBART` `Lovász Loss` `Ridge Probe` `Longstaff–Schwartz`

## 📁 Structure

```
├── inference.py                 # 대회 제공 추론 템플릿 (Predictor 구현)
├── requirements.txt             # Python 3.13 / Colab 환경
├── ckpt/
│   ├── model.py                 # 최종 앙상블 + β 보정 + probe + LS 중단 정책
│   ├── ensemble.json            # 멤버 · 가중치 · 동반 증상 lift 행렬
│   ├── stop_policy.json         # 학습된 LS 정책 · probe 계수
│   └── run.json
└── train_logs/                  # 멤버별 최종 학습 노트북
    ├── FINAL_kanana_2.1b.ipynb
    ├── FINAL_kanana_2.1b_lov.ipynb
    ├── FINAL_kanana_2.1b_lovj.ipynb
    ├── FINAL_qwen3_4b_full.ipynb
    ├── FINAL_kobart_s2s_v2.ipynb
    └── FINAL_ensemble.ipynb
```

```bash
python inference.py --mission 4-1 --audio_dir ./data/wav --label_dir ./data/label \
  --ckpt_path ./ckpt/run.json --output ./outputs/mission4-1.csv
```

> ⚠️ 대회 데이터(119 신고 통화)와 학습된 멤버 가중치(`ckpt/members/`)는 규정과 용량 문제로 공개하지 않습니다.
