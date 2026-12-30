# 성능 루프 장부 (문장 단위 분할 val macro-F1 ≥ 0.84 목표)

README '성능 반복' 절의 실험 기록이다. 회차마다 세운 가설, 바꾼 것, val 점수, 유지하거나 버린 이유를 적었고, 마지막에 고른 구성과 한 번 잰 test 결과를 앞에 두었다.

## 요약

| 항목 | 값 |
|---|---|
| 최종 구성 (R3, val로만 고름) | LLM 분류 헤드 5개의 로그 확률 단순 평균, 편향 없음: r1_k8_pair·r2_k8_pair·r2_k8_std(kanana-1.5-8b QLoRA)와 r2_k2_pair·r2_k2_std(kanana-1.5-2.1b LoRA), 각 0.2 (`final_recipe.json`) |
| 최고 val macro-F1 | 단일 0.5690(r2_k8_pair) · 최종 구성 0.5762. **목표 0.84에 못 미침(차이 약 0.26)** |
| 누적 GPU 시간 | 루프 합계 12.1 h: 10-24 주 4.2 h(smoke 0.2 + R1 4.0), 11-07 주 7.9 h(R2) |
| 비공개 데이터셋 | 비공개 Kaggle 데이터셋 하나 (2026-10-28 02:52 UTC 생성, 주소는 적지 않는다. 코드에는 환경변수 `KAGGLE_DATASET`으로 넘긴다). 루프는 끝났지만 2026-12-29 현재 아직 남아 있고 지울 예정이다. data_perf.tgz sha256 d1e7c2a6…26e3: train.jsonl c1c70f47…, val.jsonl 2752cf8f…, test_nolabel.jsonl 9479ba68… (라벨 없음 확인) |
| 브랜치 | `perf-loop` (루프 중에는 main을 건드리지 않았고, 끝난 뒤 2026-12-29에 main에 병합) |
| test 평가 | 1회 (2026-12-29, 끝). macro-F1 **0.5932** · 정확도 0.6291 (`reports/metrics/perf_best.json`). 더 채점하지 않는다 |

상태 (2026-12-29): R2 결과 수거·집계(`r2_val.json`, `r12_val.json`), R3 선택(`r3_select.json`), 최종 test 평가 1회까지 끝났다. **목표(val 0.84)에 못 미친 채로 루프를 멈췄다.**

### 최종 test 평가 계획 (채점 전에 적음, 커밋 be96cf4)

- 처방: `reports/perf_loop/final_recipe.json`. test 라벨을 읽지 않고 적용만 해서 10,496건의 예측이 나오는 것을 확인했다.
- 채점은 한 번: `python -m jeju_lora.perf.final --recipe reports/perf_loop/final_recipe.json --tag perf_best --gold reviews/relabel_claude/gold.jsonl --i-know-this-is-the-single-test-evaluation`
  (GPT-4o 라벨 10,496건과 독립 재라벨 277건을 같은 실행에서 함께 잰다)
- 비교는 저장된 예측으로 두 번: `make compare A=perf_best B=lora_kanana-1.5-2.1b_fp16`(기존 최고), `make compare A=perf_best B=encoder_ensemble`
- 값이 어떻게 나오든 그대로 적고 구성을 다시 고르지 않는다.

### 최종 test 결과 (문장 단위 분할 10,496건)

| 구성 | macro-F1 (GPT-4o 라벨) | 정확도 | macro-F1 (독립 재라벨 277건) |
|---|---:|---:|---:|
| **perf_best** (LLM 5개 단순 평균) | **0.5932** | 0.6291 | 0.5236 |
| kanana-1.5-2.1b LoRA 병합 (기존 최고) | 0.5297 | 0.5673 | 0.4470 |
| KoELECTRA + Dual KR-BERT 앙상블 | 0.5192 | 0.5636 | 0.4902 |

- 차이(문항 부트스트랩 1,000회, 95% 구간): 기존 최고보다 +0.0635(+0.0532 ~ +0.0742), 인코더 앙상블보다 +0.0740(+0.0613 ~ +0.0861). `reports/diagnostics/compare_perf_best__*.json`
- 클래스별 test F1: 중립 .621·행복 .718·슬픔 .663·분노 .551·놀람 .558·공포 .541·혐오 .500.
- val 0.5762의 문항 부트스트랩 95% 구간은 0.558~0.592다. test 0.5932는 그 위 끝을 조금 넘는다. 원인은 따로 재지 않았다.
- 비교 조건이 같지 않다. 기존 LoRA는 제주어만 입력으로 받고 train 84,307행 중 50,000행으로 1 epoch 학습한 생성형 모델 하나다. perf_best는 표준어도 입력으로 쓰고 고유 문장 36,733개로 학습한 분류 헤드 모델 5개다. 어느 차이가 얼마나 기여했는지는 나눠 재지 않았다.
- perf_best의 처리량·비용은 재지 않았다. 문장 하나에 LLM 다섯 개(8B 세 개, 2.1B 두 개)를 돌려야 한다. 학습한 가중치도 저장하지 않아(로짓만 저장) 서빙하려면 다시 학습해야 한다.
- 학습 시드에 따른 흔들림은 이 구간에 들어 있지 않다.

## 시작할 때 정한 원칙

- 고르는 것(모델·하이퍼파라미터·앙상블 가중치·임계값·보정)은 val로만. 루프 중에는 test 지표를 계산하지 않는다.
  커널에는 라벨을 뺀 `test_nolabel.jsonl`만 올린다. 커널은 test 로짓만 저장하고 채점할 수 없다.
- test는 val이 0.84에 닿거나 내가 루프를 멈추기로 했을 때 한 번만 채점하고, `make compare`로 기존 최고와의 차이와 부트스트랩 95% 구간을 낸다.
- 분할을 바꾸지 않는다. val·test 문장은 학습·DAPT 말뭉치·토크나이저 어휘·하드 마이닝·의사 라벨에 넣지 않는다.
- 비라벨 제주어 말뭉치를 더하면 공백 정규화 뒤 val·test와 중복을 빼고 겹친 수를 여기 적는다.
- 모델은 모델 카드에서 상업 이용 라이선스를 확인하고 revision을 고정한다(`configs/perf/models.json`). 비상업 라이선스인 EXAONE은 쓰지 않는다.
- 원문·파생 텍스트·텍스트 붙은 예측은 git에 올리지 않는다. Kaggle 업로드는 비공개 데이터셋만.
- 수치는 커널 출력(metrics.json·logits.npz)에서만 옮긴다. 재지 않은 값을 쓰지 않는다.

## 입력에 대한 결정

- GPT-4o 라벨은 원 `automation.py`가 '표준어 문장' 열을 넣어 붙였다(`text_to_classify`가 `표준어 문장` 열).
  원 Dual-Gated KR-BERT도 val·test에서 표준어 열을 입력으로 쓰고, 이 저장소 결과표의 Dual KR-BERT 행도 그렇다.
  그래서 표준어 열을 입력으로 쓰는 구성을 허용하고, 행마다 입력(`jeju`·`std`·`pair`=표준어 앞 문장쌍)을 적는다.
- train은 원 파일의 클래스 균형용 복제(train 안에서 최대 36배)를 포함한 84,307행, 고유 문장 36,733개.
  `dedup`은 고유 문장만, `dup`은 원래 복제 행 그대로 학습한다. val·test는 문장당 1행이라 고유 문장 분포를 따른다.
  val 라벨 분포: 중립 1,631 · 행복 910 · 슬픔 1,304 · 분노 650 · 놀람 348 · 공포 187 · 혐오 218.

## 비라벨 말뭉치

- kakaobrain/jejueo(JIT): GitHub 코드는 Apache-2.0이지만 데이터(Kaggle `bryanpark/jit-dataset`)의 라이선스 메타데이터는 **CC-BY-NC-SA-4.0(비상업)**.
  처음 계획에는 데이터도 Apache-2.0으로 적었지만, 확인해 보니 비상업 조건이라 쓰지 않기로 했다. 루프가 끝날 때까지 쓰지 않았고 DAPT도 하지 않았다.

## 라이선스 확인 (2026-10-28, HF API·모델 카드)

| 모델 | revision | 라이선스 | 비고 |
|---|---|---|---|
| klue/roberta-large | 28d911204e90 | CC-BY-SA-4.0 | 모델 카드에 메타데이터 없음 → 카드가 가리키는 KLUE GitHub LICENSE(CC-BY-SA-4.0). 상업 이용 가능(저작자 표시·동일 조건). 2026-12-29 다시 확인해도 카드에는 라이선스 표기가 없다. 비교 실행에만 썼고 최종 구성에는 없다 |
| FacebookAI/xlm-roberta-large | c23d21b0620b | MIT | |
| beomi/KcELECTRA-base-v2022 | 87285578b468 | MIT | |
| monologg/koelectra-base-v3-discriminator | 68b30cd259f3 | Apache-2.0 | |
| team-lucid/deberta-v3-base-korean | 47a3b00828c5 | Apache-2.0 | |
| microsoft/mdeberta-v3-base | a0484667b223 | MIT | |
| kakaocorp/kanana-1.5-2.1b-instruct-2505 | 7df4bc35ccd6 | Apache-2.0 | |
| kakaocorp/kanana-1.5-8b-instruct-2505 | c963a5f4f649 | Apache-2.0 | |
| snunlp/KR-BERT-char16424 | — | 없음 | 카드·GitHub(snunlp/KR-BERT) 모두 라이선스 없음 → 루프에서 쓰지 않는다. Dual-Gated는 다른 인코더로 구현 |

## GPU 시간 (커널 벽시계, 커널 하나 = GPU 두 장 한 세션)

| 커널 | 시작(UTC) | 벽시계 h | 이번 주 누적 h(루프) |
|---|---|---:|---:|
| jeju-perf-smoke | 2026-10-28 02:53 | 0.2 | 0.2 |
| jeju-perf-r1 | 2026-10-28 03:13 | 4.0 (wall_min 240.5) | 4.2 |
| (주 2026-11-07 시작) | | | |
| jeju-perf-r2 | 2026-11-12 01:04 | 7.9 (wall_min 473.6) | 7.9 |

## 라운드

| # | 날짜 | 가설 | 변경 | 커널 | GPU h | val macro-F1 (클래스별) | 유지/폐기 | 메모 |
|---|---|---|---|---|---:|---|---|---|
| R0 | 10-28 | 학습기·커널 경로가 T4에서 돈다 | 작은 표본(512~3,200행)으로 10개 경로 점검 | jeju-perf-smoke (ec76255) | 0.2 | 점검용(val 앞 256~512건) — 성능 비교에 쓰지 않음 | — | 실패 4: kanana-2.1b 설정 검증(토크나이저가 우회보다 먼저 불림)·mDeBERTa fp16 체크포인트(GradScaler)·DeBERTa-ko 토크나이저(transformers 5 Unigram 재구성) → 3ce6c37에서 고침. 참고: kanana-8b QLoRA는 train 960행만으로 val 앞 256건 0.42 |
| R1 | 10-28 | 인코더·LLM 기준선, 입력(jeju·std·pair) 비교 | 11개 경로(spec `r1`), 4.0 h 상한 | jeju-perf-r1 (3ce6c37) | 4.0 | 단일 최고 k8 pair **0.5526**(편향 oof 0.5641) · 앙상블+편향 in-sample 0.5811 / oof **0.5632**. 앙상블 클래스별: 중립 .604·행복 .726·슬픔 .635·분노 .540·놀람 .561·공포 .522·혐오 .481 | LLM·std 입력 유지, jeju 단독·Dual·DeBERTa pair 폐기 | 아래 'R1 실행별'. k2 OOM, XLM-R·KoELECTRA pair·mDeBERTa SKIP |
| R2 | 11-12 | (1) LLM은 1 epoch를 끝까지 돌리면 오른다 (2) std 입력이 LLM에서도 낫다 (3) 인코더는 R-Drop·LLRD·EMA로 오른다 (4) 시드·입력·모델을 바꾼 멤버가 앙상블 oof를 올린다 | 아래 'R2 구성' | jeju-perf-r2 (f06aa46) | 7.9 | 단일 최고 k8 pair **0.5690**(편향 oof 0.5666) · R1+R2 전진 선택+편향 in-sample 0.5876 / oof 0.5719 | LLM 두 크기·두 입력 유지, 인코더는 전진 선택에서 가중치 0 | 13개 모두 OK(SKIP·실패 없음). 아래 'R2 실행별' |
| R3 | 12-29 | 서로 다른 LLM 실행을 섞으면 단일보다 낫다 | 저장된 val 로짓만으로 후보 6개 비교(`select_final.py`) | 없음(맥 CPU) | 0 | LLM 5개 단순 평균 **0.5762** | 최종 구성으로 채택 | 아래 'R3 선택' |

### R1 실행별 (val 5,248건, 평가 시점은 val 최고, `reports/perf_loop/r1_val.json`)

| 실행 | 입력 | val macro-F1 | 편향 in-sample | 편향 5겹 oof | 최고 시점(epoch) | 분 | 앙상블 가중치 |
|---|---|---:|---:|---:|---|---:|---:|
| r1_k8_pair (kanana-1.5-8b QLoRA r16) | pair | 0.5526 | 0.5723 | 0.5641 | 0.666 (0.333에서 0.5322) | 239.7 | 0.5 |
| r1_rl_std (KLUE RoBERTa-large) | std | 0.5370 | 0.5483 | 0.5393 | 3 / 4 | 22.3 | 0.25 |
| r1_rl_pair | pair | 0.5271 | 0.5399 | 0.5303 | 3 / 4 | 31.5 | 0 |
| r1_kc_pair (KcELECTRA-base) | pair | 0.5129 | 0.5212 | 0.5071 | 3 / 5 | 12.1 | 0.25 |
| r1_ko_dual (Dual-Gated KoELECTRA) | jeju·std | 0.5083 | 0.5192 | 0.5047 | 3 / 5 | 14.4 | 0 |
| r1_rl_jeju | jeju | 0.5037 | 0.5107 | 0.5007 | 3 / 4 | 22.6 | 0 |
| r1_deb_pair (DeBERTa-v3-ko) | pair | 0.4920 | 0.5024 | 0.4933 | 5 / 5 (끝까지 오름) | 19.0 | 0 |
| r1_k2_pair (kanana-1.5-2.1b LoRA) | pair | 실패 | | | | 3.0 | |
| r1_xlmr_pair·r1_ko_pair·r1_mdeb_pair | pair | SKIP(시간 없음) | | | | | |

- 앙상블 편향(로그 확률에 더함, 중립·행복·슬픔·분노·놀람·공포·혐오): 0, 0, 0.1, 0.9, 0.5, 0.6, 1.0 — 소수 클래스 쪽으로 민다.
- 5겹 oof로 재면 앙상블(0.5632)이 k8 단독+편향(0.5641)보다 낫지 않다. in-sample 0.5811은 같은 val로 고르고 잰 낙관값이다.
- k8 pair: epoch당 평가 3회로 잡았으나 1 epoch가 4.6 h(14.5 s/step, batch 32)라 2회(0.333·0.666 epoch)만 하고 4.0 h 한도로 멈췄다. 선형 감쇠가 끝나기 전이고 아직 오르는 중이었다. 평가 1회(val+test 15,744건, eval-batch 32)에 약 25분.
- k2 pair: 2.2분 만에 불러온 뒤 첫 step에서 CUDA OOM(T4 14.56 GiB 중 13.88 GiB 할당). grad-ckpt 없이 batch 32·max-len 192로 LoRA 7개 모듈의 활성값이 모두 남은 탓.
- 혼동(R1 앙상블+편향, val in-sample, 행=GPT-4o 라벨): 가장 많은 것은 슬픔→중립 269·중립→슬픔 183·중립→행복 156·행복→중립 147·중립→분노 137. 오류 대부분이 중립과 감정의 경계다(독립 재라벨 불일치도 대부분 이 경계였다). 재현율은 공포 0.508·혐오 0.550·분노 0.557이 낮고, 정밀도는 혐오 0.427이 가장 낮다.
- 입력: RoBERTa-large에서 std 0.537 > pair 0.527 > jeju 0.504. 라벨이 표준어 열로 붙은 것과 맞는다. 한 시드씩이라 std·pair 차이(0.01)는 시드 흔들림 안일 수 있다(R2에서 잰다).

### R2 구성 (spec `r2`, `configs/perf/r2.json`, 각 GPU 줄 뒤쪽일수록 덜 중요하고 시간이 모자라면 SKIP)

근거와 고른 것
- LLM이 단일 최고이고 아직 오르는 중 → k8을 1 epoch 끝까지(시드 7, pair) 돌리고, 인코더에서 이긴 std 입력으로 k8을 하나 더(시드 13). std는 길이가 짧아 싸다.
- R1의 k8 1 epoch 4.6 h 중 상당 부분이 무작위 배치 패딩이다(train 글자 수 기준 배치 최대 길이 평균: 무작위 176, 길이별 묶음 113 → 1.56배). 학습기에 `--group-by-length`(50배치 묶음 안에서 길이순 정렬, 배치 순서는 섞음, 가장 긴 배치를 첫 step에)를 넣어 LLM에만 쓴다. 인코더는 R1과 비교가 깨끗하도록 쓰지 않는다.
- k2 OOM 고침: `--grad-ckpt`(층 입력만 남김), 가장 긴 배치가 첫 step이라 OOM이면 바로 드러난다. 커널 환경에 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- 평가 비용: LLM은 epoch당 평가 2회, eval-batch 64.
- 인코더: 최고인 RoBERTa-large std에 R-Drop 0.5·LLRD 0.9·EMA 0.999를 한 묶음으로(LLRD로 아래층 학습률이 줄어 최상층 lr 1.5e-5→2e-5) 시드 42·7·13. R1 설정 그대로 시드 7을 하나 더 돌려 시드 흔들림을 잰다(R1 시드 42와 비교).
- 앙상블에 뽑힌 KcELECTRA는 std+같은 정규화로, R1에서 SKIP된 XLM-R-large는 std로(다양성). 남는 시간에 RoBERTa-large pair+정규화, k2 std.
- 뺀 것: rl jeju(0.504)·Dual-Gated(가중치 0)·DeBERTa pair(0.492)·KoELECTRA pair. GPU1 꼬리에 mDeBERTa std·DeBERTa-ko std(lr 5e-5, R1에서 끝까지 오름)만 둔다.
- 다른 LLM(Qwen3-8B·Midm)은 이번에 넣지 않았다: 8B QLoRA 1 epoch가 커널 반쪽(GPU 한 장)을 거의 다 쓰고, models.json에 revision·라이선스 확인이 아직 없다.

| GPU | 순서 | 실행 | 모델·입력 | 설정 | 예상 분 |
|---|---|---|---|---|---:|
| 0 | 1 | r2_rl_std_reg | RoBERTa-large std | 4 ep, lr 2e-5, R-Drop 0.5·LLRD 0.9·EMA 0.999, 시드 42 | 45 |
| 0 | 2 | r2_rl_std_reg_s7 | 〃 | 〃 시드 7 | 45 |
| 0 | 3 | r2_rl_std_reg_s13 | 〃 | 〃 시드 13 | 45 |
| 0 | 4 | r2_rl_std_s7 | RoBERTa-large std | R1 설정(4 ep, lr 1.5e-5), 시드 7 | 25 |
| 0 | 5 | r2_kc_std_reg | KcELECTRA std | 5 ep, lr 4e-5, R-Drop·LLRD·EMA | 22 |
| 0 | 6 | r2_xlmr_std | XLM-R-large std | 4 ep, lr 1e-5 | 30 |
| 0 | 7 | r2_k2_pair | kanana-1.5-2.1b LoRA pair | fp16, grad-ckpt, 2 ep, 길이별 묶음, 시드 42 | 150 |
| 0 | 8 | r2_rl_pair_reg | RoBERTa-large pair | 정규화 묶음, 시드 42 | 62 |
| 0 | 9 | r2_k2_std | kanana-1.5-2.1b LoRA std | 〃 시드 7 | 110 |
| 1 | 1 | r2_k8_pair | kanana-1.5-8b QLoRA pair | grad-ckpt, 1 ep 완주, 길이별 묶음, 시드 7 | 300 |
| 1 | 2 | r2_k8_std | kanana-1.5-8b QLoRA std | 〃 시드 13 | 230 |
| 1 | 3 | r2_mdeb_std | mDeBERTa-v3-base std | 5 ep, lr 3e-5 | 18 |
| 1 | 4 | r2_deb_std | DeBERTa-v3-ko std | 5 ep, lr 5e-5 | 16 |

### R2 실행별 (val 5,248건, 평가 시점은 val 최고, `reports/perf_loop/r2_val.json`)

| 실행 | 입력 | val macro-F1 | 편향 in-sample | 편향 5겹 oof | 최고 시점(epoch) | 분 |
|---|---|---:|---:|---:|---|---:|
| r2_k8_pair (kanana-1.5-8b QLoRA, 시드 7) | pair | 0.5690 | 0.5802 | 0.5666 | 1 / 1 (0.5에서 0.5116) | 229.1 |
| r2_k8_std (kanana-1.5-8b QLoRA, 시드 13) | std | 0.5667 | 0.5765 | 0.5631 | 1 / 1 | 172.4 |
| r2_k2_std (kanana-1.5-2.1b LoRA, 시드 7) | std | 0.5654 | 0.5730 | 0.5585 | 2 / 2 | 105.4 |
| r2_k2_pair (kanana-1.5-2.1b LoRA, 시드 42) | pair | 0.5575 | 0.5683 | 0.5607 | 2 / 2 | 140.4 |
| r2_rl_std_reg_s13 (RoBERTa-large 정규화) | std | 0.5452 | 0.5521 | 0.5416 | 3 / 4 | 34.5 |
| r2_rl_std_reg_s7 | std | 0.5450 | 0.5535 | 0.5379 | 4 / 4 | 34.6 |
| r2_rl_std_reg (시드 42) | std | 0.5449 | 0.5523 | 0.5420 | 4 / 4 | 36.1 |
| r2_rl_pair_reg | pair | 0.5414 | 0.5527 | 0.5377 | 3 / 4 | 52.6 |
| r2_rl_std_s7 (R1 설정, 시드 7) | std | 0.5368 | 0.5452 | 0.5316 | 4 / 4 | 22.3 |
| r2_kc_std_reg (KcELECTRA 정규화) | std | 0.5357 | 0.5506 | 0.5391 | 4 / 5 | 14.3 |
| r2_deb_std (DeBERTa-v3-ko) | std | 0.5160 | 0.5235 | 0.5163 | 5 / 5 | 15.3 |
| r2_xlmr_std (XLM-R-large) | std | 0.5111 | 0.5216 | 0.5026 | 4 / 4 | 31.0 |
| r2_mdeb_std (mDeBERTa) | std | 0.4842 | 0.4934 | 0.4835 | 3 / 5 | 23.4 |

가설별 결과
- (1) LLM 1 epoch 완주: k8 pair가 0.5526(0.666 epoch)에서 0.5690으로 올랐다. 시드와 길이별 묶음도 함께 바뀌어 완주만의 효과로 나누지는 못한다.
- (2) LLM에서도 std가 낫다: 갈리지 않았다. k8은 pair가 0.0023, k2는 std가 0.0079 높고 시드가 한 개씩이다.
- (3) 인코더 정규화 묶음: RoBERTa-large std에서 시드 3개가 0.5449~0.5452로, R1 설정 시드 2개(0.5370·0.5368)보다 약 0.008 높다.
- (4) 멤버를 바꾼 앙상블: R3에서 단일보다 약 0.014 높다(oof 평균 0.5762 대 0.5623).
- 2.1B LoRA(0.565)가 8B QLoRA(0.569)와 0.004 차이다. 학습 시간은 2.1B가 105~140분(2 epoch), 8B가 172~229분(1 epoch)이다.

### R3 선택 (`reports/perf_loop/r3_select.json`, `src/jeju_lora/perf/select_final.py`)

R1·R2의 20개 실행에서 후보 6개를 비교했다. 점수는 겹 나누기 시드 0~9의 5겹 oof macro-F1 평균이고, 실행 고르기·가중치·편향은 겹마다 다시 정한다.

| 후보 | oof 평균 (최소~최대) | in-sample | val 전체로 맞춘 구성 |
|---|---:|---:|---|
| 단일 최고 | 0.5623 (0.5577~0.5652) | 0.5690 | r2_k8_pair |
| 단일 최고 + 편향 | 0.5617 (0.5586~0.5670) | 0.5802 | r2_k8_pair |
| 전진 선택 | 0.5716 (0.5648~0.5790) | 0.5808 | r2_k8_pair 2/3·r2_k2_std 1/3 |
| 전진 선택 + 편향 | 0.5704 (0.5663~0.5734) | 0.5876 | r2_k8_pair 2/3·r2_k2_std 1/3 |
| **LLM 5개 단순 평균** | **0.5762** (맞추는 값이 없어 겹과 무관) | 0.5762 | r1_k8_pair·r2_k8_pair·r2_k8_std·r2_k2_pair·r2_k2_std 각 0.2 |
| LLM 5개 단순 평균 + 편향 | 0.5754 (0.5719~0.5799) | 0.5870 | 〃 |

- 규칙(oof 평균이 가장 높은 것)은 이 표를 계산하기 전에 정했다. 단일과 전진 선택+편향의 시드 0 oof 값은 그 전에 `ensemble.py` 출력으로 본 상태였고, 단순 평균은 보지 않았다. 원래 계획에는 전진 선택만 있었고 단순 평균은 이번에 넣은 후보다.
- 후보 차이(0.005 안팎)는 겹 나누기 흔들림과 비슷한 크기라 단순 평균이 확실히 낫다고 말할 수는 없다. 편향 보정은 세 경우 모두 oof를 올리지 못했다.
- 평가 시점(epoch)은 val 전체로 골랐으므로 표의 값은 그만큼 낙관적이다.
- 최종 구성 클래스별 val F1: 중립 .613·행복 .735·슬픔 .653·분노 .519·놀람 .511·공포 .522·혐오 .481, 정확도 0.619.
- 혼동(행=GPT-4o 라벨): 슬픔→중립 271·중립→슬픔 230·행복→중립 163·분노→중립 149·중립→행복 139. 오류 2,000건 중 1,335건(66.8%)이 중립과 다른 감정 사이다. 재현율은 혐오 0.436·공포 0.449·분노 0.482·놀람 0.486이 낮다.
- 라이선스: 최종 구성은 kanana 두 모델(Apache-2.0)뿐이다. KLUE RoBERTa-large는 R1·R2 비교 실행(8개)에만 쓰였고 최종 구성에는 없다. JIT 말뭉치는 어느 실행에도 쓰지 않았다(학습 자료는 train.jsonl 하나).
- 입력 겹침: 제주어 문장은 val·test와 train이 겹치지 않는다. 표준어 열로 보면 공백 정규화 뒤 val 4건·test 18건이 train에도 있다(제주어 문장이 다르고 표준어 번역이 같은 경우). 전체의 0.1~0.2%라 분할을 바꾸지 않고 적어 둔다.

## 0.84와의 차이

- 두 회차를 돌고 val 최고는 단일 0.569, 최종 구성 0.576(test 0.593)이다. 목표 0.84와 val 기준 약 0.26 떨어져 있고, R1에서 R2·R3로 오른 폭은 0.01~0.02다.
- 0.84는 누수 있는 행 단위 분할에서 나온 값이다. 원 저장소 재현 코드의 절차·시드로 다시 나눈 행 단위 분할에서 test 행의 70.4%가 train에도 있는 문장이었고, 이 분할로 재현 코드를 다시 돌린 앙상블 0.8393에서 train에 같은 문장이 있는 test 행의 정확도는 0.970, 없는 행은 0.561이었다(README, `reports/leakage.md`, `reports/diagnostics/row_split_seen_unseen.md`). 문장 단위 분할에는 이 겹침이 없다.
- GPT-4o 라벨과 독립 재라벨(사람이 아니라 Claude Opus 5.5가 GPT-4o 라벨을 보지 않고 붙인 것)의 일치는 40.1%, κ 0.300이다. 라벨 경계가 크게 흔들려 문장 단위 분할로는 0.84에 닿지 못할 수 있다. 두 회차의 결과도 0.84에 가깝지 않았다. 천장이 어디인지는 재지 않았다.
