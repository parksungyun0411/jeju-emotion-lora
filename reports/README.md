# reports

이 폴더의 결과 파일은 스크립트가 만든다(`perf_loop/LEDGER.md`는 손으로 쓴 장부). GPU 결과는 Colab T4(2026-10-15)와 Kaggle T4(2026-10-16, 10-23, 성능 반복은 10-28, 11-12)에서 쟀다
(절차·버전·문제는 [docs/colab_t4.md](../docs/colab_t4.md), [docs/kaggle_t4.md](../docs/kaggle_t4.md)).
평가는 문장 단위 분할 test 10,496건이다. 원 행 단위 분할 값은 태그 끝에 `_row`가 붙는다.
`RESULTS.md` 행 이름의 '원 코드'는 원 저장소의 재현 코드 `src/jeju_kr_bert.py`다(발표 때 코드는 남아 있지 않다).

| 경로 | 만드는 명령 | 내용 |
|---|---|---|
| `split_manifest*.json` | `make split`, `make split-sentence` | 분할 크기, 감정별 test 건수, row_id 해시 (텍스트 없음) |
| `leakage.{md,json}` | `make leakage` | 원 행 단위 분할의 중복 문장 누수, 문장 단위 분할에서 표기만 다른 겹침 |
| `metrics/{tag}.json` | `scripts/colab_t4.sh baseline·eval`, `python -m jeju_lora.encoder_eval`(`encoder_*`), `python -m jeju_lora.perf.final`(`perf_best`, 한 번만 채점) | macro-F1·정확도·파싱 실패율·혼동행렬 (GPT-4o 라벨 / 독립 재라벨), 분할·정밀도·백엔드 |
| `throughput/{tag}.json` | `scripts/colab_t4.sh eval·bench-encoder` | 건/s, 지연 p50·p95·p99, 동시 요청 수, GPU, 정밀도 |
| `train/{model}.json` | `scripts/colab_t4.sh train`이 쓴 `outputs/lora/{model}/train_summary.json`의 사본 | 학습 설정, 학습 표본 수, 학습 시간, 손실 곡선 |
| `diagnostics/row_split_seen_unseen.{md,json}` | `make unseen-eval` | 원 행 단위 분할 test를 train에 있는/없는 문장으로 나눈 정확도·감정별 재현율 |
| `diagnostics/compare_{A}__{B}.json` | `make compare A=… B=…` | 두 구성의 macro-F1 차이와 부트스트랩 95% 구간 |
| `diagnostics/midm_template.md` | 문서 안의 스크립트 | Midm 학습이 막힌 원인을 잰 기록 |
| `diagnostics/qwen3_fp16.{md,json}` | 문서 안의 스크립트 (json은 그 출력) | Qwen3-4B fp16 평가값 검증과 AWQ fp16 보정 실패 원인 |
| `perf_loop/LEDGER.md` | 손으로 쓴 장부 | 성능 반복의 원칙·가설·실행별 val 점수·최종 구성 선택·GPU 시간 |
| `perf_loop/{r1,r2,r12}_val.json` | `python -m jeju_lora.perf.ensemble` | 회차별 val macro-F1, 편향 보정, 전진 선택 앙상블 (r12는 R1+R2) |
| `perf_loop/r3_select.json`, `final_recipe.json` | `python -m jeju_lora.perf.select_final` | 앙상블 후보 6개의 val 비교와 고정한 최종 구성 |
| `RESULTS.md` | `make report` | 위 파일을 모은 표와 $/100만 건 |

`metrics/*.json`의 `machine_label`은 GPT-4o 라벨로, `relabel`은 **사람이 아니라 Claude Opus 5.5가** GPT-4o 라벨을 보지 않고 붙인 독립 재라벨 277건으로 잰 점수다.
`relabel`이 null이면 재라벨로 재지 않은 실행이다. 사람 평가 점수는 없다.

`RESULTS.md`는 손으로 고치지 않는다. 파일이 없는 칸은 '측정 전', `configs/report.yaml`에 `not_run` 사유가 적힌 행은
'측정 안 함'으로 나온다. 독립 재라벨 열은 `make rescore GOLD=reviews/relabel_claude/gold.jsonl`로 다시 계산한다. 재라벨을 붙인 방법은 [reviews/README.md](../reviews/README.md)에 있다.

`metrics/`·`throughput/`·`train/` 아래 `_invalid_swapped_names/`는 감정 1·2의 이름이 뒤바뀐 코드(904cdb5에서 정정)로 만든 결과다. 프롬프트·학습 정답의 감정 이름이 틀렸으므로 결과로 쓰지 않는다(손실 곡선은 참고용).
