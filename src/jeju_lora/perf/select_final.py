"""R3: 저장된 val 로짓만으로 최종 구성을 고른다 (GPU 불필요, test 로짓·라벨은 읽지 않는다).

후보와 규칙은 이 표를 계산하기 전에 아래로 고정했다.
- 후보: 단일 최고, 전진 선택 앙상블(R1+R2 전체에서), LLM 실행 전부의 단순 평균. 각각 편향 없음/있음.
- 점수: val 5겹 oof macro-F1을 겹 나누기 시드 0~9로 반복한 평균. 실행 고르기·가중치·편향을 모두
  4겹에서 정하고 남은 겹에 적용한다. (평가 시점(epoch)만은 val 전체로 고른 값이라 조금 낙관적이다.)
- 점수가 가장 높은 후보를 val 전체로 다시 맞춘 것이 최종 처방(recipe)이다(test 적용은 final.py).

  python -m jeju_lora.perf.select_final runs/perf/r1/* runs/perf/r2/* \
      --out reports/perf_loop/r3_select.json --recipe reports/perf_loop/final_recipe.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from jeju_lora.labels import LABEL_NAMES, NUM_LABELS
from jeju_lora.perf.ensemble import (
    fit_bias,
    folds,
    greedy_ensemble,
    load_run,
    macro_f1,
    per_class_f1,
    run_logp,
)

KINDS = ("single", "greedy", "llm_mean")


def fit(kind: str, bias: bool, members: list, y: np.ndarray, is_llm: np.ndarray):
    """(가중치, 편향)을 주어진 표본에서 정한다."""
    if kind == "greedy":
        return greedy_ensemble(members, y, bias=bias)
    if kind == "single":
        w = np.zeros(len(members))
        w[int(np.argmax([macro_f1(y, m.argmax(-1)) for m in members]))] = 1.0
    else:
        w = is_llm / is_llm.sum()
    b = fit_bias(blend(w, members), y) if bias else np.zeros(NUM_LABELS)
    return w, b


def blend(w: np.ndarray, members: list) -> np.ndarray:
    return sum(wi * m for wi, m in zip(w, members, strict=True) if wi > 0)


def oof_f1(kind: str, bias: bool, members: list, y: np.ndarray, is_llm: np.ndarray, seed: int):
    pred = np.empty(len(y), dtype=int)
    for f in folds(y, seed=seed):
        mask = np.ones(len(y), bool)
        mask[f] = False
        w, b = fit(kind, bias, [m[mask] for m in members], y[mask], is_llm)
        pred[f] = (blend(w, [m[f] for m in members]) + b).argmax(-1)
    return macro_f1(y, pred)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", help="train_cls 출력 폴더들")
    p.add_argument("--out", required=True)
    p.add_argument("--recipe", required=True)
    p.add_argument("--seeds", type=int, default=10)
    args = p.parse_args()

    runs = [r for r in (load_run(x) for x in args.runs) if r is not None]
    y = runs[0]["val_label"]
    if any(not np.array_equal(r["val_row_id"], runs[0]["val_row_id"]) for r in runs):
        raise ValueError("실행마다 val 순서가 다르다")
    members = [run_logp(r, "best") for r in runs]
    is_llm = np.array([r["meta"]["args"]["arch"] == "llm" for r in runs], dtype=float)

    rows, best = {}, None
    for kind in KINDS:
        for bias in (False, True):
            name = kind + ("_bias" if bias else "")
            scores = [oof_f1(kind, bias, members, y, is_llm, s) for s in range(args.seeds)]
            w, b = fit(kind, bias, members, y, is_llm)
            pred = (blend(w, members) + b).argmax(-1)
            rows[name] = {
                "val_f1_oof_mean": round(float(np.mean(scores)), 4),
                "val_f1_oof_min": round(min(scores), 4),
                "val_f1_oof_max": round(max(scores), 4),
                "val_f1_insample": round(macro_f1(y, pred), 4),
                "weights": {
                    r["name"]: round(float(v), 4) for r, v in zip(runs, w, strict=True) if v > 0
                },
                "bias": [round(float(v), 3) for v in b],
            }
            if best is None or np.mean(scores) > best[0]:
                best = (np.mean(scores), name, w, b, pred)

    _, name, w, b, pred = best
    cm = np.bincount(y * NUM_LABELS + pred, minlength=NUM_LABELS**2).reshape(NUM_LABELS, -1)
    out = {
        "n_val": int(len(y)),
        "n_runs": len(runs),
        "fold_seeds": args.seeds,
        "candidates": rows,
        "chosen": name,
        "chosen_val_f1_per_class": per_class_f1(y, pred),
        "chosen_confusion": {"labels": [LABEL_NAMES[i] for i in range(NUM_LABELS)]}
        | {"rows_gold_cols_pred": cm.tolist()},
    }
    recipe = {
        "name": name,
        "members": [
            {"dir": r["dir"], "eval_index": int(r["meta"]["best_index"]), "weight": float(wi)}
            for r, wi in zip(runs, w, strict=True)
            if wi > 0
        ],
        "bias": [float(v) for v in b],
    }
    for path, obj in ((args.out, out), (args.recipe, recipe)):
        Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
