from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from regsighmm.model import RegSigHMM

FULL = "full"


# --------------------------------------------------------------------------- fitting

@dataclass(frozen=True)
class Job:
    group: str
    n_regions: int
    cells: tuple[tuple[str, int], ...]   # (fold, task_id); fold is a chromosome or FULL
    name: str


def make_jobs(obs_by_group: dict[str, dict[str, np.ndarray]], config: dict, per_cell: bool) -> list[Job]:
    jobs: list[tuple[float, Job]] = []
    for group, obs in obs_by_group.items():
        n_total = sum(len(o) for o in obs.values())
        cells = [(c, t) for c in obs for t in range(config["n_restarts"])]
        cells += [(FULL, t) for t in range(config["n_restarts_full"])]
        for R in config["n_regions"]:
            if per_cell:
                for fold, task in cells:
                    jobs.append((R * n_total, Job(group, R, ((fold, task),), f"{fold}_task{task}")))
            else:
                jobs.append((R * n_total * len(cells), Job(group, R, tuple(cells), "all")))
    jobs.sort(key=lambda x: -x[0])
    return [j for _, j in jobs]


def run_cell(obs: dict[str, np.ndarray], signatures: np.ndarray, n_regions: int,
             fold: str, task_id: int, config: dict) -> dict[str, Any]:
    train = [o for c, o in obs.items() if c != fold]
    heldout = [] if fold == FULL else [obs[fold]]
    n_train = sum(len(o) for o in train)
    seed = config["seed"] + task_id   # same seed across folds and R

    model = RegSigHMM(signatures, n_regions, seed)
    tr = config["train"]
    fit = model.fit(train, n_iter=tr["n_iterations"], tol=tr["tol_per_obs"] * n_train, patience=tr["patience"])

    record: dict[str, Any] = {
        "n_regions": n_regions,
        "fold": fold,
        "task_id": task_id,
        "seed": seed,
        "n_train_obs": n_train,
        "n_heldout_obs": sum(len(o) for o in heldout),
        **fit,
        "heldout_ll": float(sum(model.log_likelihood(heldout))) if heldout else None,
    }
    if fold == FULL:
        record["params"] = model.get_params()
    return record


# --------------------------------------------------------------------------- selection

def paired_se(d: np.ndarray) -> float:
    k = len(d)
    return float(np.sqrt(k) * np.std(d, ddof=1)) if k > 1 else 0.0


def select_one_se(cv_cells: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    folds = sorted(cv_cells["fold"].unique())

    finite = cv_cells[np.isfinite(cv_cells["heldout_ll"].astype(float))]
    med = finite.pivot_table(index="n_regions", columns="fold", values="heldout_ll",
                             aggfunc="median").reindex(columns=folds)
    complete = med.dropna()
    dropped = sorted(set(cv_cells["n_regions"]) - set(complete.index))

    m = dict(zip(complete.index.astype(int).tolist(), complete.to_numpy(dtype=float)))
    cv = {R: float(v.sum()) for R, v in m.items()}
    r_star = max(cv, key=lambda R: cv[R])
    se = {R: paired_se(m[R] - m[r_star]) for R in m}
    r_1se = min(R for R in m if cv[R] >= cv[r_star] - se[R])

    table = pd.DataFrame({
        "n_regions": list(m),
        "cv": [cv[R] for R in m],
        "se": [se[R] for R in m],
        "delta_vs_best": [cv[R] - cv[r_star] for R in m],
    })
    summary = {"r_1se": r_1se, "r_argmax": r_star, "n_folds": len(folds), "dropped_n_regions": dropped}
    return table, summary
