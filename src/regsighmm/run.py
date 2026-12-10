import argparse
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from regsighmm.cv import FULL, Job, make_jobs, run_cell, select_one_se
from regsighmm.data import MERGED, Group, load_groups, load_signatures
from regsighmm.model import RegSigHMM

log = logging.getLogger("regsighmm")
PATH_KEYS = ("data_file", "signature_file", "output_dir")


# --------------------------------------------------------------------------- setup

def load_config(path: Path) -> dict[str, Any]:
    with open(path) as f:
        config = yaml.safe_load(f)
    for key in PATH_KEYS:   # relative paths are relative to the config file
        config[key] = str((path.parent / config[key]).resolve())
    if config["mode"] not in ("patient", MERGED):
        raise ValueError(f'mode must be "patient" or "merged", got {config["mode"]!r}')
    if config["n_restarts"] < 1 or config["n_restarts_full"] < 1:
        raise ValueError("n_restarts and n_restarts_full must both be >= 1")
    return config


def setup_logging(run_dir: Path) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "run.log")):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    log.setLevel(logging.INFO)


def prepare(config: dict) -> tuple[np.ndarray, dict[str, Group]]:
    sigs = load_signatures(Path(config["signature_file"]), config.get("signature_ids"))
    groups = load_groups(Path(config["data_file"]), sigs.channels, config["mode"],
                         config.get("patients", "all"), config.get("exclude_chromosomes", []))
    too_few = [g for g, grp in groups.items() if len(grp.obs) < 2]
    if too_few:
        log.warning(f"Skipping {len(too_few)} group(s) with mutations on <2 chromosomes "
                    f"(LOCO needs 2): {too_few}")
    groups = {g: grp for g, grp in groups.items() if g not in too_few}
    log.info(f"{len(groups)} group(s), {len(sigs.names)} signatures: {sigs.names}")
    return sigs.matrix, groups


# --------------------------------------------------------------------------- workers

_worker: dict[str, Any] = {}


def _worker_init(obs_by_group, signatures, config) -> None:
    _worker.update(obs_by_group=obs_by_group, signatures=signatures, config=config)


def job_path(run_dir: Path, job: Job) -> Path:
    return run_dir / "cells" / job.group / f"R{job.n_regions}" / f"{job.name}.json"


def _run_job(job: Job, run_dir: Path) -> Job:
    obs = _worker["obs_by_group"][job.group]
    records = [
        {"group": job.group, **run_cell(obs, _worker["signatures"], job.n_regions, fold, task, _worker["config"])}
        for fold, task in job.cells
    ]
    path = job_path(run_dir, job)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(records))
    os.replace(tmp, path)   # a crash can't leave a partial file that --resume would trust
    return job


def fit_all(run_dir: Path, config: dict, signatures: np.ndarray, groups: dict[str, Group]) -> None:
    obs_by_group = {g: grp.obs for g, grp in groups.items()}
    jobs = make_jobs(obs_by_group, config, per_cell=config["mode"] == MERGED)
    todo = [j for j in jobs if not job_path(run_dir, j).exists()]
    log.info(f"{len(todo)} of {len(jobs)} jobs to run")
    with ProcessPoolExecutor(config["n_workers"], initializer=_worker_init,
                             initargs=(obs_by_group, signatures, config)) as pool:
        futures = [pool.submit(_run_job, j, run_dir) for j in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            job = fut.result()
            log.info(f"[{i}/{len(todo)}] {job.group} R={job.n_regions} {job.name}")


# --------------------------------------------------------------------------- aggregation

def aggregate(run_dir: Path, config: dict, signatures: np.ndarray, groups: dict[str, Group]) -> None:
    records = [r for p in sorted((run_dir / "cells").glob("*/R*/*.json")) for r in json.loads(p.read_text())]
    cells = pd.DataFrame(records)
    cells.drop(columns="params").to_csv(run_dir / "cells.csv", index=False)

    expected = {g: len(grp.obs) * config["n_restarts"] + config["n_restarts_full"] for g, grp in groups.items()}
    by_region: list[pd.DataFrame] = []
    selection: list[dict] = []
    for group_key, gcells in cells.groupby("group", sort=True):
        group = str(group_key)
        counts = gcells.groupby("n_regions").size()
        if group not in expected or (counts < expected[group]).any() or len(counts) < len(config["n_regions"]):
            log.warning(f"{group}: incomplete cells, skipped")
            continue

        table, summary = select_one_se(gcells.loc[gcells["fold"] != FULL])
        by_region.append(table.assign(group=group))

        gdir = run_dir / "groups" / group
        gdir.mkdir(parents=True, exist_ok=True)
        best: dict[int, dict] = {}
        for rec in gcells.loc[gcells["fold"] == FULL].to_dict("records"):
            R = int(rec["n_regions"])
            if R not in best or rec["train_ll"] > best[R]["train_ll"]:
                best[R] = rec
        for R, rec in sorted(best.items()):
            with open(gdir / f"R{R}.yml", "w") as f:
                yaml.safe_dump({"n_regions": R, "task_id": int(rec["task_id"]), "train_ll": float(rec["train_ll"]),
                                **rec["params"]}, f)

        R = summary["r_1se"]
        model = RegSigHMM.from_params(best[R]["params"], signatures)
        grp = groups[group]
        paths = model.predict(list(grp.obs.values()))
        grp.mutations.assign(region=np.concatenate(paths)).to_csv(
            gdir / "decoded.tsv.gz", sep="\t", index=False)

        selection.append({"group": group, "n_obs": grp.n_obs, "n_chromosomes": len(grp.obs),
                          "r_1se": R, "r_argmax": summary["r_argmax"],
                          "dropped_n_regions": summary["dropped_n_regions"] or None})

    pd.concat(by_region)[["group", "n_regions", "cv", "se", "delta_vs_best"]].to_csv(
        run_dir / "cv_by_region.csv", index=False)
    sel = pd.DataFrame(selection)
    sel.to_csv(run_dir / "selection.csv", index=False)
    log.info("1-SE picks: " + ", ".join(f"R={r}: {n}" for r, n in sel["r_1se"].value_counts().sort_index().items()))


# --------------------------------------------------------------------------- CLI

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("config", nargs="?", type=Path, help="config file for a new run")
    action.add_argument("--resume", type=Path, metavar="RUN_DIR")
    action.add_argument("--aggregate-only", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()

    if args.config:
        config = load_config(args.config)
        run_dir = Path(config["output_dir"]) / datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir.mkdir(parents=True)
        with open(run_dir / "config.yml", "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)
    else:
        run_dir = args.resume or args.aggregate_only
        with open(run_dir / "config.yml") as f:
            config = yaml.safe_load(f)

    setup_logging(run_dir)
    log.info(f"Run directory: {run_dir}")
    signatures, groups = prepare(config)
    if not args.aggregate_only:
        fit_all(run_dir, config, signatures, groups)
    aggregate(run_dir, config, signatures, groups)


if __name__ == "__main__":
    main()
