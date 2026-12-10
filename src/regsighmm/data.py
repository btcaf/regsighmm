from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MERGED = "merged"
COLUMNS = ["Patient", "Chromosome", "Start Position", "SBS_96"]


@dataclass
class Signatures:
    names: list[str]
    channels: pd.Index    # the 96 SBS channel labels, in matrix column order
    matrix: np.ndarray    # (S, M)


@dataclass
class Group: # the unit a model is fit to: one patient or the merged cohort
    obs: dict[str, np.ndarray]   # chromosome -> int64 channel indices, position-sorted
    mutations: pd.DataFrame      # the same mutations, rows in the same order as `obs`

    @property
    def n_obs(self) -> int:
        return sum(len(o) for o in self.obs.values())


def load_signatures(path: Path, signature_ids: list[str] | None = None) -> Signatures:
    df = pd.read_csv(path, sep="\t", index_col=0)
    if signature_ids:
        df = df[signature_ids]
    return Signatures(names=list(df.columns), channels=df.index, matrix=df.to_numpy(dtype=np.float64).T)


def load_groups(
    path: Path,
    channels: pd.Index,
    mode: str,
    patients: str | list[str] = "all",
    exclude_chromosomes: Sequence[str] = (),
) -> dict[str, Group]:
    # Chromosome must be read as str: with mixed int/str chunks, groupby produces
    # duplicate keys (3 and '3') for some patients.
    data = pd.read_csv(path, sep="\t", usecols=COLUMNS, dtype={"Chromosome": str})
    data = data.loc[~data["Chromosome"].isin(list(exclude_chromosomes))]
    if patients != "all":
        missing = set(patients) - set(data["Patient"])
        if missing:
            raise ValueError(f"Patients not in data: {sorted(missing)}")
        data = data.loc[data["Patient"].isin(list(patients))]

    codes = channels.get_indexer(pd.Index(data["SBS_96"]))
    if (codes < 0).any():
        bad = data.loc[codes < 0, "SBS_96"].unique()[:5]
        raise ValueError(f"SBS_96 values not in the signature file, e.g. {list(bad)}")
    data = data.assign(channel=codes.astype(np.int64))

    if mode == "patient":
        data = data.sort_values(["Patient", "Chromosome", "Start Position"], kind="mergesort")
        return {str(p): _group(d) for p, d in data.groupby("Patient", sort=True)}
    if mode == "merged":
        # All patients concatenated per chromosome. Ties in position keep file order.
        data = data.sort_values(["Chromosome", "Start Position"], kind="mergesort")
        return {MERGED: _group(data)}
    raise ValueError(f'mode must be "patient" or "merged", got {mode!r}')


def _group(df: pd.DataFrame) -> Group:
    obs = {str(chrom): d["channel"].to_numpy() for chrom, d in df.groupby("Chromosome", sort=True)}
    # Re-order rows to match the concatenation of `obs` (chromosome order of groupby).
    mutations = pd.concat([d for _, d in df.groupby("Chromosome", sort=True)]).drop(columns="channel")
    return Group(obs=obs, mutations=mutations.reset_index(drop=True))
