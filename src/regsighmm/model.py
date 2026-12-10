from typing import Any

import numpy as np

from regsighmm.kernels import _counts_from_gamma, e_step, joint_viterbi, viterbi


class RegSigHMM:
    def __init__(self, signatures: np.ndarray, n_regions: int, seed: int) -> None:
        self.signatures = np.ascontiguousarray(signatures, dtype=np.float64)  # (S, M)
        self.n_regions = n_regions
        self.n_signatures, self.n_mutations = self.signatures.shape

        rng = np.random.default_rng(seed)
        trans = rng.random((n_regions, n_regions))
        self.transitions = trans / trans.sum(axis=1, keepdims=True)  # (R, R)
        self.emissions = rng.dirichlet([0.5] * self.n_signatures, size=n_regions)  # (R, S)
        self.start_prob = rng.dirichlet([0.5] * n_regions)  # (R,)
        self._update_mutation_emissions()

    def _update_mutation_emissions(self) -> None:
        self.mutation_emissions = self.emissions @ self.signatures  # (R, M)

    # ------------------------------------------------------------------ EM

    def expectation_step(self, observations: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        R, S, M = self.n_regions, self.n_signatures, self.n_mutations
        trans_counts = np.zeros((R, R))
        start_counts = np.zeros(R)
        gamma = np.zeros((R, M))
        log_prob = 0.0
        for obs in observations:
            log_prob += e_step(obs, self.transitions, self.start_prob, self.mutation_emissions,
                               gamma, trans_counts, start_counts)

        # gamma is summed over all sequences, so the conversion to (R, S) counts runs
        # once per iteration rather than once per sequence.
        with np.errstate(divide="ignore"):
            log_full = np.log(self.mutation_emissions)
            log_emis = np.log(self.emissions)
            log_sigs = np.log(self.signatures)
        emission_counts = np.zeros((R, S))
        _counts_from_gamma(gamma, log_full, log_emis, log_sigs, emission_counts, np.zeros((S, M)))
        return trans_counts, start_counts, emission_counts, log_prob

    def maximization_step(self, trans_counts: np.ndarray, start_counts: np.ndarray,
                          emission_counts: np.ndarray) -> None:
        self.transitions = trans_counts / np.clip(trans_counts.sum(axis=1, keepdims=True), 1e-9, None)
        self.start_prob = start_counts / start_counts.sum()
        self.emissions = emission_counts / np.clip(emission_counts.sum(axis=1, keepdims=True), 1e-9, None)
        self._update_mutation_emissions()

    def fit(self, observations: list[np.ndarray], n_iter: int, tol: float, patience: int) -> dict[str, Any]:
        observations = [np.ascontiguousarray(o, dtype=np.int64) for o in observations]
        history: list[float] = []
        converged = False
        for i in range(n_iter):
            trans_counts, start_counts, emission_counts, ll = self.expectation_step(observations)
            history.append(ll)
            self.maximization_step(trans_counts, start_counts, emission_counts)
            if i >= patience and ll - history[i - patience] < tol:
                converged = True
                break
        # one extra E-step so `train_ll` belongs to the returned parameters
        train_ll = self.expectation_step(observations)[-1]
        return {"iterations": len(history), "converged": converged, "train_ll": float(train_ll)}

    # ------------------------------------------------------------------ inference / decoding

    def log_likelihood(self, observations: list[np.ndarray]) -> list[float]:
        R, M = self.n_regions, self.n_mutations
        out = []
        for obs in observations:
            if len(obs) == 0:
                out.append(0.0)
                continue
            out.append(float(e_step(np.ascontiguousarray(obs, dtype=np.int64),
                                    self.transitions, self.start_prob, self.mutation_emissions,
                                    np.zeros((R, M)), np.zeros((R, R)), np.zeros(R))))
        return out

    def predict(self, observations: list[np.ndarray]) -> list[np.ndarray]:
        with np.errstate(divide="ignore"):
            log_emit = np.log(self.mutation_emissions)
            log_trans = np.log(self.transitions)
            log_start = np.log(self.start_prob)
        return [viterbi(np.ascontiguousarray(o, dtype=np.int64), log_trans, log_emit, log_start)
                for o in observations]

    def predict_joint(self, observations: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        with np.errstate(divide="ignore"):
            log_T = np.log(self.transitions)
            log_E = np.log(self.emissions)
            log_sig = np.log(self.signatures)
            log_pi = np.log(self.start_prob)
        return [joint_viterbi(np.ascontiguousarray(o, dtype=np.int64), log_T, log_E, log_sig, log_pi)
                for o in observations]

    # ------------------------------------------------------------------ params I/O

    def get_params(self) -> dict[str, list]:
        return {
            "transitions": self.transitions.tolist(),
            "start_prob": self.start_prob.tolist(),
            "emissions": self.emissions.tolist(),
        }

    @classmethod
    def from_params(cls, params: dict[str, list], signatures: np.ndarray) -> "RegSigHMM":
        self = cls.__new__(cls)
        self.signatures = np.ascontiguousarray(signatures, dtype=np.float64)
        self.n_signatures, self.n_mutations = self.signatures.shape
        self.transitions = np.asarray(params["transitions"], dtype=np.float64)
        self.start_prob = np.asarray(params["start_prob"], dtype=np.float64)
        self.emissions = np.asarray(params["emissions"], dtype=np.float64)
        self.n_regions = self.transitions.shape[0]
        self._update_mutation_emissions()
        return self
