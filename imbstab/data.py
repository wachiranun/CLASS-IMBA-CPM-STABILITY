"""GUSTO-I loading and minimum-overlap stratified subsampling (v6).

No post-draw Kolmogorov-Smirnov selection is performed (§4). For each sample
size n < 40,830, S stratified development samples are drawn separately within
events and non-events using balanced blocks so every patient appears
floor(S*n/N) or ceil(S*n/N) times, minimizing mean pairwise overlap.
"""

import numpy as np
import pandas as pd

from . import config


def load_gusto() -> pd.DataFrame:
    """Load the analysis columns of GUSTO-I (cached as parquet for speed)."""
    cache = config.DEV_SAMPLE_DIR / "gusto_full.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        return df.reset_index(drop=True)
    df = pd.read_excel(config.DATA_FILE)
    data = df[config.PREDICTORS + [config.OUTCOME]].copy().reset_index(drop=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(cache, index=False)
    return data


def balanced_blocks(pool, size: int, S: int, rng: np.random.Generator) -> list[np.ndarray]:
    """S blocks of `size` distinct ids; every id is used floor or ceil of
    S*size/len(pool) times."""
    pool = np.asarray(pool)
    if size > pool.size:
        raise ValueError("block larger than pool")
    queue = rng.permutation(pool)
    out = []
    for _ in range(S):
        if queue.size >= size:
            block, queue = queue[:size], queue[size:]
        else:
            head = queue
            rest = rng.permutation(np.setdiff1d(pool, head, assume_unique=True))
            need = size - head.size
            block = np.concatenate([head, rest[:need]])
            queue = rng.permutation(
                np.setdiff1d(pool, rest[:need], assume_unique=True)
            )
        out.append(block)
    return out


def draw_min_overlap_stratified(
    y,
    n: int,
    S: int,
    n_events: int,
    seed,
) -> list[np.ndarray]:
    """Return S index arrays of size n, each with n_events events, with
    minimum mean pairwise overlap."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    ev = balanced_blocks(np.flatnonzero(y == 1), n_events, S, rng)
    ne = balanced_blocks(np.flatnonzero(y == 0), n - n_events, S, rng)
    return [np.sort(np.concatenate([a, b])) for a, b in zip(ev, ne)]


def overlap_matrix(samples: list[np.ndarray], N: int) -> np.ndarray:
    """S x S matrix: fraction of sample s that is shared with sample t."""
    S, n = len(samples), len(samples[0])
    M = np.zeros((S, N), dtype=np.int32)
    for s, idx in enumerate(samples):
        M[s, idx] = 1
    return (M @ M.T) / n


def prepare_all_samples(
    sample_plan: dict[int, int] | None = None,
    master_seed: int = config.MASTER_SEED,
    save_to_disk: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate all development samples, manifest, and overlap summaries.

    Returns (subsample_manifest_df, overlap_summary_df).
    """
    plan = sample_plan if sample_plan is not None else config.SAMPLE_PLAN
    full = load_gusto()
    y = full[config.OUTCOME].to_numpy()
    N = len(full)
    ev_mask = y == 1
    ne_mask = y == 0

    manifest_parts = []
    overlap_rows = []

    if save_to_disk:
        config.DEV_SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
        (config.RESULTS_DIR / "overlap_matrices").mkdir(parents=True, exist_ok=True)

    for size in sorted(plan.keys()):
        S = int(plan[size])
        n_ev = config.N_EVENTS[size]
        if size >= N:
            samples = [np.arange(N, dtype=np.int64)]
            size_seed_str = "full_cohort"
        else:
            seed_seq = np.random.SeedSequence([master_seed, size])
            samples = draw_min_overlap_stratified(y, size, S, n_ev, seed_seq)
            size_seed_str = f"SeedSequence([{master_seed}, {size}])"

        # Save each development sample and collect manifest entries
        for sid, idx in enumerate(samples, start=1):
            idx = np.asarray(idx, dtype=np.int64)
            dev_df = full.iloc[idx].copy().reset_index(drop=True)
            dev_df.insert(0, "row_id", idx.astype(np.int32))
            if save_to_disk:
                out_path = config.DEV_SAMPLE_DIR / f"dev_n{size}_s{sid}.parquet"
                dev_df.to_parquet(out_path, index=False)

            manifest_parts.append(
                pd.DataFrame(
                    {
                        "n": np.full(len(idx), size, dtype=np.int32),
                        "size": np.full(len(idx), size, dtype=np.int32),
                        "subsample_id": np.full(len(idx), sid, dtype=np.int16),
                        "row_id": idx.astype(np.int32),
                        "outcome": y[idx].astype(np.int8),
                        "master_seed": master_seed,
                        "size_seed": size_seed_str,
                    }
                )
            )

        # Patient usage counts across the S samples
        usage = np.zeros(N, dtype=np.int32)
        for idx in samples:
            usage[idx] += 1

        if S >= 2:
            rho_mat = overlap_matrix(samples, N)
            if save_to_disk:
                labels = [f"s{s}" for s in range(1, S + 1)]
                pd.DataFrame(rho_mat, index=labels, columns=labels).to_csv(
                    config.RESULTS_DIR / "overlap_matrices" / f"overlap_n{size}.csv"
                )
            off_diag = rho_mat[~np.eye(S, dtype=bool)]
            rho_bar = float(np.mean(off_diag))
            rho_min = float(np.min(off_diag))
            rho_max = float(np.max(off_diag))
        else:
            rho_bar = 0.0
            rho_min = 0.0
            rho_max = 0.0

        sd_factor = float(np.sqrt(1.0 - rho_bar))
        se_mult = (
            float(np.sqrt((1.0 + (S - 1) * rho_bar) / S))
            if S >= 2
            else float("nan")
        )
        overlap_rows.append(
            {
                "size": size,
                "n": size,
                "n_samples": S,
                "n_events_per_sample": n_ev,
                "rho_bar": rho_bar,
                "rho_min": rho_min,
                "rho_max": rho_max,
                "sd_adjust_denom": sd_factor,
                "se_multiplier": se_mult,
                "usage_min": int(usage.min()),
                "usage_max": int(usage.max()),
                "usage_events_min": int(usage[ev_mask].min()),
                "usage_events_max": int(usage[ev_mask].max()),
                "usage_nonevents_min": int(usage[ne_mask].min()),
                "usage_nonevents_max": int(usage[ne_mask].max()),
            }
        )

    manifest_df = pd.concat(manifest_parts, ignore_index=True)
    overlap_df = pd.DataFrame(overlap_rows)

    if save_to_disk:
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        manifest_df.to_csv(config.RESULTS_DIR / "subsample_manifest.csv", index=False)
        overlap_df.to_csv(config.RESULTS_DIR / "overlap_summary.csv", index=False)

    return manifest_df, overlap_df


def dev_sample_path(size: int, subsample_id: int):
    return config.DEV_SAMPLE_DIR / f"dev_n{size}_s{subsample_id}.parquet"


def get_development_sample(
    size: int, subsample_id: int
) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) with clean RangeIndex(0, n) for a (size, subsample_id)."""
    cache = dev_sample_path(size, subsample_id)
    if not cache.exists():
        raise FileNotFoundError(
            f"Development sample cache not found: {cache}. "
            "Run `python scripts/prepare_data.py` first."
        )
    sample = pd.read_parquet(cache).reset_index(drop=True)
    return sample[config.PREDICTORS], sample[config.OUTCOME]
