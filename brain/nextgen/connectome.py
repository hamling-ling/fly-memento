"""Load, subsample, and shuffle the MaleCNS mushroom-body wiring."""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_NAME = "malecns_mb_v1.npz"


def data_candidates() -> list[Path]:
    """Checkout ``data/`` and the copies a UNO Q deploy may place beside ``brain/``."""
    here = Path(__file__).resolve()
    return [
        ROOT / "data" / DATA_NAME,
        here.parents[2] / "data" / DATA_NAME,
        here.parents[1] / "data" / DATA_NAME,
        here.parent / "data" / DATA_NAME,
        Path.cwd() / "data" / DATA_NAME,
    ]


def find_data(path: Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    seen: set[Path] = set()
    for candidate in data_candidates():
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if candidate.is_file():
            return candidate
    return data_candidates()[0]


DATA = find_data()


def load_raw(path: Path | None = None) -> dict:
    path = find_data() if path is None else Path(path)
    if not path.exists():
        searched = ", ".join(str(item) for item in data_candidates())
        raise FileNotFoundError(
            f"{path} is missing. Searched {searched}. "
            "Run python3 -m brain.nextgen.extract_malecns"
        )
    raw = np.load(path, allow_pickle=True)
    return {key: raw[key] for key in raw.files}


def _index_map(bodies: np.ndarray) -> dict[int, int]:
    return {int(b): i for i, b in enumerate(bodies)}


def subsample_kc(raw: dict, n_kc: int | None, seed: int = 0) -> np.ndarray:
    """Keep KC type and side proportions. ``n_kc=None`` keeps every KC."""
    n_all = len(raw["kc_body"])
    if n_kc is None or n_kc >= n_all:
        return np.arange(n_all)
    rng = np.random.default_rng(seed)
    types = raw["kc_type"].astype(str)
    sides = raw["kc_side"]
    chosen = []
    keys = sorted(set(zip(types.tolist(), sides.tolist())))
    # Largest remainder so the subsample keeps the type/side mix.
    counts = []
    for typ, side in keys:
        mask = (types == typ) & (sides == side)
        counts.append(int(mask.sum()))
    counts = np.asarray(counts, dtype=np.float64)
    raw_n = counts / counts.sum() * n_kc
    base = np.floor(raw_n).astype(int)
    remain = n_kc - int(base.sum())
    order = np.argsort(-(raw_n - base))
    for i in range(remain):
        base[order[i]] += 1
    for (typ, side), take in zip(keys, base):
        idx = np.flatnonzero((types == typ) & (sides == side))
        if take <= 0:
            continue
        take = min(int(take), len(idx))
        chosen.append(rng.choice(idx, size=take, replace=False))
    out = np.concatenate(chosen)
    out.sort()
    return out


def build_network(
    n_kc: int | None = 512,
    seed: int = 0,
    shuffle: str | None = None,
    shuffle_seed: int = 7,
) -> dict:
    """Dense matrices for the prototype.

    ``shuffle`` is one of ``None``, ``pn_kc``, ``kc_apl``, ``kc_mbon``,
    ``apl_uniform``, ``pn_kc_dense``, ``mbon_valence``.
    An edge shuffle permutes the entries of the weight matrix and keeps the
    multiset of synapse counts, so the degree sequence of the shuffled side
    is not preserved. ``apl_uniform`` and ``pn_kc_dense`` replace those
    weights with a uniform matrix of the same mean before the same
    postsynaptic normalisation. ``mbon_valence`` permutes DAN family and
    approach/avoid labels and leaves the synapses unchanged. These extra
    modes are diagnostic controls. The default call is unchanged.
    """
    raw = load_raw()
    kc_keep = subsample_kc(raw, n_kc, seed=seed)
    kc_body = raw["kc_body"][kc_keep]
    kc_index = _index_map(kc_body)
    pn_index = _index_map(raw["pn_body"])
    apl_index = _index_map(raw["apl_body"])
    mbon_index = _index_map(raw["mbon_body"])

    n_pn = len(raw["pn_body"])
    n_kc_use = len(kc_body)
    n_apl = len(raw["apl_body"])
    n_mbon = len(raw["mbon_body"])

    pn_kc = np.zeros((n_kc_use, n_pn), np.float32)
    for pre, post, w in zip(raw["pn_kc_pre"], raw["pn_kc_post"], raw["pn_kc_w"]):
        j = kc_index.get(int(post))
        i = pn_index.get(int(pre))
        if j is None or i is None:
            continue
        pn_kc[j, i] += float(w)

    apl_kc = np.zeros((n_kc_use, n_apl), np.float32)
    for pre, post, w in zip(raw["apl_kc_pre"], raw["apl_kc_post"], raw["apl_kc_w"]):
        j = kc_index.get(int(post))
        a = apl_index.get(int(pre))
        if j is None or a is None:
            continue
        apl_kc[j, a] += float(w)

    kc_apl = np.zeros((n_apl, n_kc_use), np.float32)
    for pre, post, w in zip(raw["kc_apl_pre"], raw["kc_apl_post"], raw["kc_apl_w"]):
        j = kc_index.get(int(pre))
        a = apl_index.get(int(post))
        if j is None or a is None:
            continue
        kc_apl[a, j] += float(w)

    kc_mbon = np.zeros((n_mbon, n_kc_use), np.float32)
    for pre, post, w in zip(raw["kc_mbon_pre"], raw["kc_mbon_post"], raw["kc_mbon_w"]):
        j = kc_index.get(int(pre))
        m = mbon_index.get(int(post))
        if j is None or m is None:
            continue
        kc_mbon[m, j] += float(w)

    rng = np.random.default_rng(shuffle_seed)
    if shuffle == "pn_kc":
        flat = pn_kc.ravel().copy()
        rng.shuffle(flat)
        pn_kc = flat.reshape(pn_kc.shape)
    elif shuffle == "kc_apl":
        flat = kc_apl.ravel().copy()
        rng.shuffle(flat)
        kc_apl = flat.reshape(kc_apl.shape)
        flat = apl_kc.ravel().copy()
        rng.shuffle(flat)
        apl_kc = flat.reshape(apl_kc.shape)
    elif shuffle == "kc_mbon":
        flat = kc_mbon.ravel().copy()
        rng.shuffle(flat)
        kc_mbon = flat.reshape(kc_mbon.shape)
    elif shuffle == "apl_uniform":
        # Same total weight, spread evenly. Diagnostic only.
        kc_apl = np.full_like(kc_apl, float(kc_apl.mean()) if kc_apl.size else 0.0)
        apl_kc = np.full_like(apl_kc, float(apl_kc.mean()) if apl_kc.size else 0.0)
    elif shuffle == "pn_kc_dense":
        pn_kc = np.full_like(pn_kc, float(pn_kc.mean()) if pn_kc.size else 0.0)
    elif shuffle == "mbon_valence":
        pass
    elif shuffle is not None:
        raise ValueError(shuffle)

    # Normalise by postsynaptic total input, then keep a global gain outside.
    pn_den = pn_kc.sum(axis=1, keepdims=True)
    pn_den[pn_den == 0] = 1.0
    pn_kc = pn_kc / pn_den
    apl_den = apl_kc.sum(axis=1, keepdims=True)
    apl_den[apl_den == 0] = 1.0
    apl_kc = apl_kc / apl_den
    ka_den = kc_apl.sum(axis=1, keepdims=True)
    ka_den[ka_den == 0] = 1.0
    kc_apl = kc_apl / ka_den
    mb_den = kc_mbon.sum(axis=1, keepdims=True)
    mb_den[mb_den == 0] = 1.0
    kc_mbon = kc_mbon / mb_den

    # APL region: same hemisphere as the KC. Local APL, kappa couples the two.
    kc_side = raw["kc_side"][kc_keep]
    apl_side = raw["apl_side"]
    region = np.zeros(n_kc_use, np.int32)
    for j, side in enumerate(kc_side):
        match = np.flatnonzero(apl_side == side)
        region[j] = int(match[0]) if len(match) else 0

    compartments = sorted(set(raw["mbon_comp"].astype(str)))
    comp_index = {name: i for i, name in enumerate(compartments)}
    mbon_comp = np.array([comp_index[str(c)] for c in raw["mbon_comp"]], np.int32)
    dan = raw["mbon_dan"].astype(str)
    role = raw["mbon_role"].astype(str)
    if shuffle == "mbon_valence":
        order = rng.permutation(len(role))
        dan = dan[order]
        role = role[order]

    nbytes = (
        pn_kc.nbytes + apl_kc.nbytes + kc_apl.nbytes + kc_mbon.nbytes
    )
    return {
        "pn_kc": pn_kc.astype(np.float32),
        "apl_kc": apl_kc.astype(np.float32),
        "kc_apl": kc_apl.astype(np.float32),
        "kc_mbon": kc_mbon.astype(np.float32),
        "kc_type": raw["kc_type"][kc_keep].astype(str),
        "kc_side": kc_side.astype(np.int8),
        "kc_region": region,
        "pn_type": raw["pn_type"].astype(str),
        "pn_side": raw["pn_side"].astype(np.int8),
        "mbon_type": raw["mbon_type"].astype(str),
        "mbon_side": raw["mbon_side"].astype(np.int8),
        "mbon_comp_name": raw["mbon_comp"].astype(str),
        "mbon_comp": mbon_comp,
        "mbon_dan": dan,
        "mbon_role": role,
        "compartments": compartments,
        "n_kc": n_kc_use,
        "n_pn": n_pn,
        "n_apl": n_apl,
        "n_mbon": n_mbon,
        "n_comp": len(compartments),
        "table_bytes": int(nbytes),
        "shuffle": shuffle,
        "kc_keep": kc_keep,
    }
