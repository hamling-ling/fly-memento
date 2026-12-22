"""Element-contribution controls for the frozen membrane-tag prototype.

    python3 -m sim.element_contributions
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from brain.nextgen import constants as C
from brain.nextgen.brain import NextBrain
from brain.nextgen.connectome import build_network
from brain.nextgen.electrical import run_episode
from brain.nextgen.protocol import train_punish, train_reward
from brain.nextgen.sensory import pn_drive
from sim.element_ablation import apply_ablation

OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "membrane_tag"
NEAR_HUE = 210.0
SHUFFLE_SEEDS = (0, 1, 2, 3, 4)
METRICS = (
    "frac_active",
    "jaccard_blue_red",
    "jaccard_nearby",
    "avoid_blue_0h",
    "avoid_blue_24h",
    "avoid_red_0h",
    "specificity",
    "LTM_spaced_24h",
    "LTM_massed_24h",
    "spaced_massed_ratio",
    "approach_red_24h",
    "naive_balance",
    "hemisphere_leak",
    "lobe_purity",
)


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(a, b).sum() / union)


def _kc_lobe(kind: str) -> str | None:
    if kind.startswith("KCg"):
        return "gamma"
    if kind.startswith("KCa'b'"):
        return "apbp"
    if kind.startswith("KCab"):
        return "ab"
    return None


def _comp_lobes(name: str) -> set[str]:
    lobes: set[str] = set()
    if name in {"?", "g?", "calyx"}:
        return lobes
    if "ap" in name:
        lobes.add("apbp")
    if re.search(r"g\d", name) or name in {"g1g2", "g4g5"}:
        lobes.add("gamma")
    if re.search(r"(^|[^a-z'])a[123]", name) or re.search(r"b[12]", name):
        lobes.add("ab")
    # Aso compartment suffixes such as b2a name the alpha lobe.
    if name.endswith("a") and "ap" not in name and re.search(r"b\d", name):
        lobes.add("ab")
    return lobes


def lobe_purity(net: dict) -> float:
    weights = net["kc_mbon"]
    matched = 0.0
    total = 0.0
    for m in range(net["n_mbon"]):
        lobes = _comp_lobes(str(net["mbon_comp_name"][m]))
        if not lobes:
            continue
        for j in range(net["n_kc"]):
            w = float(weights[m, j])
            if w <= 0.0:
                continue
            lobe = _kc_lobe(str(net["kc_type"][j]))
            if lobe is None:
                continue
            total += w
            if lobe in lobes:
                matched += w
    return matched / total if total else 0.0


def hemisphere_scores(net: dict, apl_on: bool, seed: int) -> dict:
    pn = pn_drive(net["pn_type"], C.CS_BLUE_HUE, 0.5).copy()
    pn[net["pn_side"] != 0] = 0.0
    episode = run_episode(net, pn, apl_on=apl_on, seed=seed)
    rate = episode["kc_rate"]
    kc_total = float(rate.sum())
    kc_left = float(rate[net["kc_side"] == 0].sum())
    kc_right = float(rate[net["kc_side"] == 1].sum())
    drive = np.maximum(episode["mbon_u"] - C.E_L, 0.0)
    mb_total = float(drive.sum())
    mb_left = float(drive[net["mbon_side"] == 0].sum())
    mb_right = float(drive[net["mbon_side"] == 1].sum())
    kc_leak = kc_right / kc_total if kc_total else None
    mb_leak = mb_right / mb_total if mb_total else None
    if kc_leak is None and mb_leak is None:
        leak = None
    elif kc_leak is None:
        leak = mb_leak
    elif mb_leak is None:
        leak = kc_leak
    else:
        leak = 0.5 * (kc_leak + mb_leak)
    return {
        "unilateral_frac_active": float(episode["frac_active"]),
        "kc_left_frac": None if kc_total == 0.0 else kc_left / kc_total,
        "kc_right_frac": kc_leak,
        "mbon_left_frac": None if mb_total == 0.0 else mb_left / mb_total,
        "mbon_right_frac": mb_leak,
        "hemisphere_leak": leak,
    }


def _make_brain(spec: dict) -> NextBrain:
    brain = NextBrain(
        0,
        n_kc=512,
        shuffle=spec.get("shuffle"),
        apl_on=spec.get("apl_on", True),
        protein_synthesis=spec.get("protein_synthesis", True),
        shuffle_seed=spec.get("shuffle_seed", 7),
    )
    apply_ablation(
        brain,
        w_linear=spec.get("w_linear", False),
        pam_maint=spec.get("pam_maint", True),
    )
    return brain


def _avoid(brain, naive, hue):
    trained = brain.readout(hue)
    base = naive.readout(hue)
    return (base["approach_u"] - trained["approach_u"]) / max(base["approach_u"], 1e-6)


def _approach(brain, naive, hue):
    trained = brain.readout(hue)
    base = naive.readout(hue)
    return (base["avoid_u"] - trained["avoid_u"]) / max(base["avoid_u"], 1e-6)


def _hold(brain, hours: float) -> None:
    brain.sense(None, 0.0)
    brain.advance(hours * 60.0)


def score_one(spec: dict) -> dict:
    net = build_network(
        n_kc=512,
        seed=0,
        shuffle=spec.get("shuffle"),
        shuffle_seed=spec.get("shuffle_seed", 7),
    )
    apl_on = spec.get("apl_on", True)
    blue = run_episode(net, pn_drive(net["pn_type"], C.CS_BLUE_HUE, 0.5), apl_on=apl_on, seed=0)
    red = run_episode(net, pn_drive(net["pn_type"], C.CS_RED_HUE, 0.5), apl_on=apl_on, seed=0)
    near = run_episode(net, pn_drive(net["pn_type"], NEAR_HUE, 0.5), apl_on=apl_on, seed=0)
    b = blue["kc_rate"] > 0
    r = red["kc_rate"] > 0
    n = near["kc_rate"] > 0
    hemi = hemisphere_scores(net, apl_on, seed=0)

    naive = _make_brain(spec)
    naive_read = naive.readout(C.CS_BLUE_HUE)
    naive_balance = abs(naive_read["approach_u"] - naive_read["avoid_u"])

    spaced = _make_brain(spec)
    train_punish(spaced, C.ITI_SPACED_MIN)
    avoid_blue_0h = _avoid(spaced, naive, C.CS_BLUE_HUE)
    avoid_red_0h = _avoid(spaced, naive, C.CS_RED_HUE)
    _hold(spaced, 24.0)
    avoid_blue_24h = _avoid(spaced, naive, C.CS_BLUE_HUE)
    ltm_spaced = spaced.readout(C.CS_BLUE_HUE)["LTM"]

    massed = _make_brain(spec)
    train_punish(massed, C.ITI_MASSED_MIN)
    _hold(massed, 24.0)
    ltm_massed = massed.readout(C.CS_BLUE_HUE)["LTM"]

    rewarded = _make_brain(spec)
    train_reward(rewarded)
    _hold(rewarded, 24.0)
    approach_red_24h = _approach(rewarded, naive, C.CS_RED_HUE)

    ratio = ltm_spaced / ltm_massed if abs(ltm_massed) > 1e-8 else None
    row = {
        "control": spec["control"],
        "shuffle_seed": spec.get("shuffle_seed"),
        "frac_active": float(blue["frac_active"]),
        "jaccard_blue_red": _jaccard(b, r),
        "jaccard_nearby": _jaccard(b, n),
        "avoid_blue_0h": float(avoid_blue_0h),
        "avoid_blue_24h": float(avoid_blue_24h),
        "avoid_red_0h": float(avoid_red_0h),
        "specificity": float(avoid_blue_0h - avoid_red_0h),
        "LTM_spaced_24h": float(ltm_spaced),
        "LTM_massed_24h": float(ltm_massed),
        "spaced_massed_ratio": None if ratio is None else float(ratio),
        "approach_red_24h": float(approach_red_24h),
        "naive_balance": float(naive_balance),
        "naive_valence": float(naive_read["valence"]),
        "hemisphere_leak": None if hemi["hemisphere_leak"] is None else float(hemi["hemisphere_leak"]),
        "unilateral_frac_active": hemi["unilateral_frac_active"],
        "kc_left_frac": hemi["kc_left_frac"],
        "kc_right_frac": hemi["kc_right_frac"],
        "mbon_left_frac": hemi["mbon_left_frac"],
        "mbon_right_frac": hemi["mbon_right_frac"],
        "lobe_purity": float(lobe_purity(net)),
        "frac_red": float(red["frac_active"]),
    }
    print(
        spec["control"],
        spec.get("shuffle_seed"),
        "frac",
        round(row["frac_active"], 3),
        "avoid24",
        round(row["avoid_blue_24h"], 3),
        "LTM",
        round(row["LTM_spaced_24h"], 3),
        flush=True,
    )
    return row


def jobs() -> list[dict]:
    out = [
        {"control": "real"},
        {"control": "apl_off", "apl_on": False},
        {"control": "apl_uniform", "shuffle": "apl_uniform"},
        {"control": "pn_kc_dense", "shuffle": "pn_kc_dense"},
        {"control": "protein_synthesis_off", "protein_synthesis": False},
        {"control": "w_linear", "w_linear": True},
        {"control": "pam_maint_off", "pam_maint": False},
    ]
    for shuffle, control in (
        ("kc_apl", "kc_apl"),
        ("pn_kc", "pn_kc"),
        ("kc_mbon", "kc_mbon"),
        ("mbon_valence", "mbon_valence"),
    ):
        for seed in SHUFFLE_SEEDS:
            out.append({"control": control, "shuffle": shuffle, "shuffle_seed": seed})
    return out


def _mean_sd(rows: list[dict], key: str) -> dict:
    vals = [row[key] for row in rows if row[key] is not None]
    if not vals:
        return {"mean": None, "sd": None, "n": 0}
    arr = np.asarray(vals, np.float64)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(arr.mean()), "sd": sd, "n": int(len(arr))}


def summarize(rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["control"], []).append(row)
    summary = {}
    for control, items in grouped.items():
        summary[control] = {key: _mean_sd(items, key) for key in METRICS}
        summary[control]["n"] = len(items)
    return summary


def claw_stats() -> dict:
    net = build_network(n_kc=512, seed=0)
    claws = (net["pn_kc"] > 0).sum(axis=1)
    return {
        "mean_claws": float(claws.mean()),
        "median_claws": float(np.median(claws)),
        "frac_connected": float(np.mean(net["pn_kc"] > 0)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    specs = jobs()
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(score_one, specs):
            rows.append(row)
    report = {
        "brain_seed": 0,
        "n_kc": 512,
        "near_hue": NEAR_HUE,
        "shuffle_seeds": list(SHUFFLE_SEEDS),
        "definitions": {
            "frac_active": "fraction of KCs with nonzero rate on blue 240 deg",
            "jaccard_blue_red": "Jaccard overlap of active KCs, blue 240 vs red 0",
            "jaccard_nearby": "Jaccard overlap of active KCs, blue 240 vs hue 210",
            "specificity": "avoid_blue_0h - avoid_red_0h after spaced punishment",
            "spaced_massed_ratio": "LTM_spaced_24h / LTM_massed_24h",
            "naive_balance": "untrained abs(approach_u - avoid_u) on blue",
            "hemisphere_leak": "mean of right-hemisphere shares of KC rate and MBON drive when only left PNs are driven; null if that drive recruits no KC and no MBON",
            "lobe_purity": "fraction of KC-to-MBON weight from a KC lobe onto an MBON compartment that names that lobe",
        },
        "claws": claw_stats(),
        "rows": rows,
        "summary": summarize(rows),
    }
    path = OUT / "element_contributions.json"
    path.write_text(json.dumps(report, indent=2, default=float))
    metrics_path = OUT / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics["element_contributions"] = "docs/results/membrane_tag/element_contributions.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, default=float))
    print("wrote", path)
    return report


if __name__ == "__main__":
    main()
