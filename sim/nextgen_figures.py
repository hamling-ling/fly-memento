"""Figures for the membrane-tag model. Reads metrics.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

for _font in ("WenQuanYi Micro Hei", "Noto Sans CJK JP", "IPAexGothic"):
    if any(_font == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _font
        break

ROOT = Path(__file__).resolve().parents[1] / "docs" / "results" / "membrane_tag"


LABELS = {
    "real": "実配線",
    "apl_off": "APL停止",
    "kc_apl": "KC→APL\n入替",
    "apl_uniform": "APL一様",
    "pn_kc": "PN→KC\n入替",
    "pn_kc_dense": "PN→KC\n密",
    "kc_mbon": "KC→MBON\n入替",
    "mbon_valence": "価の\n入替",
    "protein_synthesis_off": "合成停止",
    "w_linear": "w線形",
    "pam_maint_off": "PAM維持\n停止",
}
WIRING = ["real", "apl_off", "kc_apl", "apl_uniform", "pn_kc", "pn_kc_dense", "kc_mbon", "mbon_valence"]
ALL = WIRING + ["protein_synthesis_off", "w_linear", "pam_maint_off"]


def _bars(ax, summary, controls, key, ylabel, title):
    means = [np.nan if summary[name][key]["mean"] is None else summary[name][key]["mean"] for name in controls]
    sds = [0.0 if summary[name][key]["sd"] is None else summary[name][key]["sd"] for name in controls]
    colors = ["#1f4e79" if name == "real" else "#7a8b99" for name in controls]
    ax.bar(np.arange(len(controls)), means, yerr=sds, color=colors, capsize=2)
    ax.set_xticks(np.arange(len(controls)), [LABELS[name] for name in controls], fontsize=7, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def _element_figures(report):
    summary = report["summary"]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.0))
    _bars(axes[0, 0], summary, WIRING, "frac_active", "青での活動 KC 割合", "まばらさ")
    _bars(axes[0, 1], summary, WIRING, "jaccard_blue_red", "Jaccard", "青と赤の重なり")
    _bars(axes[1, 0], summary, WIRING, "jaccard_nearby", "Jaccard", "青と近い色相 210° の重なり")
    _bars(axes[1, 1], summary, WIRING, "avoid_red_0h", "赤の回避指数", "未訓練の赤への漏れ")
    fig.tight_layout()
    fig.savefig(ROOT / "wiring_controls.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.2))
    _bars(axes[0, 0], summary, WIRING, "hemisphere_leak", "反対半球へ漏れた割合", "左 PN だけを駆動したときの漏れ")
    _bars(axes[0, 1], summary, WIRING, "lobe_purity", "対応する葉への重み割合", "KC の葉と MBON 区画")
    _bars(axes[1, 0], summary, ALL, "LTM_spaced_24h", "24 時間の長期成分", "分散学習")
    ax = axes[1, 1]
    x = np.arange(len(ALL))
    ax.bar(x - 0.18, [summary[n]["LTM_massed_24h"]["mean"] for n in ALL], 0.36,
           yerr=[summary[n]["LTM_massed_24h"]["sd"] for n in ALL], label="集中 LTM", color="#c47b2b", capsize=2)
    ax.bar(x + 0.18, [summary[n]["approach_red_24h"]["mean"] for n in ALL], 0.36,
           yerr=[summary[n]["approach_red_24h"]["sd"] for n in ALL], label="赤の接近 24時間", color="#2e7d4f", capsize=2)
    ax.set_xticks(x, [LABELS[n] for n in ALL], fontsize=7, rotation=30, ha="right")
    ax.set_ylim(0.0, 0.85)
    ax.set_title("集中の長期成分と報酬の接近")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(ROOT / "element_contributions.png", dpi=140)
    plt.close(fig)


def main():
    metrics = json.loads((ROOT / "metrics.json").read_text())
    main_rows = metrics["main"]

    def mean_of(protocol, key):
        vals = [row[key] for row in main_rows if row["protocol"] == protocol]
        return float(np.mean(vals))

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
    labels = ["青・罰直後", "青・24時間", "赤・罰直後"]
    spaced = [mean_of("spaced", "avoid_blue"), mean_of("spaced", "avoid_blue_late"), mean_of("spaced", "avoid_red")]
    massed = [mean_of("massed", "avoid_blue"), mean_of("massed", "avoid_blue_late"), mean_of("massed", "avoid_red")]
    x = np.arange(len(labels))
    axes[0].bar(x - 0.18, spaced, 0.36, label="分散", color="#1f4e79")
    axes[0].bar(x + 0.18, massed, 0.36, label="集中", color="#c47b2b")
    axes[0].axhline(0.0, color="black", lw=0.6)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("回避指数")
    axes[0].set_title("罰による回避")
    axes[0].legend(frameon=False)

    reward = metrics["reward"]
    axes[1].bar(
        ["赤・報酬直後", "赤・24時間", "青・報酬直後"],
        [reward["approach_red"], reward["approach_red_late"], reward["approach_blue"]],
        color="#2e7d4f",
    )
    axes[1].axhline(0.0, color="black", lw=0.6)
    axes[1].set_ylabel("接近指数")
    axes[1].set_title("報酬による接近")
    fig.tight_layout()
    fig.savefig(ROOT / "approach_avoidance.png", dpi=140)
    plt.close(fig)

    contrib_path = ROOT / "element_contributions.json"
    if contrib_path.exists():
        _element_figures(json.loads(contrib_path.read_text()))
    else:
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        names = ["実配線", "PN→KC\nシャッフル", "KC→APL\nシャッフル", "KC→MBON\nシャッフル", "APL停止"]
        keys = ["None", "pn_kc", "kc_apl", "kc_mbon"]
        avoid = [metrics["shuffle"][k]["avoid_blue"] for k in keys] + [metrics["apl_off"]["avoid_blue"]]
        ax.bar(names, avoid, color=["#1f4e79", "#7a8b99", "#7a8b99", "#7a8b99", "#a33b32"])
        ax.set_ylabel("青の回避指数（訓練直後）")
        ax.set_title("配線シャッフルと APL 停止")
        fig.tight_layout()
        fig.savefig(ROOT / "wiring_controls.png", dpi=140)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    seeds = sorted({row["seed"] for row in main_rows})
    x = np.arange(len(seeds))
    def pick(protocol, seed):
        for row in main_rows:
            if row["protocol"] == protocol and row["seed"] == seed:
                return row["LTM_late"]
        return 0.0
    ax.plot(x, [pick("spaced", s) for s in seeds], marker="o", label="分散", color="#1f4e79")
    ax.plot(x, [pick("massed", s) for s in seeds], marker="o", label="集中", color="#c47b2b")
    ax.axhline(0.25, color="gray", ls=":", lw=0.8)
    ax.set_xticks(x, [f"種{s}" for s in seeds])
    ax.set_ylabel("24時間の長期成分")
    ax.set_title("分散と集中の長期成分")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "spaced_massed_candidate.png", dpi=140)
    plt.close(fig)

    sweep = metrics.get("tau_sweep", {})
    if sweep:
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        taus = sorted(int(k) for k in sweep)
        ax.plot(taus, [sweep[str(t)]["spaced"] for t in taus], marker="o", label="分散", color="#1f4e79")
        ax.plot(taus, [sweep[str(t)]["massed"] for t in taus], marker="o", label="集中", color="#c47b2b")
        ax.set_xlabel("タグの時定数（分）")
        ax.set_ylabel("24時間の長期成分")
        ax.set_title("タグ時定数と分離")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(ROOT / "tau_tag_sweep.png", dpi=140)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for key, label, color in (
        ("curve_spaced", "分散", "#1f4e79"),
        ("curve_massed", "集中", "#c47b2b"),
        ("curve_cxm", "分散・合成阻害", "#6b4c7a"),
    ):
        rows = metrics[key]
        axes[0].plot([r["hour"] for r in rows], [r["LTM"] for r in rows], marker="o", label=label, color=color)
        axes[1].plot([r["hour"] for r in rows], [r["ARM"] for r in rows], marker="o", label=label + " ARM", color=color)
        axes[1].plot([r["hour"] for r in rows], [r["S"] for r in rows], marker="x", ls="--", label=label + " S", color=color)
    axes[0].axhline(0.25, color="gray", ls=":", lw=0.8)
    axes[0].set_xlabel("訓練後の時間")
    axes[0].set_ylabel("長期成分")
    axes[0].set_title("長期成分の保持")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_xlabel("訓練後の時間")
    axes[1].set_ylabel("成分")
    axes[1].set_title("短期成分と ARM")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "gene_expression_ltm.png", dpi=140)
    plt.close(fig)

    trace = metrics.get("reward_loop_trace")
    reward = metrics.get("reward")
    if trace and reward:
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
        closed = trace["closed"]
        cut = trace["loop_cut"]
        axes[0].plot(
            [r["minute"] for r in closed],
            [r["pam"] for r in closed],
            color="#1f4e79",
            label="閉ループの PAM",
        )
        axes[0].plot(
            [r["minute"] for r in cut],
            [r["pam"] for r in cut],
            color="#a33b32",
            label="戻しを切った PAM",
        )
        axes[0].plot(
            [r["minute"] for r in closed],
            [r["mbon_a1"] for r in closed],
            color="#1f4e79",
            ls="--",
            label="閉ループの MBON-α1",
        )
        axes[0].axhline(0.05, color="gray", ls=":", lw=0.8)
        axes[0].axvline(reward["pam_duration_min"], color="#1f4e79", ls=":", lw=0.8)
        axes[0].set_xlabel("報酬後の時間（分）")
        axes[0].set_ylabel("活動")
        axes[0].set_xlim(0, 180)
        axes[0].set_title("報酬後の PAM と MBON-α1")
        axes[0].legend(frameon=False, fontsize=7)

        labels = ["閉ループ\n67分", "戻しを切断", "合成阻害"]
        approach = [
            reward["approach_red_late"],
            reward["loop_cut_approach_red_late"],
            reward["cxm_approach_red_late"],
        ]
        ltm = [
            reward["LTM_pam_late"],
            reward["loop_cut_LTM_pam_late"],
            reward["cxm_LTM_pam_late"],
        ]
        x = np.arange(len(labels))
        axes[1].bar(x - 0.18, approach, 0.36, label="赤の接近・24時間", color="#2e7d4f")
        axes[1].bar(x + 0.18, ltm, 0.36, label="PAM側の長期成分", color="#1f4e79")
        axes[1].set_xticks(x, labels)
        axes[1].set_ylabel("24時間の値")
        axes[1].set_title("報酬記憶の対照")
        axes[1].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(ROOT / "pam_mbon_loop.png", dpi=140)
        plt.close(fig)
    print("figures written", ROOT)


if __name__ == "__main__":
    main()
