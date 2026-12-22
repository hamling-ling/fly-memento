"""Extract the mushroom-body subgraph from public MaleCNS v1.0 tables.

The raw feather files are not stored in the repository. This script reads
them from a local directory, writes ``data/malecns_mb_v1.npz``, and prints
the synapse counts used in the theory document.

    python3 -m brain.nextgen.extract_malecns --raw /tmp/malecns
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
import pyarrow.ipc as ipc

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "malecns_mb_v1.npz"

# MBON number -> dendritic compartment label and DAN family.
# Compartment names follow Aso et al. 2014 Table 1. DAN family is the
# usual PPL1 / PAM assignment of that compartment (Aso 2014; Li 2020).
# Types added after that table are marked unknown and left out of the
# valence pools.
MBON_INFO = {
    "MBON01": ("g5b2a", "PAM", "avoid"),
    "MBON02": ("b2b2a", "PAM", "avoid"),
    "MBON03": ("b2mp", "PAM", "avoid"),
    "MBON04": ("b2mp_bilateral", "PAM", "avoid"),
    "MBON05": ("g4", "PAM", "avoid"),
    "MBON06": ("b1", "PAM", "avoid"),
    "MBON07": ("a1", "PAM", "avoid"),
    "MBON09": ("g3b1", "PAM", "avoid"),
    "MBON10": ("b1", "PAM", "avoid"),
    "MBON11": ("g1pedc", "PPL1", "approach"),
    "MBON12": ("g2a1", "PPL1", "approach"),
    "MBON13": ("a2", "PPL1", "approach"),
    "MBON14": ("a3", "PPL1", "approach"),
    "MBON15": ("ap1", "PPL1", "approach"),
    "MBON16": ("a3", "PPL1", "approach"),
    "MBON17": ("a3", "PPL1", "approach"),
    "MBON18": ("a2", "PPL1", "approach"),
    "MBON19": ("a2", "PPL1", "approach"),
    "MBON20": ("g1g2", "PPL1", "approach"),
    "MBON21": ("g4g5", "PAM", "avoid"),
    "MBON22": ("calyx", "other", "unknown"),
    "MBON23": ("calyx", "other", "unknown"),
    "MBON24": ("b2", "PAM", "avoid"),
    "MBON25": ("g?", "other", "unknown"),
    "MBON26": ("?", "other", "unknown"),
    "MBON27": ("?", "other", "unknown"),
    "MBON28": ("?", "other", "unknown"),
    "MBON29": ("?", "other", "unknown"),
    "MBON30": ("?", "other", "unknown"),
    "MBON31": ("?", "other", "unknown"),
    "MBON32": ("?", "other", "unknown"),
    "MBON33": ("?", "other", "unknown"),
    "MBON34": ("?", "other", "unknown"),
    "MBON35": ("?", "other", "unknown"),
}


def _side_code(value) -> int:
    if value == "L":
        return 0
    if value == "R":
        return 1
    return -1


def extract(raw: Path, out: Path = OUT) -> dict:
    ann = feather.read_table(raw / "body-annotations.feather").to_pandas()
    nt = feather.read_table(
        raw / "body-neurotransmitters.feather",
        columns=["body", "consensus_nt"],
    ).to_pandas()
    table = ann.merge(nt, left_on="bodyId", right_on="body", how="left")

    alpn = table[table["class"] == "ALPN"]
    pn = alpn[
        (alpn["consensus_nt"] == "acetylcholine")
        & ~alpn["type"].astype(str).str.startswith(("M_", "MZ_"))
    ].copy()
    kc = table[table["class"] == "Kenyon_Cell"].copy()
    apl = table[table["type"] == "APL"].copy()
    mbon = table[table["class"] == "MBON"].copy()

    pn_ids = pn["bodyId"].astype(np.int64).to_numpy()
    kc_ids = kc["bodyId"].astype(np.int64).to_numpy()
    apl_ids = apl["bodyId"].astype(np.int64).to_numpy()
    mbon_ids = mbon["bodyId"].astype(np.int64).to_numpy()

    source = pa.memory_map(str(raw / "connectome-weights.feather"), "r")
    reader = ipc.open_file(source)
    pre_keep = set(pn_ids) | set(kc_ids) | set(apl_ids)
    post_keep = set(kc_ids) | set(apl_ids) | set(mbon_ids)
    pre_arr = pa.array(np.fromiter(pre_keep, dtype=np.int64))
    post_arr = pa.array(np.fromiter(post_keep, dtype=np.int64))
    chunks = []
    for i in range(reader.num_record_batches):
        batch = reader.get_batch(i)
        mask = pc.and_(
            pc.is_in(batch["body_pre"], value_set=pre_arr),
            pc.is_in(batch["body_post"], value_set=post_arr),
        )
        filtered = batch.filter(mask)
        if filtered.num_rows:
            chunks.append(filtered)
    edges = pa.Table.from_batches(chunks).to_pandas()

    def pack(pre_set, post_set):
        sub = edges[edges.body_pre.isin(pre_set) & edges.body_post.isin(post_set)]
        return (
            sub.body_pre.to_numpy(np.int64),
            sub.body_post.to_numpy(np.int64),
            sub.weight.to_numpy(np.int32),
        )

    pn_pre, pn_post, pn_w = pack(set(pn_ids), set(kc_ids))
    ka_pre, ka_post, ka_w = pack(set(kc_ids), set(apl_ids))
    ak_pre, ak_post, ak_w = pack(set(apl_ids), set(kc_ids))
    km_pre, km_post, km_w = pack(set(kc_ids), set(mbon_ids))

    mbon_comp = []
    mbon_dan = []
    mbon_role = []
    nt_role = {"glutamate": "avoid", "gaba": "approach", "acetylcholine": "approach"}
    for typ, transmitter in zip(mbon["type"].astype(str), mbon["consensus_nt"].astype(str)):
        key = typ.replace("-like", "")
        comp, dan, _role = MBON_INFO.get(key, ("?", "other", "unknown"))
        # Aso et al. 2014: activation of glutamatergic MBONs drove avoidance,
        # activation of GABAergic and cholinergic MBONs drove approach.
        # The transmitter is a predicted consensus label, not a measured
        # valence for every MaleCNS type.
        role = nt_role.get(transmitter, "unknown")
        mbon_comp.append(comp)
        mbon_dan.append(dan)
        mbon_role.append(role)

    nt_map = {"acetylcholine": "ACh", "gaba": "GABA", "glutamate": "Glu"}
    payload = dict(
        pn_body=pn_ids,
        pn_type=pn["type"].astype(str).to_numpy(),
        pn_side=np.array([_side_code(v) for v in pn["somaSide"]], np.int8),
        kc_body=kc_ids,
        kc_type=kc["type"].astype(str).to_numpy(),
        kc_side=np.array([_side_code(v) for v in kc["somaSide"]], np.int8),
        apl_body=apl_ids,
        apl_side=np.array([_side_code(v) for v in apl["somaSide"]], np.int8),
        mbon_body=mbon_ids,
        mbon_type=mbon["type"].astype(str).to_numpy(),
        mbon_side=np.array([_side_code(v) for v in mbon["somaSide"]], np.int8),
        mbon_nt=np.array(
            [nt_map.get(v, "unk") for v in mbon["consensus_nt"].astype(str)],
        ),
        mbon_comp=np.array(mbon_comp),
        mbon_dan=np.array(mbon_dan),
        mbon_role=np.array(mbon_role),
        pn_kc_pre=pn_pre,
        pn_kc_post=pn_post,
        pn_kc_w=pn_w,
        kc_apl_pre=ka_pre,
        kc_apl_post=ka_post,
        kc_apl_w=ka_w,
        apl_kc_pre=ak_pre,
        apl_kc_post=ak_post,
        apl_kc_w=ak_w,
        kc_mbon_pre=km_pre,
        kc_mbon_post=km_post,
        kc_mbon_w=km_w,
        source=np.array(
            "MaleCNS v1.0 minconf 0.5; Berg et al. / FlyEM public flat connectome"
        ),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    stats = {
        "pn_annotated": int(len(pn_ids)),
        "pn_with_kc": int(len(set(pn_pre))),
        "kc": int(len(kc_ids)),
        "apl": int(len(apl_ids)),
        "mbon": int(len(mbon_ids)),
        "pn_kc_edges": int(len(pn_w)),
        "pn_kc_syn": int(pn_w.sum()),
        "kc_apl_syn": int(ka_w.sum()),
        "apl_kc_syn": int(ak_w.sum()),
        "kc_mbon_syn": int(km_w.sum()),
        "bytes": int(out.stat().st_size),
    }
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("/tmp/malecns"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    stats = extract(args.raw, args.out)
    for key, value in stats.items():
        print(f"{key} {value}")
    return stats


if __name__ == "__main__":
    main()
