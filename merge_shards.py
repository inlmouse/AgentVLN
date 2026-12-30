"""Merge sharded AgentVLN v3 datasets (r2r_shard*/rxr_shard*) into the
official layout: one exploration_data.json + one LMDB per scene.

Usage: python merge_shards.py <shard_glob_root_prefix> <out_dir>
e.g.   python merge_shards.py /LocateAnythingData/AgentVLN_v3/r2r_shard /research/Data/AgentVLN_v3_merged/r2r_lmdb
"""
import json
import os
import sys

import lmdb


def load_shards(prefix):
    shard_dirs = sorted(
        d for d in os.listdir(os.path.dirname(prefix))
        if d.startswith(os.path.basename(prefix)) and
        os.path.isfile(os.path.join(os.path.dirname(prefix), d, "exploration_data.json"))
    )
    assert shard_dirs, f"no shards found under {prefix}"
    tasks, generation_config, visibility_map, schema_version = [], None, None, None
    for d in shard_dirs:
        p = os.path.join(os.path.dirname(prefix), d)
        with open(os.path.join(p, "exploration_data.json")) as f:
            data = json.load(f)
        assert data.get("schema_version") == 3, f"{d}: not schema v3"
        if generation_config is None:
            generation_config = data.get("generation_config")
            visibility_map = data.get("visibility_map")
            schema_version = data["schema_version"]
        else:
            assert data.get("generation_config") == generation_config, f"{d}: generation_config mismatch"
        tasks.extend(data["tasks"])
        print(f"  loaded {d}: {len(data['tasks'])} tasks")
    return shard_dirs, tasks, generation_config, visibility_map, schema_version


def merge_lmdbs(prefix, shard_dirs, tasks, out_dir):
    scene_to_shards = {}
    for d in shard_dirs:
        shard_path = os.path.join(os.path.dirname(prefix), d)
        for name in os.listdir(shard_path):
            if name.endswith(".lmdb"):
                scene_to_shards.setdefault(name, []).append(
                    os.path.join(shard_path, name)
                )
    used_scenes = {t["scene_id"] for t in tasks}
    expected = {f"{s}.lmdb" for s in used_scenes}
    missing = expected - set(scene_to_shards)
    assert not missing, f"scene lmdb missing: {missing}"

    for name in sorted(scene_to_shards):
        paths = scene_to_shards[name]
        total = sum(os.path.getsize(os.path.join(p, "data.mdb")) for p in paths)
        out_path = os.path.join(out_dir, name)
        dst = lmdb.open(out_path, map_size=int(total * 1.2) + (1 << 30))
        n_keys = 0
        with dst.begin(write=True) as dtxn:
            for p in paths:
                src = lmdb.open(p, readonly=True, lock=False, readahead=False)
                with src.begin() as stxn:
                    cursor = stxn.cursor()
                    for k, v in cursor:
                        dtxn.put(k, v)
                        n_keys += 1
                src.close()
        dst.sync()
        dst.close()
        print(f"  {name}: {n_keys} keys from {len(paths)} shard(s)")


def main():
    prefix, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    print(f"Loading shards: {prefix}*")
    shard_dirs, tasks, generation_config, visibility_map, schema_version = load_shards(prefix)
    task_ids = [t["task_id"] for t in tasks]
    assert len(set(task_ids)) == len(task_ids), "duplicate task_id across shards"
    print(f"Total tasks: {len(tasks)}")
    print("Merging LMDBs...")
    merge_lmdbs(prefix, shard_dirs, tasks, out_dir)
    merged = {
        "schema_version": schema_version,
        "generation_config": generation_config,
        "visibility_map": visibility_map,
        "tasks": tasks,
    }
    out_json = os.path.join(out_dir, "exploration_data.json")
    with open(out_json, "w") as f:
        json.dump(merged, f)
    print(f"Saved {out_json} ({len(tasks)} tasks)")


if __name__ == "__main__":
    main()
