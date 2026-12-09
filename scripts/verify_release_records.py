"""Check released causal evidence without the input images, weights, or CUDA."""
import hashlib
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


arm_count = 0
for scene in sorted((RESULTS / "causal").iterdir()):
    manifest = read(RESULTS / "protocols" / (scene.name + ".json"))
    sparse = manifest["keyframes"]
    for arm in sorted(scene.iterdir()):
        trace_file = arm / "trace.jsonl"
        receipt = read(arm / "tracking_complete.json")
        trace = [json.loads(row) for row in trace_file.read_text().splitlines()]
        revisions = read(arm / "mapping.json")
        assert digest(trace_file) == receipt["trace"], arm
        assert digest(arm / "mapping.json") == receipt["map_history"], arm
        assert [r["frame"] for r in revisions] == sparse, arm
        assert [r["frame"] for r in trace] == list(range(1, len(manifest["images"]))), arm
        revisions_by_frame = {row["frame"]:row for row in revisions}
        for j, revision in enumerate(revisions):
            assert revision["fit_ids"] == sparse[:j+1], arm
        for row in trace:
            prior = max(k for k in sparse if k < row["frame"])
            assert prior == row["last_keyframe"] and row["map_sha"] == revisions_by_frame[prior]["map_sha"], arm
            if row["frame"] in revisions_by_frame:
                assert revisions_by_frame[row["frame"]]["pose"] == row["pose"], arm
        for score in sorted(arm.glob("scores*.json")):
            measured = read(score)
            assert measured["scoring_tto_steps"] == 0 and measured["trace"] == receipt["trace"], arm
            assert [r["frame"] for r in measured["per_frame"]] == manifest["eval_ids"], arm
        for replay in sorted(arm.glob("prefix_check*.json")):
            data = read(replay)
            assert data["full"] == receipt["trace"], arm
            assert max(row["max_abs_c2w"] for row in data["per_frame"]) == data["max_abs_c2w"], arm
        arm_count += 1
print(f"Verified {arm_count} causal arms.")
