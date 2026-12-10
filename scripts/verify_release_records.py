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

teacher_count = 0
for score_file in sorted((RESULTS / "teacher_control").glob("*/scores.json")):
    score = read(score_file)
    scene = score["scene"]
    tracked = RESULTS / "causal" / scene / score["tracker"]
    registration = read(RESULTS / "protocols" / f"{scene}.json")
    receipt = read(tracked / "tracking_complete.json")
    parity_file = score_file.with_name("parity.json")
    parity = read(parity_file)
    assert score["trace"] == receipt["trace"] == parity["trace"]
    assert score["mapping"] == receipt["map_history"]
    assert score["native_sha"] == receipt["native"]["sha256"]
    assert score["parity_sha"] == digest(parity_file) and parity["max_abs_difference"] < 1e-4
    assert score["eval_size"] == parity["eval_size"] == [registration["W"], registration["H"]]
    assert score["K"] == parity["K"] and score["scoring_tto_steps"] == 0
    assert score["r0"]["map_sha"] == receipt["map"]["sha256"] == parity["base_sha"]
    assert score["sparse_ids"] == registration["keyframes"] and score["test_ids"] == registration["eval_ids"]
    assert not set(score["sparse_ids"]).intersection(score["test_ids"])
    accepted = read(tracked / "scores.json")["per_frame"]
    real_only, difix = (score["branches"][arm] for arm in ("real_only", "difix"))
    assert [row["round"] for row in real_only] == [row["round"] for row in difix] == [1, 2]
    assert [row["steps"] for row in real_only] == [row["steps"] for row in difix] == [3000, 3000]
    assert [row["pseudo"] for row in real_only] == [0, 0]
    assert [row["pseudo"] for row in difix] == [len(score["sparse_ids"])-1, 3*(len(score["sparse_ids"])-1)]
    for branch, rows in (("real_only", real_only), ("difix", difix)):
        training = read(score_file.with_name(f"{branch}_training.json"))
        assert training["trace"] == score["trace"] and training["mapping"] == score["mapping"]
        assert training["base_sha"] == score["r0"]["map_sha"] and training["pose_steps"] == 0
        assert [row["map"]["sha256"] for row in training["rounds"]] == [row["map_sha"] for row in rows]
    for row in (parity, score["r0"], *real_only, *difix):
        assert [frame["frame"] for frame in row["per_frame"]] == score["test_ids"]
    for current, previous, diff in zip(score["r0"]["per_frame"], accepted, parity["per_frame"], strict=True):
        assert all(abs(current[key]-previous[key]) == diff[key] for key in score["r0"]["metrics"])
    teacher_count += 1
print(f"Verified {teacher_count} same-start causal teacher comparisons.")
