"""
`bench/run_vlm.py --dry-run`: every experiment, E1 to E6, must write a
schema-valid artifact per point with no GPU, no model and no real images.

This is the M6 exit condition ("a dry run of each experiment writes a valid
artifact"), and it is also what keeps the driver honest between GPU jobs: the
whole path from workload generation to the file on disk runs here against
`StubServer`.

    python3 -m pytest tests/test_run_vlm.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench import run_vlm

REPO = Path(__file__).resolve().parents[1]


def dry_run(tmp_path: Path, *argv: str) -> int:
    return run_vlm.main([*argv, "--dry-run", "--out", str(tmp_path)])


def artifacts(tmp_path: Path, exp: str, arm: str = "ours-mm") -> dict[str, dict]:
    d = tmp_path / exp / run_vlm.DRY_RUN_TAG / arm
    return {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))
            if p.name != "index.json"}


@pytest.fixture(scope="module")
def all_runs(tmp_path_factory) -> Path:
    """One dry run of every experiment, shared by the read-only tests below."""
    out = tmp_path_factory.mktemp("vlm")
    assert dry_run(out, "all") == run_vlm.EXIT_OK
    return out


@pytest.mark.parametrize("exp", run_vlm.EXPERIMENTS)
def test_dry_run_writes_a_valid_artifact_for_every_point(all_runs, exp):
    arts = artifacts(all_runs, exp)
    expected = {p.label for p in run_vlm.build_experiment(exp).points if "ours" in p.engines}
    assert set(arts) == expected and expected
    for label, art in arts.items():
        assert run_vlm.validate_artifact(art) == [], label
        assert art["experiment"] == exp and art["point"] == label
        assert art["dry_run"] is True and art["status"] == "complete"
        assert art["validity"]["valid"] is False              # a stub is not a measurement
        assert art["summary"]["requests_completed"] == art["summary"]["requests_total"] > 0
        assert art["requests"] and all(r["outcome"] == "completed" for r in art["requests"])


@pytest.mark.parametrize("exp", run_vlm.EXPERIMENTS)
def test_artifacts_carry_provenance_seed_config_and_versions(all_runs, exp):
    art = next(iter(artifacts(all_runs, exp).values()))
    prov = art["provenance"]
    assert isinstance(prov["git_commit"], str) and len(prov["git_commit"]) == 40
    assert isinstance(prov["git_dirty"], bool)
    assert prov["seed"] == art["seed"] == run_vlm.DEFAULT_SEED
    assert prov["versions"]["python"] and prov["versions"]["httpx"]
    assert prov["command"][0] == "bench/run_vlm.py" and "--dry-run" in prov["command"]
    assert art["config"]["point"]["label"] == art["point"]
    assert art["config"]["loadgen"]["model"] == "smolvlm2"
    assert art["config"]["images_synthetic"] is True
    assert art["server"]["launch"]["kind"] == "stub"
    assert art["prediction"]["text"] and len(art["prediction"]["file_sha256"]) == 64
    assert art["workload"]["requested"]["seed"] == run_vlm.DEFAULT_SEED


def test_index_lists_every_point(all_runs):
    idx = json.loads((all_runs / "E3" / "dry-run" / "ours-mm" / "index.json").read_text())
    assert idx["dry_run"] is True and len(idx["points"]) == 12
    assert all(p["status"] == "complete" for p in idx["points"])


def test_no_image_bytes_are_written_into_artifacts(all_runs):
    for path in all_runs.rglob("*.json"):
        assert "base64," not in path.read_text(), path


def test_e1_prompt_length_follows_longest_edge(all_runs):
    arts = artifacts(all_runs, "E1")
    tokens = {edge: arts[f"edge{edge}"]["summary"]["image"]["server_mm"]["image_tokens"]["max"]
              for edge in (384, 768, 1152, 1536)}
    assert tokens[384] == 81 and tokens[384] < tokens[768] < tokens[1152] < tokens[1536]
    for rec in arts["edge768"]["requests"]:
        expected = rec["tags"]["images"][0]["expansion_len"]
        assert rec["tags"]["longest_edge"] == 768
        assert expected < rec["prompt_tokens"] < expected + 40     # plus the question
    assert arts["text50"]["summary"]["text"]["n"] == arts["text50"]["summary"]["all"]["n"]
    assert all(r["server_mm"] is None for r in arts["text50"]["requests"])
    assert arts["count4"]["requests"][0]["server_mm"]["images"] == 4
    legib = arts["legib_edge384"]
    assert legib["mode"] == "legibility" and "legibility" in legib["summary"]
    assert all("exact_match" in r and r["text"] for r in legib["requests"])


def test_e2_mixes_text_and_image_requests_and_keeps_the_open_loop_verdict(all_runs):
    arts = artifacts(all_runs, "E2")
    assert all(a["mode"] == "open_loop" and a["loadgen"]["validity"] for a in arts.values())
    assert {r["kind"] for r in arts["img0_r8"]["requests"]} == {"text"}
    assert {r["kind"] for r in arts["img100_r1"]["requests"]} == {"image"}
    mixed = arts["img50_r1"]
    assert {r["kind"] for r in mixed["requests"]} == {"text", "image"}
    assert mixed["workload"]["realized"]["image_fraction"] == pytest.approx(0.5, abs=0.1)
    assert set(mixed["samples"]) == {"itl_ms_text", "itl_ms_image"}
    assert mixed["server"]["launch"]["env"]["SERVING_MAX_ENCODE_TILES_PER_STEP"] == "0"


def test_e3_sweeps_the_tile_cap_through_the_server_environment(all_runs):
    arts = artifacts(all_runs, "E3")
    caps = {a["config"]["server_env_requested"]["SERVING_MAX_ENCODE_TILES_PER_STEP"]
            for a in arts.values()}
    assert caps == {"0", "13", "4", "1"}
    snap = arts["cap4_img25_r2"]["server"]["metrics_after"]["multimodal"]
    assert snap["max_encode_tiles_per_step"] == 4


def test_e4_image_cache_hits_are_the_repeats(all_runs):
    art = artifacts(all_runs, "E4")["budget2g_hit95_probe"]
    for rec in art["requests"]:
        mm = rec["server_mm"]
        assert mm["image_cache_hits"] == (1 if rec["tags"]["any_repeat"] else 0)
        assert rec["cached_tokens"] == 0                       # prefix cache is off here
    delta = art["server"]["metrics_delta"]["multimodal"]["image_cache"]
    assert delta["hits_total"] == sum(r["tags"]["any_repeat"] for r in art["requests"])
    assert art["workload"]["realized"]["repeat_rate"] == pytest.approx(
        art["workload"]["requested"]["repeat_rate"], abs=0.15)
    assert {"image_first_send", "image_repeat"} <= set(art["summary"])


def test_e5_prefix_reuse_depends_on_where_the_image_sits(all_runs):
    arts = artifacts(all_runs, "E5")
    first = [r for r in arts["image_first_newq"]["requests"] if r["tags"]["any_repeat"]]
    last = [r for r in arts["text_first_newq"]["requests"] if r["tags"]["any_repeat"]]
    assert first and last
    for r in first:      # the image's positions are reused, in whole 16-position blocks
        assert r["cached_tokens"] % 16 == 0
        assert r["cached_tokens"] >= r["tags"]["images"][0]["image_tokens"]
    assert all(r["cached_tokens"] == 0 for r in last)
    chat = arts["chat"]
    follow = [r for r in chat["requests"] if r["tags"]["turn_index"] > 0]
    assert follow and all(r["cached_tokens"] / r["prompt_tokens"] > 0.95 for r in follow)
    assert "follow_up_turns" in chat["summary"]
    system = arts["after_system"]
    assert system["config"]["system_prompt"]["target_tokens"] == 200
    reused = {r["cached_tokens"] for r in system["requests"][1:]}
    assert len(reused) == 1 and 0 < reused.pop() < 400       # the shared text, no image
    assert arts["h2h_prefix"]["config"]["server_env_requested"][
        "SERVING_PREFIX_CACHE_MAX_BLOCKS"] == "1365"
    assert arts["h2h_image"]["config"]["server_env_requested"] == {
        "SERVING_PREFIX_CACHE": "0", "SERVING_IMAGE_CACHE_BYTES": str(4 * 1024**3)}


def test_e6_runs_the_same_points_on_the_vllm_arm(tmp_path):
    assert dry_run(tmp_path, "E6", "--engine", "vllm") == run_vlm.EXIT_OK
    arts = artifacts(tmp_path, "E6", arm="vllm-mm")
    assert set(arts) == {"text50", "edge384", "edge768", "edge1152", "edge1536",
                         "img25_r2", "img25_r8"}
    for art in arts.values():
        assert run_vlm.validate_artifact(art) == []
        assert art["engine"] == "vllm" and art["arm"] == "vllm-mm"
        assert art["config"]["server_env_requested"] == {}     # none of our knobs apply
        # A server that reports no image statistics yields None, never zeros.
        assert all(r["server_mm"] is None for r in art["requests"])
        assert all(r["prompt_tokens"] is not None for r in art["requests"])
    body = arts["edge768"]["config"]["request_format"]
    assert "mm_processor_kwargs" in body["longest_edge"]


def test_a_second_run_skips_complete_points_and_force_reruns_them(tmp_path, capsys):
    assert dry_run(tmp_path, "E1", "--points", "text50,edge384") == run_vlm.EXIT_OK
    path = tmp_path / "E1" / "dry-run" / "ours-mm" / "edge384.json"
    stamp = path.stat().st_mtime_ns
    first = json.loads(path.read_text())
    capsys.readouterr()
    assert dry_run(tmp_path, "E1", "--points", "text50,edge384") == run_vlm.EXIT_OK
    assert "already complete, skipping" in capsys.readouterr().out
    assert path.stat().st_mtime_ns == stamp
    # A half-written or foreign file is not "complete": it is run again.
    path.write_text("{")
    assert dry_run(tmp_path, "E1", "--points", "edge384") == run_vlm.EXIT_OK
    again = json.loads(path.read_text())
    assert run_vlm.validate_artifact(again) == []
    # Same seed, same point: the workload is the same workload.
    assert again["workload"]["fingerprint"] == first["workload"]["fingerprint"]
    assert dry_run(tmp_path, "E1", "--points", "edge384", "--force") == run_vlm.EXIT_OK
    assert path.stat().st_mtime_ns != stamp


def test_a_different_seed_is_a_different_point(tmp_path):
    assert dry_run(tmp_path, "E1", "--points", "edge384") == run_vlm.EXIT_OK
    path = tmp_path / "E1" / "dry-run" / "ours-mm" / "edge384.json"
    a = json.loads(path.read_text())
    assert dry_run(tmp_path, "E1", "--points", "edge384", "--seed", "7") == run_vlm.EXIT_OK
    b = json.loads(path.read_text())
    assert b["seed"] == 7 and a["fingerprint"] != b["fingerprint"]
    assert a["workload"]["fingerprint"] != b["workload"]["fingerprint"]


def test_time_budget_stops_before_starting_and_reports_incomplete(tmp_path):
    rc = dry_run(tmp_path, "E3", "--time-budget-s", "0.001")
    assert rc == run_vlm.EXIT_INCOMPLETE
    idx = json.loads((tmp_path / "E3" / "dry-run" / "ours-mm" / "index.json").read_text())
    assert all(p["status"] == "not run (time budget)" for p in idx["points"])
    assert not artifacts(tmp_path, "E3")


def test_validate_artifact_rejects_broken_files(all_runs):
    good = artifacts(all_runs, "E2")["img25_r2"]
    assert run_vlm.validate_artifact(good) == []
    assert run_vlm.validate_artifact([]) == ["artifact is not a JSON object"]
    for mutate in (
        lambda d: d.pop("provenance"),
        lambda d: d["provenance"].pop("git_commit"),
        lambda d: d.__setitem__("experiment", "E9"),
        lambda d: d["requests"][0].pop("ttft_ms"),
        lambda d: d["requests"][0].__setitem__("outcome", "fine"),
        lambda d: d.__setitem__("loadgen", None),
        lambda d: d["validity"].__setitem__("valid", True),     # a dry run marked valid
        lambda d: d["server"].pop("metrics_before"),
        lambda d: d.__setitem__("seed", "7"),
    ):
        bad = json.loads(json.dumps(good))
        mutate(bad)
        assert run_vlm.validate_artifact(bad), mutate


def test_unknown_experiment_and_point_are_refused(tmp_path):
    with pytest.raises(SystemExit):
        dry_run(tmp_path, "E7")
    with pytest.raises(SystemExit):
        dry_run(tmp_path, "E1", "--points", "nope")
    with pytest.raises(SystemExit):                 # a real run needs weights and images
        run_vlm.main(["E1", "--out", str(tmp_path)])


def test_every_experiment_has_points_for_ours_and_e6_has_them_for_vllm():
    for exp in run_vlm.EXPERIMENTS:
        e = run_vlm.build_experiment(exp)
        labels = [p.label for p in e.points]
        assert len(labels) == len(set(labels))
        assert all(p.group in e.groups for p in e.points)
        assert any("ours" in p.engines for p in e.points)
    assert all("vllm" in p.engines for p in run_vlm.build_experiment("E6").points)
    e2 = run_vlm.build_experiment("E2", rates=(3.0, 1.0))
    assert [p.rate_rps for p in e2.points[:2]] == [1.0, 3.0]     # lowest rate first


def test_sbatch_files_follow_the_cluster_rules():
    ref = (REPO / "scripts" / "vlm" / "m0_reference.sbatch").read_text()
    same = ("--account=", "--qos=", "--partition=", "--gres=", "--nodes=", "--ntasks=",
            "--cpus-per-task=", "--mem=")

    def directives(text: str) -> dict[str, str]:
        return {ln.split("=")[0].split()[-1] + "=": ln for ln in text.splitlines()
                if ln.startswith("#SBATCH")}

    want = directives(ref)
    for n in range(1, 7):
        text = (REPO / "scripts" / "vlm" / f"e{n}.sbatch").read_text()
        got = directives(text)
        for key in same:
            assert got[key] == want[key], (n, key)
        assert "--qos=embers" in got["--qos="] and "gpu:l40s:1" in got["--gres="]
        assert "inferno" not in text
        hours, minutes, _ = got["--time="].split("=")[1].split(":")
        assert int(hours) * 60 + int(minutes) <= 8 * 60
        assert f"EXP=E{n}" in text and "run_experiment.sh" in text
    assert "inferno" not in (REPO / "scripts" / "vlm" / "run_experiment.sh").read_text()


def test_replica_died_reads_the_servers_own_error():
    from bench.run_vlm import replica_died

    ok = {"requests": [{"error": None}, {"error": "HTTP 429: queue_full"}]}
    assert replica_died(ok) is None
    dead = {"requests": [{"error": None}, {"error": (
        "HTTP 503: b'{error:{type:replica_unavailable,message:"
        "replica stopped: OutOfMemoryError: CUDA out of memory.")}]}
    assert replica_died(dead).startswith("replica stopped: OutOfMemoryError")
