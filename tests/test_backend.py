"""Integration tests for SQLite VSSStore, FastAPI API endpoints, and CLI."""

from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from visionforge.backend.app import create_app
from visionforge.cli import app as cli_app

runner = CliRunner()


def test_fastapi_vss_endpoints(tmp_path: Path) -> None:
    api = create_app(db_path=tmp_path / "vss.db", auto_seed_demo=True)
    client = TestClient(api)

    assert client.get("/api/health").json() == {"status": "ok"}
    assert "VisionForge-VSS" in client.get("/").text

    videos = client.get("/api/videos").json()
    assert len(videos) == 3

    events = client.get("/api/videos/warehouse_cam_01/events").json()
    assert len(events) >= 1

    summary = client.get("/api/videos/warehouse_cam_01/summary").json()
    assert summary["safety_alert_count"] >= 1

    hits = client.get("/api/search?q=helmet+forklift+lane&video_id=warehouse_cam_01").json()
    assert len(hits) >= 1

    qa = client.get(
        "/api/qa?video_id=warehouse_cam_01&q=When+did+worker+without+helmet+enter+forklift+lane"
    ).json()
    assert qa["cited_start_s"] >= 2.0

    benches = client.get("/api/benchmarks").json()
    assert len(benches) == 5
    assert any(b["is_pareto_optimal"] for b in benches)


def test_cli_commands_end_to_end(tmp_path: Path) -> None:
    assert runner.invoke(cli_app, ["version"]).exit_code == 0
    assert runner.invoke(cli_app, ["audit", "--output-dir", str(tmp_path / "audit")]).exit_code == 0
    assert (tmp_path / "audit" / "cv_audit_report.md").exists()

    assert (
        runner.invoke(cli_app, ["eval-vss", "--output-dir", str(tmp_path / "eval")]).exit_code == 0
    )
    assert (tmp_path / "eval" / "qa_metrics.json").exists()

    assert (
        runner.invoke(cli_app, ["profile", "--output-dir", str(tmp_path / "prof")]).exit_code == 0
    )
    assert (tmp_path / "prof" / "optimization_report.md").exists()
