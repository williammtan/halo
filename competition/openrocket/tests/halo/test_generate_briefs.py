"""Check the generation pipeline's agent prose round trip (imports halo_integration; run with tests/halo)."""

import json
from pathlib import Path

from halo_integration import generate_briefs
from openrocket_env.briefs.generate import sample_brief

SAMPLE = [sample_brief(7, i) for i in range(2)]


def test_agent_prose_round_trip(tmp_path: Path) -> None:
    """Export prose requests, keep a valid agent mission, refuse an unscored one, then fall back."""
    good, bad = SAMPLE[0], SAMPLE[1]
    for brief in (good, bad):
        (tmp_path / "probed").mkdir(exist_ok=True)
        (tmp_path / "probed" / f"{brief['brief_id']}.json").write_text(json.dumps(brief), encoding="utf-8")
    [request] = generate_briefs.prose_export(tmp_path, batch_size=8)
    asked = json.loads(request.read_text(encoding="utf-8"))
    assert {b["brief_id"] for b in asked["briefs"]} == {good["brief_id"], bad["brief_id"]}
    reply = Path(asked["reply_file"])
    reply.parent.mkdir(parents=True)
    reply.write_text(
        json.dumps({good["brief_id"]: good["mission"], bad["brief_id"]: "Keep the payload intact for 40 seconds."}),
        encoding="utf-8",
    )
    generate_briefs.prose_import(tmp_path, "test-model", fallback=False)
    assert (tmp_path / "final" / f"{good['brief_id']}.json").exists()
    assert not (tmp_path / "final" / f"{bad['brief_id']}.json").exists()
    [retry] = generate_briefs.prose_export(tmp_path, batch_size=8)
    assert json.loads(retry.read_text(encoding="utf-8"))["briefs"][0]["refused_before"]
    generate_briefs.prose_import(tmp_path, "test-model", fallback=True)
    final = json.loads((tmp_path / "final" / f"{bad['brief_id']}.json").read_text(encoding="utf-8"))
    assert final["mission"] == bad["mission"]
