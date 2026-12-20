"""CLI smoke tests for bioai-interp commands."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from bioai_interp.cli import main


def test_cli_doctor_env_protocol_and_agents(capsys) -> None:
    assert main(["env", "--json"]) == 0
    env_payload = json.loads(capsys.readouterr().out)
    assert env_payload["cpu_count_logical"] >= 1

    assert main(["protocol", "verify", "--json"]) == 0
    proto_payload = json.loads(capsys.readouterr().out)
    assert proto_payload["valid"] is True

    assert main(["validate-agents", "--json"]) == 0
    agents_payload = json.loads(capsys.readouterr().out)
    assert agents_payload["passed"] is True

    assert main(["doctor", "--json"]) == 0
    doctor_payload = json.loads(capsys.readouterr().out)
    assert doctor_payload["passed"] is True


def test_cli_verify_case_passes_and_fails_cleanly(
    tmp_path: Path, capsys, build_valid_unit_case: Callable[..., Path]
) -> None:
    valid_dir = build_valid_unit_case(tmp_path / "cli_valid")
    rc = main(["verify-case", str(valid_dir), "--rerun", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True

    missing_rc = main(["verify-case", str(tmp_path / "does_not_exist"), "--json"])
    assert missing_rc == 1
    missing_payload = json.loads(capsys.readouterr().out)
    assert missing_payload["passed"] is False
