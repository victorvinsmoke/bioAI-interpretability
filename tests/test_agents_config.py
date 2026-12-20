"""Tests validating Antigravity .agents/ rules frontmatter, subagents, skills, and portability."""

from __future__ import annotations

import shutil
from pathlib import Path

from bioai_interp.agents_lint import (
    VALID_RULE_TRIGGERS,
    parse_yaml_frontmatter,
    validate_agents_workspace,
)
from bioai_interp.protocol import find_repo_root


def test_repo_agents_workspace_is_valid() -> None:
    repo_root = find_repo_root()
    report = validate_agents_workspace(repo_root)
    assert report.passed is True, report.errors
    assert report.rules_checked >= 3
    assert report.agents_checked >= 4
    assert report.skills_checked >= 2


def test_every_rule_file_has_valid_yaml_frontmatter_and_trigger() -> None:
    repo_root = find_repo_root()
    rules_dir = repo_root / ".agents" / "rules"
    rule_files = sorted(rules_dir.glob("*.md"))
    assert rule_files, "Expected at least one rule in .agents/rules/"

    for rule_path in rule_files:
        fm, body = parse_yaml_frontmatter(rule_path)
        assert fm is not None, f"{rule_path.name} missing YAML frontmatter"
        assert fm.get("trigger") in VALID_RULE_TRIGGERS, f"Invalid trigger in {rule_path.name}"
        assert body.strip(), f"{rule_path.name} has empty body"


def test_validator_rejects_invalid_rule_frontmatter_and_nested_rules(tmp_path: Path) -> None:
    repo_root = find_repo_root()
    ws = tmp_path / "repo"
    ws.mkdir()
    shutil.copy2(repo_root / "AGENTS.md", ws / "AGENTS.md")
    shutil.copytree(repo_root / ".agents", ws / ".agents")
    shutil.copytree(repo_root / "scripts", ws / "scripts")

    assert validate_agents_workspace(ws).passed is True

    # Invalid camelCase trigger must be rejected
    bad_rule = ws / ".agents" / "rules" / "bad-trigger.md"
    bad_rule.write_text("---\ntrigger: alwaysOn\ndescription: bad\n---\nBody\n", encoding="utf-8")
    report = validate_agents_workspace(ws)
    assert report.passed is False
    assert any("invalid trigger" in err for err in report.errors)
    bad_rule.unlink()

    # Nested rule subdirectory violates Antigravity flat-scan rule
    nested_dir = ws / ".agents" / "rules" / "nested"
    nested_dir.mkdir()
    (nested_dir / "hidden.md").write_text("---\ntrigger: always_on\n---\nHidden\n", encoding="utf-8")
    report_nested = validate_agents_workspace(ws)
    assert report_nested.passed is False
    assert any("must be flat" in err for err in report_nested.errors)
