"""Validator for Antigravity-native workspace customizations and repository portability."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from bioai_interp.protocol import find_repo_root

VALID_RULE_TRIGGERS: frozenset[str] = frozenset(
    {"always_on", "model_decision", "glob", "manual"}
)
MAX_RULE_FILE_BYTES: int = 24_000

KNOWN_ANTIGRAVITY_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "write_file",
        "edit_file",
        "run_command",
        "search_web",
        "send_message",
        "ask_question",
        "list_resources",
        "read_resource",
        "call_mcp_tool",
        "invoke_subagent",
        "define_subagent",
        "manage_subagents",
        "manage_task",
        "schedule",
        "update_focus",
        "update_steps",
    }
)

_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,63}$")
_CONCRETE_MACHINE_PATH_RE = re.compile(
    r"(?:/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/|[A-Za-z]:\\[A-Za-z0-9._-]+\\)"
)


class AgentsValidationReport(BaseModel):
    """Structured lint result for .agents/ configuration and repository portability."""

    repo_root: str
    passed: bool
    rules_checked: int = 0
    agents_checked: int = 0
    skills_checked: int = 0
    errors: list[str] = Field(default_factory=list)


def parse_yaml_frontmatter(path: Path) -> tuple[dict[str, Any] | None, str]:
    """Parse leading YAML frontmatter delimited by `---` lines."""
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n") and not text.startswith("---\r\n"):
        return None, text

    lines = text.splitlines()
    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError(f"Unclosed YAML frontmatter delimiter in {path.name}.")

    fm_text = "\n".join(lines[1:end_idx])
    parsed = yaml.safe_load(fm_text)
    if not isinstance(parsed, dict):
        raise ValueError(f"YAML frontmatter in {path.name} must be a mapping.")
    body = "\n".join(lines[end_idx + 1 :])
    return parsed, body


def validate_agents_workspace(repo_root: Path | None = None) -> AgentsValidationReport:
    """Validate AGENTS.md, .agents/rules, .agents/agents, .agents/skills, environment.json, and portability."""
    root = repo_root.resolve() if repo_root is not None else find_repo_root()
    errors: list[str] = []
    rules_checked = 0
    agents_checked = 0
    skills_checked = 0

    agents_md = root / "AGENTS.md"
    if not agents_md.is_file():
        errors.append("Missing root AGENTS.md file.")
    elif agents_md.stat().st_size > MAX_RULE_FILE_BYTES:
        errors.append(f"AGENTS.md exceeds {MAX_RULE_FILE_BYTES} bytes limit.")

    agents_dir = root / ".agents"
    if not agents_dir.is_dir():
        errors.append("Missing .agents/ directory.")
        return AgentsValidationReport(repo_root=str(root), passed=False, errors=errors)

    # 1. Validate .agents/rules/*.md (flat directory scanning requirement)
    rules_dir = agents_dir / "rules"
    if not rules_dir.is_dir():
        errors.append("Missing .agents/rules/ directory.")
    else:
        for nested in rules_dir.rglob("*.md"):
            if nested.parent != rules_dir:
                rel = nested.relative_to(root)
                errors.append(f"Rule file '{rel}' is nested; .agents/rules/ must be flat.")

        rule_files = sorted(rules_dir.glob("*.md"))
        if not rule_files:
            errors.append("No rule files found in .agents/rules/.")

        for rule_file in rule_files:
            rules_checked += 1
            rel = rule_file.relative_to(root)
            if rule_file.stat().st_size > MAX_RULE_FILE_BYTES:
                errors.append(f"Rule '{rel}' exceeds {MAX_RULE_FILE_BYTES} bytes limit.")
            try:
                fm, body = parse_yaml_frontmatter(rule_file)
            except (ValueError, yaml.YAMLError) as exc:
                errors.append(f"Rule '{rel}' has invalid YAML frontmatter: {exc}")
                continue
            if fm is None:
                errors.append(f"Rule '{rel}' is missing required YAML frontmatter.")
                continue

            trigger = fm.get("trigger")
            if not isinstance(trigger, str) or trigger not in VALID_RULE_TRIGGERS:
                errors.append(
                    f"Rule '{rel}' has invalid trigger '{trigger}'; "
                    f"expected one of {sorted(VALID_RULE_TRIGGERS)}."
                )
            if trigger == "model_decision":
                desc = fm.get("description")
                if not isinstance(desc, str) or not desc.strip():
                    errors.append(f"Rule '{rel}' with trigger 'model_decision' requires description.")
            if trigger == "glob":
                globs = fm.get("globs", fm.get("glob"))
                if not isinstance(globs, str) or not globs.strip():
                    errors.append(f"Rule '{rel}' with trigger 'glob' requires non-empty globs.")
            if not body.strip():
                errors.append(f"Rule '{rel}' has an empty Markdown body.")

    # 2. Validate .agents/agents/*.md
    subagents_dir = agents_dir / "agents"
    if subagents_dir.is_dir():
        for agent_file in sorted(subagents_dir.glob("*.md")):
            agents_checked += 1
            rel = agent_file.relative_to(root)
            try:
                fm, body = parse_yaml_frontmatter(agent_file)
            except (ValueError, yaml.YAMLError) as exc:
                errors.append(f"Custom agent '{rel}' has invalid YAML frontmatter: {exc}")
                continue
            if fm is None:
                errors.append(f"Custom agent '{rel}' is missing YAML frontmatter.")
                continue
            for req_key in ("name", "description"):
                val = fm.get(req_key)
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"Custom agent '{rel}' requires non-empty '{req_key}'.")
            tools = fm.get("tools", [])
            if not isinstance(tools, list):
                errors.append(f"Custom agent '{rel}' field 'tools' must be a list.")
            else:
                unknown = [t for t in tools if t not in KNOWN_ANTIGRAVITY_TOOLS]
                if unknown:
                    errors.append(f"Custom agent '{rel}' lists unrecognized tools: {unknown}")
            if not body.strip():
                errors.append(f"Custom agent '{rel}' has an empty system prompt body.")

    # 3. Validate .agents/skills/*/SKILL.md
    skills_dir = agents_dir / "skills"
    if skills_dir.is_dir():
        for skill_subdir in sorted(p for p in skills_dir.iterdir() if p.is_dir()):
            skill_md = skill_subdir / "SKILL.md"
            if not skill_md.is_file():
                errors.append(
                    f"Skill directory '{skill_subdir.relative_to(root)}' is missing SKILL.md."
                )
                continue
            skills_checked += 1
            rel = skill_md.relative_to(root)
            try:
                fm, body = parse_yaml_frontmatter(skill_md)
            except (ValueError, yaml.YAMLError) as exc:
                errors.append(f"Skill '{rel}' has invalid YAML frontmatter: {exc}")
                continue
            if fm is None:
                errors.append(f"Skill '{rel}' is missing YAML frontmatter.")
                continue
            name = fm.get("name")
            if not isinstance(name, str) or not _SKILL_NAME_RE.match(name):
                errors.append(f"Skill '{rel}' has invalid lowercase hyphenated name '{name}'.")
            desc = fm.get("description")
            if not isinstance(desc, str) or not desc.strip():
                errors.append(f"Skill '{rel}' requires non-empty description.")
            if not body.strip():
                errors.append(f"Skill '{rel}' has an empty instruction body.")

    # 4. Validate .agents/environment.json
    env_json = agents_dir / "environment.json"
    if env_json.is_file():
        try:
            env_cfg = json.loads(env_json.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            errors.append(f".agents/environment.json is not valid JSON: {exc}")
        else:
            install_cmd = env_cfg.get("install") if isinstance(env_cfg, dict) else None
            if not isinstance(install_cmd, str) or not install_cmd.strip():
                errors.append(".agents/environment.json must define a non-empty 'install' command.")
            else:
                tokens = install_cmd.strip().split()
                script_tok = (
                    tokens[1]
                    if len(tokens) >= 2 and tokens[0] in {"bash", "sh"}
                    else tokens[0]
                )
                if script_tok.startswith("./"):
                    script_path = root / script_tok[2:]
                    if not script_path.is_file():
                        errors.append(
                            f".agents/environment.json references missing script '{script_tok}'."
                        )

    # 5. Portability check across tracked configuration, workflow, source, and test files
    scan_paths: list[Path] = []
    for top in ("AGENTS.md", "README.md", "pyproject.toml", "LICENSE"):
        p = root / top
        if p.is_file():
            scan_paths.append(p)
    for folder in (".agents", ".github", "protocol", "scripts", "src", "tests"):
        d = root / folder
        if d.is_dir():
            scan_paths.extend(
                p
                for p in d.rglob("*")
                if p.is_file()
                and "__pycache__" not in p.parts
                and p.suffix in {".md", ".py", ".sh", ".json", ".yaml", ".yml", ".toml", ".sha256"}
            )

    for file_path in scan_paths:
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        match = _CONCRETE_MACHINE_PATH_RE.search(text)
        if match:
            errors.append(
                f"Hardcoded machine-specific path '{match.group(0)}' detected in "
                f"'{file_path.relative_to(root)}'."
            )

    return AgentsValidationReport(
        repo_root=str(root),
        passed=len(errors) == 0,
        rules_checked=rules_checked,
        agents_checked=agents_checked,
        skills_checked=skills_checked,
        errors=errors,
    )
