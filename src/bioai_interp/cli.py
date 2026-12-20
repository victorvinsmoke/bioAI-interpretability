"""Command-line interface for bioAI-interpretability (`bioai-interp`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bioai_interp.agents_lint import validate_agents_workspace
from bioai_interp.env import configure_headless_env, detect_environment
from bioai_interp.protocol import verify_protocol_integrity
from bioai_interp.verifier import verify_case_study


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _cmd_env(args: argparse.Namespace) -> int:
    configure_headless_env()
    report = detect_environment()
    if args.json:
        _print_json(report.model_dump())
    else:
        gpu_desc = ", ".join(
            f"{acc.backend}({len(acc.devices)})" for acc in report.accelerators if acc.available
        ) or "none (CPU-only)"
        print(f"OS: {report.os_name} {report.os_release} ({report.machine})")
        print(f"Python: {report.python_version} (venv={report.in_virtualenv})")
        print(
            f"Compute: {report.cpu_count_logical} logical CPUs, "
            f"RAM={report.memory_total_gb} GiB, GPU={gpu_desc}"
        )
        print(
            f"Runtime: headless={report.is_headless}, container={report.in_container}, "
            f"remote_agent={report.is_remote_agent}"
        )
        print(
            f"Recommended profile: {report.recommended_profile} "
            f"(threads={report.recommended_threads})"
        )
    return 0


def _cmd_protocol_verify(args: argparse.Namespace) -> int:
    protocol_dir = Path(args.protocol_dir) if args.protocol_dir else None
    result = verify_protocol_integrity(protocol_dir)
    if args.json:
        _print_json(result.model_dump())
    else:
        status = "OK" if result.valid else "FAILED"
        print(f"[{status}] {result.message}")
        if result.actual_sha256:
            print(f"SHA-256: {result.actual_sha256}")
    return 0 if result.valid else 1


def _cmd_validate_agents(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root) if args.repo_root else None
    report = validate_agents_workspace(repo_root)
    if args.json:
        _print_json(report.model_dump())
    else:
        status = "OK" if report.passed else "FAILED"
        print(
            f"[{status}] Checked {report.rules_checked} rules, "
            f"{report.agents_checked} custom agents, {report.skills_checked} skills."
        )
        for err in report.errors:
            print(f"  - ERROR: {err}")
    return 0 if report.passed else 1


def _cmd_verify_case(args: argparse.Namespace) -> int:
    configure_headless_env()
    protocol_dir = Path(args.protocol_dir) if args.protocol_dir else None
    report = verify_case_study(
        Path(args.case_dir),
        protocol_dir=protocol_dir,
        rerun=args.rerun,
        rerun_tolerance=args.tolerance,
    )
    if args.json:
        _print_json(report.model_dump())
    else:
        status = "PASSED" if report.passed else "FAILED"
        print(f"[{status}] Case verification: {report.case_dir}")
        for chk in report.checks:
            mark = "PASS" if chk.passed else "FAIL"
            print(f"  [{mark}] {chk.name}: {chk.detail}")
        if report.hypothesis_falsified:
            print("  [INFO] Hypothesis falsified by criteria:")
            for item in report.triggered_falsification_criteria:
                print(f"    - {item}")
    return 0 if report.passed else 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    configure_headless_env()
    env_report = detect_environment()
    proto_result = verify_protocol_integrity()
    agents_report = validate_agents_workspace()
    overall = proto_result.valid and agents_report.passed

    if args.json:
        _print_json(
            {
                "passed": overall,
                "environment": env_report.model_dump(),
                "protocol": proto_result.model_dump(),
                "agents": agents_report.model_dump(),
            }
        )
    else:
        print(
            f"[ENV] {env_report.os_name} ({env_report.machine}), Python {env_report.python_version}, "
            f"CPUs={env_report.cpu_count_logical}, profile={env_report.recommended_profile}"
        )
        print(f"[PROTOCOL] {'OK' if proto_result.valid else 'FAILED'} — {proto_result.message}")
        print(
            f"[AGENTS] {'OK' if agents_report.passed else 'FAILED'} — "
            f"{agents_report.rules_checked} rules, {agents_report.agents_checked} agents, "
            f"{agents_report.skills_checked} skills"
        )
        for err in agents_report.errors:
            print(f"  - {err}")
    return 0 if overall else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bioai-interp",
        description="CPU-first biological AI mechanistic interpretability infrastructure CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doctor = sub.add_parser("doctor", help="Run environment, protocol, and .agents/ health checks.")
    p_doctor.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_doctor.set_defaults(func=_cmd_doctor)

    p_env = sub.add_parser("env", help="Detect hardware, container, headless, and package state.")
    p_env.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_env.set_defaults(func=_cmd_env)

    p_proto = sub.add_parser("protocol", help="Frozen scientific protocol operations.")
    proto_sub = p_proto.add_subparsers(dest="protocol_command", required=True)
    p_proto_verify = proto_sub.add_parser("verify", help="Verify PROTOCOL.md SHA-256 integrity.")
    p_proto_verify.add_argument("--protocol-dir", default=None, help="Override protocol directory.")
    p_proto_verify.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_proto_verify.set_defaults(func=_cmd_protocol_verify)

    p_agents = sub.add_parser("validate-agents", help="Validate .agents/ rules, agents, skills, and portability.")
    p_agents.add_argument("--repo-root", default=None, help="Override repository root directory.")
    p_agents.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_agents.set_defaults(func=_cmd_validate_agents)

    p_case = sub.add_parser("verify-case", help="Deterministically verify a case_study directory.")
    p_case.add_argument("case_dir", help="Path to the case_study directory.")
    p_case.add_argument("--protocol-dir", default=None, help="Override protocol directory.")
    p_case.add_argument(
        "--rerun",
        action="store_true",
        help="Re-execute reproduce_command cleanly with fixed seed and compare metrics.",
    )
    p_case.add_argument(
        "--tolerance",
        type=float,
        default=1e-6,
        help="Absolute tolerance for clean rerun metric comparison (default: 1e-6).",
    )
    p_case.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_case.set_defaults(func=_cmd_verify_case)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
