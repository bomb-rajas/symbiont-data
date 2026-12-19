"""Markdown data card built from a dataset's info.json, its forensics summary and its release record."""

from __future__ import annotations

import re

REQUIRED_INFO = ("codebase_version", "robot_type", "fps", "total_episodes", "total_frames", "features")
CARD_FIELDS = ("Dataset", "Source revision", "Manifest SHA-256", "Parent manifest SHA-256", "Tool", "Forensics")
_FIELD = re.compile(r"^- \*\*(.+?):\*\* (.*)$")


def card_fields(text: str) -> dict[str, str]:
    """Label -> value for every `- **Label:** value` line of a card."""
    return {m.group(1): m.group(2).strip() for m in map(_FIELD.match, text.splitlines()) if m}


def render_card(info: dict, forensics: dict, manifest: dict) -> str:
    missing = [k for k in REQUIRED_INFO if k not in info]
    if missing:
        raise ValueError(f"info.json lacks required keys: {', '.join(missing)}")
    lin = manifest["lineage"]
    tool = lin["tool"]
    f = forensics
    parent = lin["parent_manifest_sha256"] or "none (first release)"
    video = "checked" if f["videos"] else "not checked"
    return "\n".join([
        f"# Data card: {lin['source_dataset']}",
        "",
        f"- **Dataset:** {lin['source_dataset']} (robot_type {info['robot_type']}, codebase {info['codebase_version']})",
        f"- **Source revision:** {lin['source_revision']}",
        f"- **Manifest SHA-256:** {manifest['manifest_sha256']}",
        f"- **Parent manifest SHA-256:** {parent}",
        f"- **Tool:** {tool['name']} {tool['version']} (git {tool['git_sha']})",
        f"- **Forensics:** non-finite {f['nonfinite']}; timestamp issues: non-monotonic {f['ts_non_monotonic']}, "
        f"duplicates {f['ts_duplicates']}, dropped {f['ts_dropped']}; action-state best lag "
        f"{f['lag_best_k']} frames ({f['lag_best_ms']:.0f} ms); videos {video}",
        "",
        "## Contents",
        "",
        f"- episodes {info['total_episodes']}, frames {info['total_frames']}, tasks {f['tasks']}, "
        f"fps {info['fps']}, dof {f['dof']}",
        f"- features: {', '.join(info['features'])}",
        f"- splits: {info.get('splits')}",
        "",
        "## Checks",
        "",
        f"- joint names: {'match so101_6dof' if f['registry_match'] else 'no registry match (unconfirmed)'}",
        f"- frames per episode: min {f['ep_len_min']} / median {f['ep_len_median']:g} / max {f['ep_len_max']}",
        f"- max |dt - 1/fps|: {f['dt_max_dev_s']:.2e} s",
        "",
    ])
