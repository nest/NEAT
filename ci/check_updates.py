# -*- coding: utf-8 -*-
#
# check_updates.py
#
# This file is part of NEST.
#
# Copyright (C) 2004 The NEST Initiative
#
# NEST is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#
# NEST is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with NEST.  If not, see <http://www.gnu.org/licenses/>.

"""
Report newer releases of the dependencies that NEAT's CI configurations pin.

The weekly canary workflow (.github/workflows/canary.yml) runs every
configuration of ci/matrix.toml against the newest releases of the unpinned
dependencies (``ci/run.py --latest``). Pinned versions are not covered by such
a run, so this script compares them with what upstream has released:

* NEST git tags (``nest`` keys) against the tags of nest/nest-simulator,
* ``==`` pins in ``pip`` lists against the releases on PyPI,
* the Python versions of the configurations against the supported ones.

Usage (requires Python >= 3.11 and network access)::

    python ci/check_updates.py           # print the report
    python ci/check_updates.py --issue --canary-result failure --run-url URL
    python ci/check_updates.py --apply pr_body.md

With ``--issue``, the report, together with the outcome of the canary run, is
posted to a tracking issue with the GitHub CLI ``gh``: the open issue is
updated, or a new one is opened. When there is nothing to report, an open
issue is closed.

With ``--apply``, the updates that stay within the tested release series
(a newer NEST tag of the same major.minor version, the newest release of a
pinned package with the same major version) are written to ci/matrix.toml,
for the canary workflow to propose in a pull request.
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import CI_DIR, load_configs  # noqa: E402

ISSUE_TITLE = "Dependency update report"
NEST_TAGS_URL = "https://api.github.com/repos/nest/nest-simulator/tags?per_page=100"
PYPI_URL = "https://pypi.org/pypi/{}/json"
PYTHON_CYCLES_URL = "https://endoflife.date/api/python.json"


def fetch_json(url):
    """
    Download and decode a JSON document.

    GitHub API requests are authenticated with ``$GITHUB_TOKEN`` when it is
    set, which raises the rate limit.

    Parameters
    ----------
    url: str
        The URL

    Returns
    -------
    dict or list
        The decoded document
    """
    request = urllib.request.Request(url)
    token = os.environ.get("GITHUB_TOKEN")
    if token and url.startswith("https://api.github.com/"):
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def parse_nest_tag(tag):
    """
    Convert a NEST release tag to a sortable key.

    Parameters
    ----------
    tag: str
        Tag such as ``v3.10``, ``v3.8.1`` or ``v3.11_rc2``

    Returns
    -------
    tuple of int or None
        (major, minor, patch, release candidate), where final releases sort
        after their release candidates, or None for other tags
    """
    match = re.fullmatch(r"v(\d+)\.(\d+)(?:\.(\d+))?(?:_rc(\d+))?", tag)
    if match is None:
        return None
    major, minor, patch, rc = match.groups()
    return (
        int(major),
        int(minor),
        int(patch or 0),
        int(rc) if rc else sys.maxsize,
    )


def parse_version(version):
    """
    Convert a final-release version string to a sortable key.

    Parameters
    ----------
    version: str
        Version such as ``8.2.4``

    Returns
    -------
    tuple of int or None
        The version components, or None for pre-, post- and dev-releases
    """
    if re.fullmatch(r"\d+(\.\d+)*", version) is None:
        return None
    return tuple(int(part) for part in version.split("."))


def check_nest(configs):
    """
    Find NEST tags newer than the newest one tested, and newer tags in the
    release series (major.minor) of each tested tag.

    Moving a configuration to a newer tag of its own series (e.g.
    ``v3.11_rc2`` to ``v3.11_rc4`` or ``v3.11``, ``v3.10`` to ``v3.10.1``)
    can be applied automatically. Its name is updated along with the tag when
    it contains the tag's version, e.g. ``nest3.11rc2``. A new series needs a
    new configuration, which is only reported.

    Parameters
    ----------
    configs: dict
        The CI configurations, see :func:`run.load_configs`

    Returns
    -------
    findings: list of str
        One markdown line per finding
    updates: list of tuple
        The applicable updates as (description, replacements), where the
        replacements are (old, new) text pairs in ci/matrix.toml
    """
    tested = {config["nest"] for config in configs.values() if config["nest"]}
    if not tested:
        return [], []
    newest_tested = max(tested, key=parse_nest_tag)

    tags = [tag["name"] for tag in fetch_json(NEST_TAGS_URL)]
    tags = sorted(
        (tag for tag in tags if parse_nest_tag(tag) is not None), key=parse_nest_tag
    )

    findings = [
        f"- NEST `{tag}` is newer than the newest NEST tested (`{newest_tested}`)"
        for tag in tags
        if parse_nest_tag(tag) > parse_nest_tag(newest_tested)
    ]

    updates = []
    for old_tag in sorted(tested, key=parse_nest_tag):
        old_key = parse_nest_tag(old_tag)
        same_series = [tag for tag in tags if parse_nest_tag(tag)[:2] == old_key[:2]]
        new_tag = same_series[-1] if same_series else old_tag
        if parse_nest_tag(new_tag) <= old_key:
            continue

        replacements = [(f'nest = "{old_tag}"', f'nest = "{new_tag}"')]
        # configuration names hold the version as e.g. "3.11rc2"
        replacements += rename_configs(
            [name for name, config in configs.items() if config["nest"] == old_tag],
            old_tag.removeprefix("v").replace("_", ""),
            new_tag.removeprefix("v").replace("_", ""),
        )
        updates.append((f"NEST `{old_tag}` → `{new_tag}`", replacements))
    return findings, updates


def rename_configs(names, old_version, new_version):
    """
    Replacements in ci/matrix.toml that update the version in configuration
    names, e.g. ``neuron8.2.4`` to ``neuron8.2.7``, along with the version
    the configuration tests.

    Parameters
    ----------
    names: list of str
        Names of the configurations whose version changes
    old_version: str
        The version as it appears in the names
    new_version: str
        The version to put in its place

    Returns
    -------
    list of tuple
        (old, new) text pairs, for the names that contain ``old_version``
    """
    return [
        (f'[config."{name}"]', f'[config."{name.replace(old_version, new_version)}"]')
        for name in names
        if old_version in name
    ]


def check_pip_pins(configs):
    """
    Find newer PyPI releases of the packages pinned with ``==``.

    For each pin, the newest release in the same major series is reported,
    as pins of older series (e.g. ``neuron==8.2.4``) deliberately test a
    legacy version, as well as the newest release overall. Moving the pin to
    the newest release of its series can be applied automatically.

    Parameters
    ----------
    configs: dict
        The CI configurations, see :func:`run.load_configs`

    Returns
    -------
    findings: list of str
        One markdown line per finding
    updates: list of tuple
        The applicable updates as (description, replacements), where the
        replacements are (old, new) text pairs in ci/matrix.toml
    """
    pins = {}
    for name, config in configs.items():
        for requirement in config["pip"]:
            match = re.fullmatch(r"([A-Za-z0-9_.\-]+)==([^\s;]+)", requirement)
            if match:
                pins.setdefault(match.groups(), []).append(name)

    findings, updates = [], []
    for (package, pinned), config_names in sorted(pins.items()):
        pinned_key = parse_version(pinned)
        releases = fetch_json(PYPI_URL.format(package))["releases"]
        keys = [
            key
            for version, files in releases.items()
            if files and (key := parse_version(version)) is not None
        ]
        newest = max(keys)
        newest_in_series = max(key for key in keys if key[0] == pinned_key[0])

        newer = []
        if newest_in_series > pinned_key:
            new_version = format_version(newest_in_series)
            newer.append(f"`{new_version}` in the same series")
            replacements = [(f'"{package}=={pinned}"', f'"{package}=={new_version}"')]
            replacements += rename_configs(config_names, pinned, new_version)
            updates.append((f"`{package}=={pinned}` → `{new_version}`", replacements))
        if newest > newest_in_series:
            newer.append(f"`{format_version(newest)}` overall")
        if newer:
            findings.append(
                f"- `{package}=={pinned}` ({', '.join(config_names)}): "
                f"newer release {' and '.join(newer)}"
            )
    return findings, updates


def format_version(key):
    """
    Convert a key of :func:`parse_version` back to a version string.

    Parameters
    ----------
    key: tuple of int
        The version components

    Returns
    -------
    str
        The version string
    """
    return ".".join(str(part) for part in key)


def check_python(configs, today):
    """
    Compare the Python versions of the configurations with the released
    Python versions that are still supported upstream.

    Parameters
    ----------
    configs: dict
        The CI configurations, see :func:`run.load_configs`
    today: datetime.date
        The date to compare release and end-of-life dates with

    Returns
    -------
    list of str
        One markdown line per finding
    """
    tested = {config["python"] for config in configs.values()}

    findings = []
    for cycle in fetch_json(PYTHON_CYCLES_URL):
        version = cycle["cycle"]
        released = datetime.date.fromisoformat(cycle["releaseDate"]) <= today
        # "eol" is a date, or False while no date has been announced
        end_of_life = bool(cycle["eol"]) and (
            datetime.date.fromisoformat(cycle["eol"]) <= today
        )
        if released and not end_of_life and version not in tested:
            findings.append(f"- Python {version} is supported but not tested")
        elif end_of_life and version in tested:
            findings.append(
                f"- Python {version} is tested but reached its end of life "
                f"on {cycle['eol']}"
            )
    return findings


def make_report(findings, canary_result=None, run_url=None):
    """
    Collect all findings into a markdown report.

    Parameters
    ----------
    findings: dict
        Section heading mapped to the markdown lines of its findings
    canary_result: str or None
        Outcome of the canary run as GitHub Actions reports it (``success``,
        ``failure``, ``cancelled``), or None if there was no run. Defaults
        to None
    run_url: str or None
        Link to the canary run. Defaults to None

    Returns
    -------
    str or None
        The report, or None if there is nothing to report
    """
    sections = []
    if canary_result not in (None, "success"):
        link = f" ([run]({run_url}))" if run_url else ""
        sections.append(
            "## Canary run\n\n"
            f"Testing against the newest dependency releases: "
            f"**{canary_result}**{link}. Run `python ci/run.py <config> --latest` "
            "to reproduce it locally."
        )

    for heading, lines in findings.items():
        if lines:
            sections.append(f"## {heading}\n\n" + "\n".join(lines))

    if not sections:
        return None
    return (
        "Generated by `ci/check_updates.py`. Updates within the tested release "
        "series are proposed in a pull request; update the other versions in "
        "`ci/matrix.toml` where appropriate. This issue is updated weekly and "
        "closed once there is nothing left to report.\n\n" + "\n\n".join(sections)
    )


def apply_updates(updates):
    """
    Write updates to ci/matrix.toml and describe them for a pull request.

    Parameters
    ----------
    updates: list of tuple
        (description, replacements) pairs, see :func:`check_nest` and
        :func:`check_pip_pins`

    Returns
    -------
    str or None
        Markdown description of the updates, or None if there are none
    """
    if not updates:
        return None

    matrix_path = CI_DIR / "matrix.toml"
    text = matrix_path.read_text()
    for _, replacements in updates:
        for old, new in replacements:
            text = text.replace(old, new)
    matrix_path.write_text(text)

    lines = "\n".join(f"- {description}" for description, _ in updates)
    return (
        "Generated by `ci/check_updates.py`: moves the versions pinned in "
        "`ci/matrix.toml` to the newest release of their series.\n\n"
        f"{lines}\n\n"
        "Check whether configurations moved from a release candidate to a "
        "final release still need `experimental = true`."
    )


def update_issue(report):
    """
    Post the report to the tracking issue with the GitHub CLI.

    Parameters
    ----------
    report: str or None
        The report, see :func:`make_report`. None closes an open issue
    """
    open_issues = json.loads(
        subprocess.run(
            [
                "gh",
                "issue",
                "list",
                "--state=open",
                f"--search={ISSUE_TITLE} in:title",
                "--json=number,title",
            ],
            capture_output=True,
            check=True,
            text=True,
        ).stdout
    )
    # the search also matches titles that only contain ISSUE_TITLE
    numbers = [str(i["number"]) for i in open_issues if i["title"] == ISSUE_TITLE]

    if report is None:
        for number in numbers:
            subprocess.run(
                ["gh", "issue", "close", number, "--comment=Nothing left to report."],
                check=True,
            )
    elif numbers:
        subprocess.run(
            ["gh", "issue", "edit", numbers[0], f"--body={report}"], check=True
        )
    else:
        subprocess.run(
            ["gh", "issue", "create", f"--title={ISSUE_TITLE}", f"--body={report}"],
            check=True,
        )


def main():
    """
    Parse the command line, then print the report or post it to the
    tracking issue.

    Returns
    -------
    int
        Exit code, always 0: findings are reported, not treated as errors
    """
    parser = argparse.ArgumentParser(
        description="Report newer releases of the dependencies pinned in "
        "ci/matrix.toml."
    )
    parser.add_argument(
        "--issue",
        action="store_true",
        help=f"post the report to the open issue titled '{ISSUE_TITLE}' "
        "with the GitHub CLI",
    )
    parser.add_argument(
        "--canary-result",
        help="outcome of the canary run (success, failure, cancelled)",
    )
    parser.add_argument("--run-url", help="link to the canary run")
    parser.add_argument(
        "--apply",
        metavar="BODY_FILE",
        help="write the updates within the tested release series to "
        "ci/matrix.toml, and their description for a pull request to "
        "BODY_FILE; the file is not created when there are no updates",
    )
    args = parser.parse_args()

    configs = load_configs()
    nest_findings, nest_updates = check_nest(configs)
    pip_findings, pip_updates = check_pip_pins(configs)
    findings = {
        "NEST": nest_findings,
        "Pinned packages": pip_findings,
        "Python": check_python(configs, datetime.date.today()),
    }

    report = make_report(findings, args.canary_result, args.run_url)
    if args.issue:
        update_issue(report)
    else:
        print(report or "Nothing to report.")

    if args.apply:
        body = apply_updates(nest_updates + pip_updates)
        if body:
            with open(args.apply, "w") as f:
                f.write(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
