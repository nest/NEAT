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

With ``--issue``, the report, together with the outcome of the canary run, is
posted to a tracking issue with the GitHub CLI ``gh``: the open issue is
updated, or a new one is opened. When there is nothing to report, an open
issue is closed.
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
from run import load_configs  # noqa: E402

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
    Find NEST tags newer than the newest one tested.

    Parameters
    ----------
    configs: dict
        The CI configurations, see :func:`run.load_configs`

    Returns
    -------
    list of str
        One markdown line per finding
    """
    tested = {config["nest"] for config in configs.values() if config["nest"]}
    if not tested:
        return []
    newest_tested = max(parse_nest_tag(tag) for tag in tested)

    newer = []
    for tag in fetch_json(NEST_TAGS_URL):
        key = parse_nest_tag(tag["name"])
        if key is not None and key > newest_tested:
            newer.append((key, tag["name"]))
    return [
        f"- NEST `{name}` is newer than the newest NEST tested "
        f"(`{max(tested, key=parse_nest_tag)}`)"
        for _, name in sorted(newer)
    ]


def check_pip_pins(configs):
    """
    Find newer PyPI releases of the packages pinned with ``==``.

    For each pin, the newest release in the same major series is reported,
    as pins of older series (e.g. ``neuron==8.2.4``) deliberately test a
    legacy version, as well as the newest release overall.

    Parameters
    ----------
    configs: dict
        The CI configurations, see :func:`run.load_configs`

    Returns
    -------
    list of str
        One markdown line per finding
    """
    pins = {}
    for name, config in configs.items():
        for requirement in config["pip"]:
            match = re.fullmatch(r"([A-Za-z0-9_.\-]+)==([^\s;]+)", requirement)
            if match:
                pins.setdefault(match.groups(), []).append(name)

    findings = []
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

        updates = []
        if newest_in_series > pinned_key:
            updates.append(f"`{format_version(newest_in_series)}` in the same series")
        if newest > newest_in_series:
            updates.append(f"`{format_version(newest)}` overall")
        if updates:
            findings.append(
                f"- `{package}=={pinned}` ({', '.join(config_names)}): "
                f"newer release {' and '.join(updates)}"
            )
    return findings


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


def make_report(configs, canary_result=None, run_url=None):
    """
    Collect all findings into a markdown report.

    Parameters
    ----------
    configs: dict
        The CI configurations, see :func:`run.load_configs`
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

    for heading, findings in (
        ("NEST", check_nest(configs)),
        ("Pinned packages", check_pip_pins(configs)),
        ("Python", check_python(configs, datetime.date.today())),
    ):
        if findings:
            sections.append(f"## {heading}\n\n" + "\n".join(findings))

    if not sections:
        return None
    return (
        "Generated by `ci/check_updates.py`. Update the versions in "
        "`ci/matrix.toml` where appropriate; this issue is updated weekly and "
        "closed once there is nothing left to report.\n\n" + "\n\n".join(sections)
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
    args = parser.parse_args()

    report = make_report(load_configs(), args.canary_result, args.run_url)
    if args.issue:
        update_issue(report)
    else:
        print(report or "Nothing to report.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
