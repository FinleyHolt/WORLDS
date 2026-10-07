"""Which attempt is an episode's result, and which episodes a reader scores — one definition, every reader.

A run's ledger is ``<run>/episodes.jsonl``, one flat row per ATTEMPT as
``benchmarks.citynav.run.record.ledger_row`` writes it, ``workdir``
relative to the ledger's directory. The run's identity is the root's
``run_manifest.json``. An episode can be attempted more than once (an infra
casualty is re-queued; two workers can fly one episode).

THE RULE, defined here and nowhere else: an episode's result is its
FIRST FULLY COMPLETE attempt, ordered by attempt START time.

    fully complete  the row carries metrics and its ``status`` is ``ok``
    start time      the ``citynav_<YYYYmmdd>_<HHMMSS>_...`` stamp on the
                    workdir the attempt was launched into

START, not completion: the ledger appends when an attempt finishes, so
completion order would pick whichever replicate ran fastest.

``status`` is ``ok``, ``crashed`` (a scored failure, in the denominator,
counted apart) or ``infra`` (dropped at read time; the rule is on
``benchmarks.citynav.run.record.infra_row``).

Fallbacks for an episode with no complete attempt, in order: the LAST
attempt carrying metrics (a crashed episode still reports, and a re-claimed
retry still supersedes its earlier failure), then the LAST attempt at all,
so an episode with only unscored rows keeps its slot in the read rather
than vanishing from it.

An episode is SCORED when its picked attempt carries ``metrics.SR``.
``load_scored`` is the one read every reader starts from: the pick,
restricted (``--episodes-of``) before a number is derived, scored episodes
only. A read never shrinks its denominator in silence: unless
``allow_partial`` (``--allow-partial``), it refuses when the scored set is
not the whole selection (the manifest's ``selection.episode_ids``, or what
``--episodes-of`` names), id by id.

Stdlib only, apart from two file-name constants, so the batch driver
(``benchmarks.citynav.run.cli``, for its done-set) and the analysis CLIs can
both import it without a cycle.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable

from benchmarks.citynav.episodes import EPISODES_JSONL
from benchmarks.citynav.run_manifest import MANIFEST_NAME

# ---------------------------------------------------------------------------
# One row
# ---------------------------------------------------------------------------


def metrics(row: dict) -> dict:
    """This row's scored metrics dict, or ``{}``."""
    return row.get("metrics") or {}


def episode_id(row: dict) -> str | None:
    """This row's episode id, else None."""
    eid = row.get("episode_id")
    return str(eid) if eid else None


def is_crashed(row: dict) -> bool:
    """True for a scored failure (``status: crashed``). Not complete: a clean
    attempt of the same episode wins over it."""
    return row.get("status") == "crashed"


def is_infra_abort(row: dict) -> bool:
    """True when the attempt never got a fair run (``status: infra``,
    ``record.infra_row``). Dropped at read time, so it never represents its
    episode, even through the fallback; the driver's done-set asks the same
    predicate (:func:`done_qualify`)."""
    return row.get("status") == "infra"


def is_complete(row: dict, m: dict | None = None) -> bool:
    """It carries metrics and its ``status`` is ``ok``. A ``crashed`` row
    represents its episode only through the metrics-bearing fallback."""
    if m is None:
        m = metrics(row)
    return bool(m) and row.get("status") == "ok"


# ---------------------------------------------------------------------------
# When the attempt started
# ---------------------------------------------------------------------------

# The stamp ``run.record.mint_workdir`` puts on an attempt's directory.
# Narrow on purpose: it never matches a run-root name such as
# ``citynav_<split>_<Y-m-d>_<H-M-S>``.
_ATTEMPT_STAMP_RE = re.compile(r"citynav_(\d{8}_\d{6})")


def attempt_stamp(row: dict) -> str:
    """The attempt's START time off ``row["workdir"]``, as a sortable
    ``YYYYmmdd_HHMMSS``; "" (sorting first) when there is none."""
    recorded = row.get("workdir")
    if recorded:
        m = _ATTEMPT_STAMP_RE.search(PurePosixPath(str(recorded)).name)
        if m:
            return m.group(1)
    return ""


# ---------------------------------------------------------------------------
# The pick
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Attempt:
    """One ledger row, with everything the pick needs decided at read."""

    episode_id: str
    row: dict
    metrics: dict
    stamp: str
    seq: int
    complete: bool

    @property
    def key(self) -> tuple[str, int]:
        """Deterministic ordering: attempt START, then read order."""
        return (self.stamp, self.seq)


@dataclass(frozen=True)
class ReadStats:
    """What the read SAW, so a caller can print an honest denominator."""

    rows: int
    keyed: int
    no_metrics: int
    # ``crashed`` attempts: in the SR denominator, counted apart.
    crashed: int
    # ``infra`` attempts: dropped from SR, counted.
    infra: int
    # The episodes an ``infra`` row names: the ones a resume re-queues.
    infra_episodes: frozenset[str]
    # Non-blank ledger lines that are not a JSON object (a partial write).
    undecodable: int
    # ``(episode, error)`` for every ``infra`` row, in ledger order: what
    # kept each attempt from a fair run.
    infra_errors: tuple[tuple[str, str], ...] = ()

    def infra_histogram(self, episodes: Iterable[str] | None = None) -> dict[str, int]:
        """The infra attempts' errors, counted, most common first; over
        ``episodes`` only when given."""
        keep = None if episodes is None else set(episodes)
        hist = Counter(err for eid, err in self.infra_errors if keep is None or eid in keep)
        return dict(hist.most_common())


def read_ledger(path: Path) -> tuple[list[dict], int]:
    """``(every JSON object in a .jsonl, non-blank lines that are not one)``."""
    rows: list[dict] = []
    undecodable = 0
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            undecodable += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            undecodable += 1
    return rows, undecodable


def infra_error(row: dict) -> str:
    """What an ``infra`` row says kept its attempt from a fair run."""
    return str(row.get("error") or "unrecorded")


def infra_history(rows: Iterable[dict]) -> dict[str, Counter]:
    """episode -> its ``infra`` attempts' errors, counted: how often, and
    why, an episode never got a fair run. The batch driver caps the
    attempts it gives one (``--max-infra-attempts``) from this."""
    history: dict[str, Counter] = {}
    for row in rows:
        eid = row.get("episode_id")
        if isinstance(eid, str) and is_infra_abort(row):
            history.setdefault(eid, Counter())[infra_error(row)] += 1
    return history


def histogram_text(hist: dict[str, int]) -> str:
    """``A=2, B=1``: a histogram as every reader prints one."""
    return ", ".join(f"{k}={v}" for k, v in hist.items())


def read_attempts(
    ledger: Path, only: set[str] | frozenset[str] | None = None
) -> tuple[list[Attempt], ReadStats]:
    """Parse a run's ledger into Attempts, plus the audit counters; over
    the episodes in ``only`` when given (an undecodable line always counts).
    Infra rows are counted and dropped; rows with no episode id are dropped
    but count in ``rows`` and ``no_metrics``.
    """
    attempts: list[Attempt] = []
    rows = no_metrics = crashed = infra = 0
    infra_episodes: set[str] = set()
    infra_errors: list[tuple[str, str]] = []
    parsed, undecodable = read_ledger(ledger)
    for row in parsed:
        eid = episode_id(row)
        if only is not None and eid not in only:
            continue
        rows += 1
        if is_crashed(row):
            crashed += 1
        if is_infra_abort(row):
            infra += 1
            if eid:
                infra_episodes.add(eid)
                infra_errors.append((eid, infra_error(row)))
            continue
        m = metrics(row)
        if not m:
            no_metrics += 1
        if not eid:
            continue
        attempts.append(
            Attempt(
                episode_id=eid,
                row=row,
                metrics=m,
                stamp=attempt_stamp(row),
                seq=len(attempts),
                complete=is_complete(row, m),
            )
        )
    return attempts, ReadStats(
        rows=rows,
        keyed=len(attempts),
        no_metrics=no_metrics,
        crashed=crashed,
        infra=infra,
        infra_episodes=frozenset(infra_episodes),
        undecodable=undecodable,
        infra_errors=tuple(infra_errors),
    )


def pick_attempts(attempts: Iterable[Attempt]) -> dict[str, Attempt]:
    """episode_id -> the ONE attempt that IS that episode's result.

    THE RULE (module docstring), read order breaking ties.
    """
    by_episode: dict[str, list[Attempt]] = {}
    for attempt in attempts:
        by_episode.setdefault(attempt.episode_id, []).append(attempt)
    picked: dict[str, Attempt] = {}
    for eid, group in by_episode.items():
        group.sort(key=lambda a: a.key)
        complete = [a for a in group if a.complete]
        if complete:
            picked[eid] = complete[0]
            continue
        scored = [a for a in group if a.metrics]
        picked[eid] = scored[-1] if scored else group[-1]
    return picked


def load_attempts(
    root: Path, only: set[str] | frozenset[str] | None = None
) -> tuple[dict[str, Attempt], ReadStats]:
    """The one canonical read of a run root: episode -> its result, over
    the episodes in ``only`` when given. Refuses a path with no ledger."""
    ledger = root / EPISODES_JSONL
    if not ledger.is_file():
        raise SystemExit(f"{root}: not a run root (no {EPISODES_JSONL}); refusing")
    attempts, stats = read_attempts(ledger, only)
    return pick_attempts(attempts), stats


# ---------------------------------------------------------------------------
# What a reader scores
# ---------------------------------------------------------------------------


def is_scored(attempt: Attempt) -> bool:
    """THE definition of a scored episode: its picked attempt carries
    ``metrics.SR``."""
    return attempt.metrics.get("SR") is not None


def read_manifest(root: Path) -> dict:
    """The run's receipt, ``<root>/run_manifest.json``; ``{}`` when the root
    carries none."""
    try:
        return json.loads((root / MANIFEST_NAME).read_text())
    except (OSError, ValueError):
        return {}


@dataclass(frozen=True)
class Scored:
    """One run root as every reader scores it."""

    root: Path
    #: episode -> the attempt the pick names, scored episodes only, restricted
    #: to ``only`` when a restriction was given.
    episodes: dict[str, Attempt]
    stats: ReadStats
    #: Keyed attempts the pick passed over, over the restriction when given.
    replicates: int
    manifest: dict
    only: frozenset[str] | None
    #: How many episodes the read must hold: the restriction's size, else the
    #: manifest's selection size; ``None`` when the root records none.
    selected: int | None
    #: Why the scored set is not the whole selection; ``None`` when it is.
    shortfall: str | None

    @property
    def metrics(self) -> dict[str, dict]:
        """episode -> its scored metrics."""
        return {eid: a.metrics for eid, a in self.episodes.items()}

    @property
    def ring_m(self) -> float | None:
        """The success ring the run scored against, ``success_radius_m`` in
        the manifest's resolved config; ``None`` when unrecorded."""
        radius = (self.manifest.get("config_resolved") or {}).get("success_radius_m")
        return float(radius) if isinstance(radius, (int, float)) else None

    def require_ring_m(self) -> float:
        """``ring_m`` for a reader that measures against it; refuses when the
        manifest records none."""
        if self.ring_m is None:
            raise SystemExit(
                f"{self.root}: the manifest records no config_resolved.success_radius_m, "
                "the ring this reader measures against; refusing"
            )
        return self.ring_m


def _shortfall(root: Path, picked: dict[str, Attempt], scored: dict[str, Attempt],
               stats: ReadStats, only: set[str] | frozenset[str] | None,
               selected_ids: frozenset[str] | None, unselected: frozenset[str]) -> str | None:
    """Why ``scored`` is not the whole selection, or ``None`` when it is;
    by id, so a missing episode and an unselected one cannot cancel out."""
    basis = "--episodes-of names" if only is not None else "its manifest selects"
    if selected_ids is None:
        return (f"{root}: scores {len(scored)} episodes, and no {MANIFEST_NAME} records "
                "which episodes the run selected, so nothing says the read is whole")
    missing = selected_ids - set(scored)
    if not missing and not unselected:
        return None
    infra_only = (missing - set(picked)) & stats.infra_episodes
    unscored = len(missing & set(picked))
    never = len(missing - set(picked) - infra_only)
    if infra_only:
        infra_text = (f"{len(infra_only)} only ever infrastructure casualties "
                      f"({histogram_text(stats.infra_histogram(infra_only))})")
    else:
        infra_text = f"{len(infra_only)} only ever infrastructure casualties"
    extra = ""
    if unselected:
        named = ", ".join(sorted(unselected)[:3]) + (", ..." if len(unselected) > 3 else "")
        extra = f", and {len(unselected)} scored episodes it does not select ({named})"
    return (
        f"{root}: scores {len(scored)} of the {len(selected_ids)} episodes {basis}: "
        f"{infra_text}, {unscored} landed without "
        f"an SR, {max(never, 0)} never landed a readable row, {stats.undecodable} undecodable "
        f"ledger lines{extra}. A number over another set than the run selected is not the run's"
    )


def load_scored(root: Path, only: set[str] | frozenset[str] | None = None, *,
                allow_partial: bool = False) -> Scored:
    """The one read every reader starts from (module docstring)."""
    picked, stats = load_attempts(root, only)
    replicates = stats.keyed - len(picked)
    manifest = read_manifest(root)
    selection = manifest.get("selection") or {}
    selected_ids: frozenset[str] | None = None
    unselected: frozenset[str] = frozenset()
    if only is not None:
        selected_ids = frozenset(only)
    elif isinstance(selection.get("episode_ids"), list):
        selected_ids = frozenset(str(e) for e in selection["episode_ids"])
        unselected = frozenset(
            eid for eid, a in picked.items() if eid not in selected_ids and is_scored(a)
        )
    if selected_ids is not None:
        picked = {eid: a for eid, a in picked.items() if eid in selected_ids}
    scored = {eid: a for eid, a in picked.items() if is_scored(a)}
    selected = len(selected_ids) if selected_ids is not None else None
    shortfall = _shortfall(root, picked, scored, stats, only, selected_ids, unselected)
    if shortfall and not allow_partial:
        infra_only = (selected_ids or frozenset()) - set(picked) & stats.infra_episodes
        cap = (" (a resume skips an episode whose counted infra attempts reached "
               "--max-infra-attempts; raise it to fly that one again)") if infra_only else ""
        raise SystemExit(
            f"{shortfall}. Resume the run into the same root to finish it{cap}, or pass "
            "--allow-partial to read it as it stands."
        )
    return Scored(
        root=root,
        episodes=scored,
        stats=stats,
        replicates=replicates,
        manifest=manifest,
        only=frozenset(only) if only is not None else None,
        selected=selected,
        shortfall=shortfall,
    )


# ---------------------------------------------------------------------------
# What every reader's command line shares
# ---------------------------------------------------------------------------


def add_episodes_of(ap: argparse.ArgumentParser) -> None:
    """``--episodes-of ROOT``: restrict every root to the episodes ROOT scores."""
    ap.add_argument("--episodes-of", type=Path, default=None, metavar="ROOT",
                    help="restrict every root to the episodes this run root scores")


def add_allow_partial(ap: argparse.ArgumentParser) -> None:
    """``--allow-partial``: read a root whose scored set is not its whole
    selection, and print the shortfall beside every number."""
    ap.add_argument("--allow-partial", action="store_true",
                    help="read a run that scores fewer episodes than it selected "
                         "(the shortfall is printed beside the numbers)")


def add_json(ap: argparse.ArgumentParser) -> None:
    """``--json``: print the reader's numbers as JSON instead of its table."""
    ap.add_argument("--json", action="store_true",
                    help="print the numbers as JSON instead of the table")


def episodes_of(root: Path | None, *, allow_partial: bool = False) -> set[str] | None:
    """The restriction ``--episodes-of`` names: every episode ``root``
    scores (``None`` without one); refuses a root that scores none."""
    if root is None:
        return None
    only = set(load_scored(root, allow_partial=allow_partial).episodes)
    if not only:
        raise SystemExit(f"--episodes-of {root}: scores no episode; refusing")
    return only


def restriction_line(only: set[str] | None, root: Path | None) -> str | None:
    """The line a reader prints above a restricted read."""
    return None if only is None else f"over the {len(only)} episodes {root} scores"


def selection_line(read: Scored) -> str:
    """Selected against scored, the line every reader prints for a root, and
    the shortfall a ``--allow-partial`` read carries."""
    selected = read.selected if read.selected is not None else "?"
    line = f"scored {len(read.episodes)} of {selected} selected"
    return line + (f"  *** PARTIAL (--allow-partial): {read.shortfall} ***" if read.shortfall else "")


def reader_main(argv, doc, read, show, *, roots_help=None, add_args=None) -> int:
    """A reader's command line: ``roots``, any ``add_args(ap)`` adds,
    ``--episodes-of``, ``--allow-partial`` and ``--json``. ``read(args, only)``
    is what ``--json`` prints; otherwise ``show(it, args, line)`` prints the
    table, ``line`` the restriction line (``None`` unrestricted)."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", type=Path, help=roots_help)
    if add_args is not None:
        add_args(ap)
    add_episodes_of(ap)
    add_allow_partial(ap)
    add_json(ap)
    args = ap.parse_args(argv)
    only = episodes_of(args.episodes_of, allow_partial=args.allow_partial)
    out = read(args, only)
    if args.json:
        print_json(out)
    else:
        show(out, args, restriction_line(only, args.episodes_of))
    return 0


def print_json(payload: object) -> None:
    json.dump(payload, sys.stdout, indent=2, sort_keys=True)
    print()


def pct(num: int | float, den: int) -> str:
    """The one way a reader prints a rate: ``num/den (x.x%)``."""
    return f"{num}/{den} ({100 * num / den:.1f}%)" if den else f"{num}/0 (--)"


def commits_nothing(row: dict) -> bool:
    """The episode committed no target: ``commit_path`` ``none`` (or absent),
    or a ``<reason>:none`` naming why no tier committed (the post-replay
    Judge lost to the transport, ``judge_lost_to_transport:none``)."""
    return str(row.get("commit_path") or "none").rsplit(":", 1)[-1] == "none"


def done_qualify(row: dict) -> str | None:
    """The episode this row answers for a resume: its string ``episode_id``,
    unless it is infra; else ``None``."""
    eid = row.get("episode_id")
    if isinstance(eid, str) and not is_infra_abort(row):
        return eid
    return None
