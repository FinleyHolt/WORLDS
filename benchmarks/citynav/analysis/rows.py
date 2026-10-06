"""Which attempt is an episode's result, and which episodes a reader scores — one definition, every reader.

A run's ledger is ``<run>/episodes.jsonl``: one line per ATTEMPT, appended
by the run-root owner when the attempt lands, in the shape
``benchmarks.citynav.run.record.ledger_row`` writes. Every row is
flat: the scored ``metrics`` dict, ``pred_xy`` / ``final_pos_xy`` /
``visited_xy``, ``description``, ``llm_usage``, and the commit keys
``commit_fid`` / ``commit_path`` / ``sr_pred`` sit at the top level, and
``workdir`` is the attempt's directory RELATIVE to the directory holding the
ledger. The runner's own copy of the row is ``<workdir>/episode.json``; the
run's identity (commit, config, bake, model, selection) is the root's
``run_manifest.json``, never a row.

An episode can be attempted more than once: an infra casualty is
re-queued, and a worker can land a second attempt of an episode another
worker already flew.

THE RULE, defined here and nowhere else: an episode's result is its
FIRST FULLY COMPLETE attempt, ordered by attempt START time.

    fully complete  the row carries metrics and its ``status`` is ``ok``
    start time      the ``citynav_<YYYYmmdd>_<HHMMSS>_...`` stamp on the
                    workdir the attempt was launched into

START, not completion. The ledger appends when an attempt FINISHES, so
its order ranks a fast duplicate ahead of the slow attempt that was
claimed first. A duplicate is always the later-STARTED attempt, so
first-by-start recovers the attempt the scheduler claimed, where
completion order picks whichever replicate ran fastest.

``status`` is the one verdict on a row, stamped by the producer:
``ok`` (scored, complete -- ``ended_by`` turn_cap / compaction_infeasible
/ oversize_rejection are the algorithm spending its own budget and stay
``ok``), ``crashed`` (the episode raised outside the infrastructure: a
scored failure, in the denominator, counted apart), ``infra`` (never a
fair run: a CUDA OOM, a transport fault to a shared server, a segmenter
outage, a pre-flight compile that failed on the infrastructure, a split
row that does not parse or whose block has no answer key; no metrics,
dropped at read time), ``flying`` (the
pre-flight floor -- lives only in an ``episode.json``, and no owner
appends one to a ledger).

Fallbacks for an episode with no complete attempt, in order: the LAST
attempt carrying metrics (a crashed episode still reports, and a re-claimed
retry still supersedes its earlier failure), then the LAST attempt at all,
so an episode with only unscored rows keeps its slot in the read rather
than vanishing from it.

An episode is SCORED when its picked attempt carries ``metrics.SR``. The
runner lands every ``ok`` and every ``crashed`` attempt with one, and an
``infra`` attempt with no metrics, so the scored episodes are the ones whose
result is a success or a failure the method earned. ``load_scored`` is the
one read every reader starts from: the pick, restricted (``--episodes-of``)
before a number is derived, holding the scored episodes only.

A read never shrinks its denominator in silence. The scored set must be the
whole selection, episode by episode: every id the manifest's
``selection.episode_ids`` names, or every episode ``--episodes-of`` names. An
episode whose only attempts are infrastructure casualties, one that never
landed a row (a killed attempt), one that landed without an ``SR``, and an
undecodable ledger line are each the run left unfinished; an episode the
ledger scores that the manifest does not select is another run's, and no
number counts it. ``load_scored`` refuses such a read, naming each, unless
the caller passes ``allow_partial`` (``--allow-partial``); the shortfall then
rides on the read and every reader prints it. A manifest written before the
ids were recorded holds only ``episodes_n``, and its read is checked by that
count.

Stdlib only, and imports nothing from this repo, so the batch driver
(``benchmarks.citynav.run.cli``, for its done-set) and the analysis CLIs can both
depend on it without a cycle. It is not folded into ``run_report``, a
report CLI the driver must not import.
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

#: The run's one ledger. Byte-identical to ``benchmarks.citynav.episodes.
#: EPISODES_JSONL`` (the producer).
EPISODES_JSONL = "episodes.jsonl"
#: The run's receipt. Byte-identical to ``benchmarks.citynav.run_manifest.
#: MANIFEST_NAME`` (the producer).
MANIFEST_NAME = "run_manifest.json"

# ---------------------------------------------------------------------------
# One row
# ---------------------------------------------------------------------------


def metrics(row: dict) -> dict:
    """This row's scored metrics dict, or ``{}``."""
    return row.get("metrics") or {}


def episode_id(row: dict, m: dict | None = None) -> str | None:
    """This row's episode id, else None.

    Metrics first, then the row's own key: an infra row carries no metrics
    but does carry an episode_id.
    """
    if m is None:
        m = metrics(row)
    eid = m.get("episode_id") or row.get("episode_id")
    return str(eid) if eid else None


def is_provisional(row: dict) -> bool:
    """True for the pre-flight floor the runner writes to ``episode.json``
    before takeoff -- a stand-in for an episode whose flight then dies, not
    a result. It never lands in a ledger; the pick and the done-set ask
    this so one can never count as a result."""
    return row.get("status") == "flying"


def is_crashed(row: dict) -> bool:
    """True when the episode raised outside the infrastructure and the producer
    landed it as a scored failure (``status: crashed``). Not complete: a clean
    attempt of the same episode wins over it."""
    return row.get("status") == "crashed"


def is_infra_abort(row: dict) -> bool:
    """True when the attempt never got a fair run.

    The PRODUCER stamps ``status: infra`` (``record.infra_row``) -- for a
    serve dying under the episode, a CUDA/CuPy contention OOM, a segmenter
    outage, a pre-flight compile that failed on the infrastructure. All are
    infra casualties rather than algorithm misses, so they are excluded
    from coverage and SR -- and dropped at READ time, not merely marked
    incomplete, so one can never represent its episode through the
    last-resort fallback. A serve dying under an episode is not the
    reasoner getting it wrong, and charging SR for it prices the
    cluster's weather as the model's skill.

    The batch driver's done-set asks this same predicate (``done_qualify``),
    so the episodes the driver re-queues are exactly the ones the readers
    drop.

    What is NOT here, deliberately: ``turn_cap``, ``compaction_infeasible``
    and ``oversize_rejection`` stay ``ok``. Those are the algorithm
    spending its own budget -- running out of turns, or growing a
    conversation past the window -- not the serve failing underneath it.
    """
    return row.get("status") == "infra"


def is_complete(row: dict, m: dict | None = None) -> bool:
    """Did this attempt produce a real scored record?

    It carries metrics, it is not the pre-flight floor, and its ``status``
    is ``ok``. A ``crashed`` row carries metrics but is NOT complete: it
    loses to any clean attempt of the same episode regardless of start
    order, and represents its episode only through the metrics-bearing
    fallback.
    """
    if m is None:
        m = metrics(row)
    return bool(m) and not is_provisional(row) and row.get("status") == "ok"


# ---------------------------------------------------------------------------
# When the attempt started
# ---------------------------------------------------------------------------

# The workdir every attempt is launched into: ``citynav_<YYYYmmdd>_
# <HHMMSS>_<episode-slug>_<pid>-<nonce>``, stamped at mkdir time by
# ``run.record.mint_workdir``.
#
# Deliberately narrow: it never matches a RUN-root name such as
# ``citynav_<split>_<Y-m-d>_<H-M-S>``. A run root is not an attempt:
# matching it would hand every row in a run the same stamp and collapse
# the ordering entirely.
_ATTEMPT_STAMP_RE = re.compile(r"citynav_(\d{8}_\d{6})")


def attempt_stamp(row: dict) -> str:
    """The attempt's START time as a sortable ``YYYYmmdd_HHMMSS``, or "".

    Read off ``row["workdir"]``, the ledger row's own record of where it
    ran. Returns "" when no stamp is derivable; "" sorts before every real
    stamp.
    """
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
    # Attempts the producer landed as scored failures (``crashed``): the
    # method raised. Inside the SR denominator, counted apart so a run whose
    # code fails is visible beside SR.
    crashed: int
    # Attempts the producer stamped ``infra``. Dropped from SR, and
    # COUNTED here because an episode that silently leaves the
    # denominator is the same silent miss in the other direction.
    infra: int
    # The episodes an ``infra`` row names: the ones a resume re-queues.
    infra_episodes: frozenset[str]
    # Non-blank ledger lines that are not a JSON object: a live run's partial
    # last write, or a truncated copy. Each may be an attempt the read lost.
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
    """``(every JSON object in a .jsonl, non-blank lines that are not one)``.

    A LIVE run's last line is routinely a partial write; it is skipped and
    COUNTED, never silently dropped, since the attempt it held is missing
    from the read.
    """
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


def read_attempts(ledger: Path) -> tuple[list[Attempt], ReadStats]:
    """Parse a run's ledger into Attempts, plus the audit counters.

    Infra rows are counted and DROPPED -- they never got a fair run, so
    they must not represent their episode even through the last-resort
    fallback. Rows with no derivable episode_id cannot be keyed and are
    dropped too, but still count in ``rows`` and ``no_metrics``, and so is
    a ``flying`` row (the pre-flight floor, which no owner appends; one that
    reached a ledger would otherwise represent its episode through the
    metrics-bearing fallback while the done-set re-flies it).
    """
    attempts: list[Attempt] = []
    rows = no_metrics = crashed = infra = 0
    infra_episodes: set[str] = set()
    infra_errors: list[tuple[str, str]] = []
    parsed, undecodable = read_ledger(ledger)
    for row in parsed:
        rows += 1
        m = metrics(row)
        if not m:
            no_metrics += 1
        if is_crashed(row):
            crashed += 1
        eid = episode_id(row, m)
        if is_infra_abort(row):
            infra += 1
            if eid:
                infra_episodes.add(eid)
                infra_errors.append((eid, infra_error(row)))
            continue
        if not eid or is_provisional(row):
            # The pre-flight floor is no attempt's result: the done-set
            # re-flies its episode, so the read must not score it either.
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

    THE RULE (see the module docstring): the FIRST fully complete attempt,
    ordered by attempt START time. When no attempt is complete: the LAST
    attempt carrying metrics, then the LAST attempt at all -- "last" by
    that same start ordering, read order breaking ties.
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


def load_attempts(root: Path) -> tuple[dict[str, Attempt], ReadStats]:
    """The one canonical read of a run root: episode -> its result.

    Refuses a path that is not a run root (no ledger), so a mistyped root or
    an unmatched shell glob is an error, never a row of empty numbers.
    """
    ledger = root / EPISODES_JSONL
    if not ledger.is_file():
        raise SystemExit(f"{root}: not a run root (no {EPISODES_JSONL}); refusing")
    attempts, stats = read_attempts(ledger)
    return pick_attempts(attempts), stats


# ---------------------------------------------------------------------------
# What a reader scores
# ---------------------------------------------------------------------------


def is_scored(attempt: Attempt) -> bool:
    """THE definition of a scored episode: its picked attempt carries
    ``metrics.SR`` (see the module docstring)."""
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
    #: Keyed attempts the pick passed over, counted over the whole root: a
    #: restriction discards no replicate.
    replicates: int
    manifest: dict
    only: frozenset[str] | None
    #: How many episodes the read must hold: the restriction's size, else the
    #: manifest's selection size; ``None`` when the root records none.
    selected: int | None
    #: Why the scored set is not the whole selection; ``None`` when it is.
    shortfall: str | None
    #: The episodes the read must hold: the restriction, else the manifest's
    #: ``selection.episode_ids``; ``None`` for a manifest that records only a
    #: count.
    selected_ids: frozenset[str] | None = None
    #: Episodes the ledger scores that the manifest does not select: another
    #: run's rows, left out of every number.
    unselected: frozenset[str] = frozenset()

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
               stats: ReadStats, selected: int | None, only: set[str] | frozenset[str] | None,
               selected_ids: frozenset[str] | None = None,
               unselected: frozenset[str] = frozenset(),
               ) -> str | None:
    """Why ``scored`` is not the whole selection, or ``None`` when it is.

    By id when the selection is known by id (``selected_ids``: the
    restriction, else the manifest's ``selection.episode_ids``), so one
    episode missing and one the run never selected cannot cancel out; by
    count for a manifest that records only ``episodes_n``."""
    basis = "--episodes-of names" if only is not None else "its manifest selects"
    if selected is None:
        return (f"{root}: scores {len(scored)} episodes, and no {MANIFEST_NAME} records "
                "how many the run selected, so nothing says the read is whole")
    if selected_ids is not None:
        missing = selected_ids - set(scored)
        if not missing and not unselected and not stats.undecodable:
            return None
        infra_only = (missing - set(picked)) & stats.infra_episodes
        unscored = len(missing & set(picked))
        never = len(missing - set(picked) - infra_only)
    else:
        if len(scored) == selected and not stats.undecodable:
            return None
        infra_only = stats.infra_episodes - set(picked)
        unscored = len(picked) - len(scored)
        never = selected - len(picked) - len(infra_only)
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
        f"{root}: scores {len(scored)} of the {selected} episodes {basis}: "
        f"{infra_text}, {unscored} landed without "
        f"an SR, {max(never, 0)} never landed a readable row, {stats.undecodable} undecodable "
        f"ledger lines{extra}. A number over another set than the run selected is not the run's"
    )


def load_scored(root: Path, only: set[str] | frozenset[str] | None = None, *,
                allow_partial: bool = False) -> Scored:
    """The one read every reader starts from: the pick over ``root``, the
    restriction to ``only`` applied before any number is derived, and the
    scored episodes kept. Refuses a read whose scored set is not the whole
    selection unless ``allow_partial`` (see the module docstring)."""
    picked, stats = load_attempts(root)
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
    selected = len(selected_ids) if selected_ids is not None else selection.get("episodes_n")
    shortfall = _shortfall(root, picked, scored, stats, selected, only, selected_ids, unselected)
    if shortfall and not allow_partial:
        raise SystemExit(
            f"{shortfall}. Resume the run into the same root to finish it, or pass "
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
        selected_ids=selected_ids,
        unselected=unselected,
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
    scores, so a control read over an ablation's episodes uses the ablation's
    OWN denominator rather than a subset listed by hand. ``None`` without a
    restriction; refuses a root that scores no episode, and one that scores
    fewer than it selected unless ``allow_partial``."""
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
    """The episode this row ANSWERS, or ``None`` when it answers none.

    The one done-set predicate, shared by every writer that resumes into a run
    root (``benchmarks.citynav.run.cli``'s batch loop), so an interrupted run resumes
    where it stopped. A row qualifies when
    it has a string ``episode_id`` and is neither an infra casualty (the
    attempt never got a fair run; the next pass re-attempts it) nor the
    pre-flight floor. Excluded rows stay on disk as an audit trail.
    """
    eid = row.get("episode_id")
    if isinstance(eid, str) and not is_infra_abort(row) and not is_provisional(row):
        return eid
    return None
