"""Backtesting a *finish distribution*, which is a different problem from a match.

### Why the match backtest is not enough

:mod:`valpred.backtest` walks forward through matches, forecasts each one, and
scores the probability it gave the result. That answers "are the match
probabilities honest?" and it is the right question for a match. It is not the
question a Pick'ems asks, and a model can be right about every match and wrong
about the tournament: the bracket, the format, the way one team's six matches
share a single unknown rating, and the tiebreaks are all things the match score
cannot see.

So this module backtests the simulation itself. The recipe is the same
walk-forward discipline, one level up:

1. Take a past event.
2. Fit the ratings on **every match played before that event started**, and
   nothing else.
3. Simulate the event, using its real format, and get a distribution over
   finishes.
4. Score that distribution against what actually happened.

Step 2 is what makes it honest, and it is stricter than the match backtest's
rule. A walk-forward match backtest lets the model learn match three of an event
before forecasting match four. Here it may not: a bracket forecast is made
*before* the event, so the ratings are frozen at the event's first whistle and
all 60-odd matches are forecast from that one state. Any other choice would be
scoring a forecast nobody could have made.

### How you score a distribution over finishes

There is no single number, because "who wins" and "who finishes well" are
different claims. Four scores, each answering something a Pick'ems actually asks:

- **Champion log loss** — ``-log P(the team that actually won)``. The outright
  market's question. It is a multiclass log score, so the baseline to beat is
  ``log(n)`` for *n* entrants: 3.0 bits-ish for a 12-team event, which is what
  "I have no idea" costs.
- **Champion Brier** — the multiclass version, ``sum over teams (p - y)^2``.
  Reported next to log loss because it is gentler about a confident miss, and
  with only a few dozen events in the sample one confident miss can dominate a
  log score.
- **Ranked probability score (RPS)** — the proper scoring rule for an *ordered*
  outcome. A forecast that puts a team 3rd when it finished 4th should be
  punished less than one that puts it 12th, and log loss on the exact place
  cannot tell the difference. RPS scores the *cumulative* distribution: it is
  the mean squared error of "P(finishing 1st or better), P(2nd or better), …"
  against the step function the truth makes. This is the score that best matches
  what a Pick'ems bracket is actually graded on.
- **Pooled markers** — "won the event", "reached the final", "top four",
  "advanced from the first stage", as ordinary binary forecasts, pooled over
  every team of every event. This is the one with statistical power: 40 events
  give 40 champion observations but roughly 500 team-event rows, which is enough
  to calibrate. A calibration table on the pooled markers answers the real
  question — *of the teams the model gave a 20% chance of making top four, did
  about 20% do it?*

### The baselines, and why the format alone is the important one

The market cannot be a baseline here. vlr publishes match prices only, one side
at that (see :mod:`valpred.dataset`), and no outright "winner of the event"
price at all, so there is nothing to compare an event forecast against. That
absence has to be stated rather than worked around.

What takes its place is better than it sounds:

- **Uniform** — every entrant equally likely. The floor.
- **Format only** — simulate the same bracket with *every team given the same
  rating*. This is the baseline that matters. It isolates what the ratings add,
  because the format on its own already knows plenty: a team with a bye into the
  semifinals is likelier to win than one entering in the lower bracket, and a
  team in a weak group advances more often. If the rated model cannot beat the
  format-only simulation, the ratings are contributing nothing to the
  tournament-level forecast, whatever they do per match.
- **Point estimate vs sampled** — the same ratings with and without the rating
  draw of :mod:`valpred.simulate`. This is the experiment the simulator was
  built for, and here it is scored rather than merely described.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from .backtest import EPS, score
from .dataset import Contest
from .eventfmt import events_in, expand_stages, infer_tournament, realised_finish
from .simulate import DEFAULT_RATING_SD, DEFAULT_REF_GAMES, EventForecast, simulate_event



@dataclass
class EventOutcome:
    """One replayed event: the forecast, and what happened."""

    event_id: int
    event_name: str
    first_date: str
    last_date: str
    season: int
    entrants: int
    history: int  # matches the ratings were fitted on
    forecast: EventForecast
    actual: list[list[int]]  # realised finish, as tie blocks
    champion: Optional[int]
    # Which teams really played in each stage, in stage order. The forecast's
    # own stages cannot answer this in ``draw="full"`` mode, where a playoff
    # bracket holds places rather than team ids, and "did they advance?" needs
    # the real answer to score against.
    stage_teams: tuple[tuple[str, tuple[int, ...]], ...] = ()

    @property
    def actual_place(self) -> dict[int, float]:
        """Team -> finishing place, a tie block counting as its midpoint."""
        out: dict[int, float] = {}
        pos = 1
        for block in self.actual:
            mid = pos + (len(block) - 1) / 2
            for team in block:
                out[team] = mid
            pos += len(block)
        return out

    def as_dict(self) -> dict:
        names = self.forecast.tournament.names
        top = self.forecast.ranked()[:3]
        return {
            "event": self.event_name,
            "event_id": self.event_id,
            "season": self.season,
            "from": self.first_date[:10],
            "entrants": self.entrants,
            "fitted_on": self.history,
            "champion": names.get(self.champion, str(self.champion)),
            "p_champion_given": round(
                self.forecast.probability(self.champion) if self.champion else 0.0, 4
            ),
            "model_favourite": top[0].name if top else None,
            "model_favourite_p": round(top[0].champion, 4) if top else None,
        }


def replay_events(
    contests: Sequence[Contest],
    build: Callable[[], Any],
    eval_from: str,
    eval_to: Optional[str] = None,
    runs: int = 5000,
    seed: int = 0,
    sample: bool = True,
    rating_sd: float = DEFAULT_RATING_SD,
    ref_games: float = DEFAULT_REF_GAMES,
    sd_scale: float = 1.0,
    draw: str = "full",
    min_matches: int = 8,
    min_history: int = 200,
    equal_ratings: bool = False,
    match_uncertainty: bool = False,
    on_event: Optional[Callable[[str], None]] = None,
) -> list[EventOutcome]:
    """Replay every event that started inside the window, forecasting each one blind.

    ``build()`` makes a fresh rating model, which is then fitted on the matches
    strictly before the event's first one — a fresh fit per event, which is the
    price of the stricter freeze described in the module docstring.
    ``equal_ratings`` is the format-only baseline: it fits nothing and gives
    every team the same rating, so the only thing driving the forecast is the
    bracket.
    """
    ordered = sorted(contests, key=lambda c: (c.date, c.match_id))
    outcomes: list[EventOutcome] = []
    for event_id, rows in sorted(
        events_in(ordered, min_matches=min_matches).items(),
        key=lambda kv: kv[1][0].date,
    ):
        first, last = rows[0].date, rows[-1].date
        if first < eval_from or (eval_to and first >= eval_to):
            continue
        history = [c for c in ordered if c.date < first]
        if len(history) < min_history:
            continue
        try:
            tournament = infer_tournament(rows, draw=draw)
        except (ValueError, KeyError, IndexError) as exc:
            if on_event:
                on_event(f"skipped {rows[0].event_name!r}: {exc}")
            continue
        actual = realised_finish(rows)
        if not actual or len(actual[0]) != 1:
            # No single champion: the event is unfinished, or its last stage was
            # a table that ended level. Either way there is nothing to score.
            if on_event:
                on_event(f"skipped {rows[0].event_name!r}: no single champion")
            continue
        model = _EqualRatings(build()) if equal_ratings else build().fit(history)
        try:
            forecast = simulate_event(
                tournament,
                model,
                runs=runs,
                seed=seed + event_id,
                sample=sample and not equal_ratings,
                rating_sd=rating_sd,
                ref_games=ref_games,
                sd_scale=sd_scale,
                match_uncertainty=match_uncertainty,
                as_of=first,
            )
        except (KeyError, IndexError, ValueError) as exc:
            # A bracket that cannot be played — usually a stage whose standings
            # do not hold as many places as a later stage asks for, which means
            # the inference misread it. Dropping it with a note is right; a
            # guess here would quietly corrupt the scores.
            if on_event:
                on_event(f"skipped {rows[0].event_name!r}: cannot simulate ({exc})")
            continue
        outcomes.append(
            EventOutcome(
                event_id=event_id,
                event_name=rows[0].event_name or str(event_id),
                first_date=first,
                last_date=last,
                season=rows[0].season,
                entrants=len(tournament.entrants),
                history=len(history),
                forecast=forecast,
                actual=actual,
                champion=actual[0][0],
                stage_teams=tuple(
                    (stage.key, tuple(stage.teams)) for stage in expand_stages(rows)
                ),
            )
        )
        if on_event:
            on_event(f"replayed {rows[0].event_name!r} ({len(rows)} matches)")
    return outcomes


class _EqualRatings:
    """The format-only baseline: a model that thinks every team is identical.

    It wraps a real model only to borrow its ``config`` (so the series
    composition and scale stay the same) and reports a flat rating for
    everybody. Every match is then a coin flip and the whole forecast is the
    shape of the bracket, which is exactly the thing being controlled for.
    """

    name = "format-only"

    def __init__(self, model: Any) -> None:
        self.config = model.config
        self._initial = float(getattr(model.config, "initial", 1500.0))

    def rating(self, team: int) -> float:
        return self._initial

    def games(self, team: int) -> int:
        return 1000  # never treated as inexperienced

    def fit(self, contests) -> "_EqualRatings":
        return self


# -- scoring -----------------------------------------------------------------


def champion_scores(outcomes: Sequence[EventOutcome]) -> dict:
    """Log loss and Brier on "who won the event", plus the uniform baseline."""
    if not outcomes:
        return {}
    ll = brier = uniform_ll = 0.0
    hits = 0
    for o in outcomes:
        p = max(EPS, o.forecast.probability(o.champion))
        ll -= math.log(p)
        brier += sum(
            (row.champion - (1.0 if row.team == o.champion else 0.0)) ** 2
            for row in o.forecast.teams
        )
        uniform_ll -= math.log(1.0 / max(1, o.entrants))
        favourite = o.forecast.ranked()[0]
        hits += favourite.team == o.champion
    n = len(outcomes)
    return {
        "events": n,
        "log_loss": round(ll / n, 4),
        "brier": round(brier / n, 4),
        "favourite_won": round(hits / n, 4),
        "uniform_log_loss": round(uniform_ll / n, 4),
        "skill_vs_uniform": round((uniform_ll - ll) / n, 4),
    }


def rps_scores(outcomes: Sequence[EventOutcome]) -> dict:
    """Ranked probability score over finishing places, averaged per team-event.

    RPS is the mean squared error of the *cumulative* place distribution. For
    one team with simulated place distribution ``p_1..p_K`` and true place *k*:

        RPS = (1 / (K - 1)) * sum over j of (P(place <= j) - 1[k <= j])^2

    Dividing by ``K - 1`` is what makes events of different sizes comparable; the
    maximum for any single forecast is then 1. Lower is better, and the number to
    read it against is the uniform baseline reported alongside, not zero.
    """
    if not outcomes:
        return {}
    total = uniform_total = 0.0
    rows = 0
    for o in outcomes:
        places = o.actual_place
        k_max = o.entrants
        if k_max < 2:
            continue
        for row in o.forecast.teams:
            truth = places.get(row.team)
            if truth is None:
                continue
            dist = _place_distribution(row.place_counts, row.runs, k_max)
            total += _rps(dist, truth, k_max)
            uniform_total += _rps([1.0 / k_max] * k_max, truth, k_max)
            rows += 1
    if not rows:
        return {}
    return {
        "team_events": rows,
        "rps": round(total / rows, 4),
        "uniform_rps": round(uniform_total / rows, 4),
        "skill_vs_uniform": round((uniform_total - total) / rows, 4),
    }


def _place_distribution(counts: dict[int, int], runs: int, k_max: int) -> list[float]:
    dist = [0.0] * k_max
    for place, n in counts.items():
        idx = min(max(1, place), k_max) - 1
        dist[idx] += n / runs
    return dist


def _rps(dist: Sequence[float], truth: float, k_max: int) -> float:
    cum = 0.0
    total = 0.0
    # A tie block's midpoint can be fractional (joint 5th-6th is 5.5), so the
    # truth's step is taken at the nearest integer place.
    k = int(round(truth))
    for j in range(1, k_max):
        cum += dist[j - 1]
        total += (cum - (1.0 if k <= j else 0.0)) ** 2
    return total / (k_max - 1)


MARKERS = ("champion", "finalist", "top4", "advanced")


def marker_scores(outcomes: Sequence[EventOutcome], bins: int = 5) -> dict:
    """Score each Pick'ems marker as an ordinary binary forecast, pooled over events.

    This is where the statistical power is: a few dozen events give a few dozen
    champion observations, but several hundred team-event rows. Log loss, Brier
    and a calibration table on each marker say whether the simulated
    probabilities mean what they say.
    """
    if not outcomes:
        return {}
    out: dict = {}
    for marker in MARKERS:
        pairs: list[tuple[float, float]] = []
        for o in outcomes:
            truth = _marker_truth(o, marker)
            for row in o.forecast.teams:
                actual = truth.get(row.team)
                if actual is None:
                    continue
                pairs.append((getattr(row, marker), actual))
        s = score(pairs)
        if s is None:
            continue
        out[marker] = {
            **s.as_dict(),
            "calibration": _calibration(pairs, bins=bins),
        }
    return out


def _marker_truth(outcome: EventOutcome, marker: str) -> dict[int, float]:
    """1.0/0.0 per team for one marker, or nothing where the event cannot say.

    ``advanced`` is the awkward one, and it is awkward for a real reason. In an
    event with two parallel groups, the stage after group A is group B, so
    "reached the next stage" is the wrong question: a team in group A was never
    going to reach group B. The right question is per team — did it turn up in
    any stage *after its own*? That is what the forecast measures, and it is
    what this measures against, from which teams really played in which stage.

    A team with no stage after its own was never asked to advance, so it is left
    out of the score rather than counted as a certainty nobody forecast.
    """
    places = outcome.actual_place
    if marker == "advanced":
        stages = outcome.stage_teams
        if len(stages) < 2:
            return {}
        home: dict[int, int] = {}
        for idx, (_, teams) in enumerate(stages):
            for team in teams:
                home.setdefault(team, idx)
        truth: dict[int, float] = {}
        for team, idx in home.items():
            later = [t for _, teams in stages[idx + 1 :] for t in teams]
            if not later:
                continue  # nothing after its own stage: not asked
            truth[team] = 1.0 if team in later else 0.0
        return truth
    cut = {"champion": 1, "finalist": 2, "top4": 4}[marker]
    return {team: (1.0 if place <= cut else 0.0) for team, place in places.items()}


def _calibration(pairs: Sequence[tuple[float, float]], bins: int = 5) -> list[dict]:
    """A plain forecast-vs-observed table over [0, 1], not folded onto 0.5.

    :func:`valpred.backtest.calibration` folds every forecast onto the
    favourite's side, which is right for a two-sided match but wrong here: "20%
    to make top four" is a claim about a long shot, and folding it to 80% would
    report it as a claim about a favourite.
    """
    buckets: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
    for p, actual in pairs:
        idx = min(int(p * bins), bins - 1)
        buckets[idx].append((p, actual))
    table = []
    for i, rows in enumerate(buckets):
        lo, hi = i / bins, (i + 1) / bins
        row: dict = {"bin": f"{lo:.2f}-{hi:.2f}", "n": len(rows)}
        if rows:
            row["mean_forecast"] = round(sum(p for p, _ in rows) / len(rows), 3)
            row["observed"] = round(sum(a for _, a in rows) / len(rows), 3)
        table.append(row)
    return table


def summarise_replay(outcomes: Sequence[EventOutcome], bins: int = 5) -> dict:
    return {
        "champion": champion_scores(outcomes),
        "places": rps_scores(outcomes),
        "markers": marker_scores(outcomes, bins=bins),
    }


# -- the comparison that answers the module's question -----------------------


def compare_variants(
    contests: Sequence[Contest],
    build: Callable[[], Any],
    eval_from: str,
    eval_to: Optional[str] = None,
    runs: int = 5000,
    seed: int = 0,
    rating_sd: float = DEFAULT_RATING_SD,
    ref_games: float = DEFAULT_REF_GAMES,
    sampled_sd_scale: float = 1.0,
    draw: str = "full",
    min_matches: int = 8,
    min_history: int = 200,
    bins: int = 5,
    on_event: Optional[Callable[[str], None]] = None,
) -> dict:
    """Replay the same events three ways and score each: the controlled experiment.

    ``sampled`` and ``point`` differ only in whether a rating table is drawn per
    run; ``format-only`` keeps the brackets and throws the ratings away. Because
    all three replay the same events with the same seeds, the differences are
    about the method and not about which events happened to be easy.
    """
    # ``sampled`` takes the model's own posterior at face value, which is the
    # variant this comparison exists to test; it is deliberately independent of
    # whatever uncertainty scale the forecasting default has settled on.
    variants = {
        "sampled": dict(sample=True, sd_scale=sampled_sd_scale, equal_ratings=False),
        "point": dict(sample=False, sd_scale=0.0, equal_ratings=False),
        # The same point estimates, but each series played at the model's own
        # uncertainty-aware probability instead of a sharp logistic: g(rd) put
        # inside the match rather than propagated as a rating draw.
        "match-uncertainty": dict(
            sample=False, sd_scale=0.0, equal_ratings=False, match_uncertainty=True
        ),
        "format-only": dict(sample=False, sd_scale=0.0, equal_ratings=True),
    }
    out: dict = {"variants": {}}
    events: Optional[list[dict]] = None
    for label, kwargs in variants.items():
        outcomes = replay_events(
            contests,
            build,
            eval_from=eval_from,
            eval_to=eval_to,
            runs=runs,
            seed=seed,
            rating_sd=rating_sd,
            ref_games=ref_games,
            draw=draw,
            min_matches=min_matches,
            min_history=min_history,
            on_event=on_event if label == "sampled" else None,
            **kwargs,
        )
        out["variants"][label] = summarise_replay(outcomes, bins=bins)
        if label == "sampled":
            events = [o.as_dict() for o in outcomes]
    if events is not None:
        out["events"] = events
    return out




def sweep_sd_scale(
    contests: Sequence[Contest],
    build: Callable[[], Any],
    eval_from: str,
    scales: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5),
    eval_to: Optional[str] = None,
    runs: int = 4000,
    seed: int = 0,
    rating_sd: float = DEFAULT_RATING_SD,
    ref_games: float = DEFAULT_REF_GAMES,
    draw: str = "full",
    min_matches: int = 8,
    min_history: int = 200,
    on_event: Optional[Callable[[str], None]] = None,
) -> dict:
    """Ask *how much* rating uncertainty the event forecast wants, and measure it.

    "Should uncertainty be propagated?" is a yes/no question with a bad answer:
    the useful question is how wide the posterior should be for this purpose.
    ``sd_scale`` 0 is the point estimate and 1 takes the model's own posterior at
    face value, so sweeping it over the same events gives a curve rather than a
    verdict. A best scale near 0 says the point estimate was right; near 1 says
    the posterior was; in between says the model's posterior is wider than the
    tournament-level forecast wants, which is a statement about the rating model
    and not about the simulator.

    Scored on champion log loss and on the pooled top-four marker, because those
    two disagree about almost everything and the disagreement is informative:
    champion log loss is 40-odd observations and top four is several hundred.
    """
    rows = []
    for scale in scales:
        outcomes = replay_events(
            contests,
            build,
            eval_from=eval_from,
            eval_to=eval_to,
            runs=runs,
            seed=seed,
            sample=scale > 0,
            rating_sd=rating_sd,
            ref_games=ref_games,
            sd_scale=scale,
            draw=draw,
            min_matches=min_matches,
            min_history=min_history,
            on_event=on_event if scale == scales[0] else None,
        )
        if not outcomes:
            continue
        champ = champion_scores(outcomes)
        places = rps_scores(outcomes)
        markers = marker_scores(outcomes)
        rows.append(
            {
                "sd_scale": scale,
                "events": champ.get("events"),
                "champion_log_loss": champ.get("log_loss"),
                "champion_brier": champ.get("brier"),
                "rps": places.get("rps"),
                "top4_log_loss": markers.get("top4", {}).get("log_loss"),
                "top4_brier": markers.get("top4", {}).get("brier"),
                "final_log_loss": markers.get("finalist", {}).get("log_loss"),
            }
        )
    best = {
        key: min(
            (r for r in rows if r.get(key) is not None), key=lambda r: r[key], default={}
        ).get("sd_scale")
        for key in ("champion_log_loss", "rps", "top4_log_loss")
    }
    return {"scales": rows, "best_by": best}



__all__ = [
    "EventOutcome",
    "MARKERS",
    "champion_scores",
    "compare_variants",
    "marker_scores",
    "replay_events",
    "rps_scores",
    "summarise_replay",
    "sweep_sd_scale",
]
