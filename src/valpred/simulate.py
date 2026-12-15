"""Monte Carlo over a tournament, with the rating uncertainty carried through it.

### What a simulation is for

A rating model answers "who wins this series?". A Pick'ems asks "who wins the
event?", and there is no formula that turns the first into the second: the
answer depends on the bracket, on who meets whom and when, and on the fact that
the same team has to keep winning. So the answer is computed by brute force —
play the tournament thousands of times and count. That is a **Monte Carlo**
simulation, and the only thing that makes it respectable is that the thing being
counted is exactly the thing being asked.

The output is a distribution over finishes: for each team, how often it won the
event, reached the final, finished top four, got out of its group. Those are
Pick'ems questions in the form a Pick'ems asks them.

### The mistake this module exists to avoid

The straightforward way to run the simulation is: take the Elo table as it
stands, and in each run flip a coin per match at the probability the ratings
imply. That is wrong in a way that is invisible at the level of a single match
and large at the level of a tournament.

A forecast carries two different kinds of uncertainty, and they behave
differently:

- **Aleatoric** — the match is genuinely random. A 65% favourite loses 35% of
  the time, and nothing you could learn would change that.
- **Epistemic** — we are not sure what the ratings are. The model thinks a team
  is 1650; the truth might be 1600 or 1700, and the data so far cannot tell.

Flipping a coin per match represents the first and *not* the second. And over a
bracket the difference is decisive, because aleatoric noise averages out while
epistemic error does not. If the model has overrated a team by 50 points, that
error is present in all six of its matches, identically. Independent coin flips
can never produce that: they treat the team's six matches as six unrelated
events, when in truth they share one unknown.

So this module samples. Before each simulated tournament it draws a whole
rating table — one rating per team, from that team's posterior — and then plays
the event out with *that* table. Over many runs the draws explore the ratings
the model cannot rule out, and the matches inside a run are correlated through
the shared draw, which is the honest structure: the model's errors are about
teams, not about matches.

This is the direct follow-on from what Glicko showed earlier in the project.
Glicko shrank the spread of the rating table from 40 points of standard
deviation to 24 at no cost in log loss, which is a measurement that **much of an
Elo table's spread is estimation noise rather than real difference in
strength**. A simulation that treats the table as exact is therefore simulating
a league of teams further apart than the real one.

### What sampling does to the answer, and why

Two effects, pulling in different directions, and both are visible in the
numbers this module prints:

1. **Per match, sampling changes almost nothing.** Averaged over the draws, the
   probability of a single match barely moves — it is pulled very slightly
   toward 50%, because the logistic curve is concave above 0.5 (that is Jensen's
   inequality, and Glicko's ``g(rd)`` factor is a closed-form version of the
   same correction).

2. **Per tournament, sampling changes a great deal.** "Wins six in a row" is a
   product of six probabilities that are now correlated. By Jensen again,
   ``E[p^6] > E[p]^6``: a correlated run of matches is much more likely to be
   swept than six independent ones at the same average. So the chance that *a*
   strong team dominates goes up — and since the probabilities must still sum to
   one across teams, the mass comes out of the middle of the field. The
   favourite's title chance rises and so, in relative terms, does a longshot's;
   the solid-but-unspectacular team in the middle loses out.

That second effect is the reason tournaments produce surprises more often than a
point-estimate simulation expects, and it is why ``--sample`` is the default
here rather than an option.

### Where the spread comes from, per model

Sampling needs a standard deviation per team, and the models differ in whether
they have one:

- **Glicko** has one by construction: the rating deviation ``rd`` *is* the
  posterior standard deviation, and it is bigger for teams that have played
  less or played longer ago. Nothing to invent.
- **Elo** has no such quantity — that is the known gap in Elo, and the reason
  Glicko was built. So for an Elo model the spread is supplied as
  ``rating_sd``, optionally shrinking with experience as ``sd / sqrt(games /
  ref_games)``, which is the shape a standard error has. The default is set from
  Glicko's own measurement on this data rather than guessed.

When a sampled model is used, the per-match probability must be computed from
the **sharp** rating — the plain logistic of the sampled gap — and not from the
model's uncertainty-aware one. Doing both would count the same uncertainty
twice: once by widening the per-match probability and again by drawing the
rating. :class:`SampledRating` therefore bypasses Glicko's ``g(rd)`` flattening,
which is exactly the right thing to do once the ``rd`` is being drawn from
instead.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from .maprate import series_probability, win_probability
from .tournament import DEFAULT_BEST_OF, Tournament, play, stage_entrants

# Glicko measured the rating standard deviation of this circuit's teams at
# roughly 24-40 points on a 300-point scale (see docs/map-modelling.md). 30 is
# the middle of that, and is what an Elo model is given when it has nothing of
# its own to offer.
DEFAULT_RATING_SD = 30.0
DEFAULT_REF_GAMES = 20.0


@dataclass
class SampledRating:
    """One draw of the whole rating table, and the match probabilities it implies.

    ``offsets`` is a rating perturbation per team, drawn once and then held
    fixed for the whole simulated tournament. That is the point: within a run,
    a team is as good as this draw says, in every match it plays.
    """

    base: Any  # anything with .rating(team) and a map/series probability
    offsets: dict[int, float]
    scale: float
    correlation: float = 0.0

    def rating(self, team: int) -> float:
        return self.base.rating(team) + self.offsets.get(team, 0.0)

    def map_probability(self, a: int, b: int) -> float:
        """The chance a beats b on one map, at the *sampled* ratings.

        A plain logistic, deliberately: the uncertainty is in the draw now, so
        flattening the curve for it as well would count it twice.
        """
        return win_probability(self.rating(a), self.rating(b), self.scale)

    def series_probability(self, a: int, b: int, best_of: int = DEFAULT_BEST_OF) -> float:
        p_map = self.map_probability(a, b)
        composed = series_probability([p_map], best_of)
        if self.correlation:
            return p_map + (1.0 - self.correlation) * (composed - p_map)
        return composed


@dataclass
class ModelRating:
    """The model's *own* match probability, uncertainty and all, no draw.

    This is the third thing one can do with a rating model's uncertainty, and
    the one PR #8 left on the table. Glicko publishes a probability that is
    already flattened by ``g(rd)`` — the closed-form "we are not sure about
    these two teams, so this is closer to 50-50 than the gap suggests". The
    simulator threw that away: :class:`SampledRating` recomputes a plain
    logistic, on the argument that a drawn rating must not also be flattened or
    the same doubt is counted twice.

    That argument is right when a rating is being drawn, and it has a hole when
    it is not. With ``--sd-scale 0`` — the fitted default, because drawing made
    the event forecast worse — nothing is drawn, so the uncertainty leaves the
    forecast altogether and the bracket is played at sharp ratings the model
    never claimed. This wrapper is the missing option: keep the point estimate,
    and ask each series the question the *match* model would have answered.

    ``g(rd)`` and a rating draw are two corrections of different shape, which is
    why one can pay while the other does not. The draw is a correlated
    perturbation: within a run a team is uniformly better or worse, so a run of
    wins becomes more likely (``E[p^6] > E[p]^6``) and the title distribution
    widens. ``g(rd)`` is a per-series flattening that moves each probability
    toward 0.5 with no correlation at all, so it *narrows* the title
    distribution. Whether the event forecast wants to be wider or narrower is
    a measurement, not an argument, and it is the one the backtest settles.
    """

    base: Any
    as_of: Optional[str] = None

    def rating(self, team: int) -> float:
        return self.base.rating(team)

    def map_probability(self, a: int, b: int) -> float:
        try:
            return self.base.map_probability(a, b, None, as_of=self.as_of)
        except TypeError:
            return self.base.map_probability(a, b)

    def series_probability(self, a: int, b: int, best_of: int = DEFAULT_BEST_OF) -> float:
        """The model's published series probability, composed its own way.

        ``explain_match`` is what the per-match backtest scores, so using it here
        is what makes the comparison honest: the bracket is then being played at
        exactly the probabilities the model is measured on, rather than at a
        reconstruction of them.
        """
        try:
            p, _ = self.base.explain_match(
                team_a=a, team_b=b, best_of=best_of, as_of=self.as_of
            )
        except TypeError:
            p, _ = self.base.explain_match(team_a=a, team_b=b, best_of=best_of)
        return p


def model_scale(model: Any) -> float:
    return float(getattr(model.config, "scale", 400.0))


def model_correlation(model: Any) -> float:
    return float(getattr(model.config, "correlation", 0.0) or 0.0)


def team_sd(
    model: Any,
    team: int,
    rating_sd: float = DEFAULT_RATING_SD,
    ref_games: float = DEFAULT_REF_GAMES,
    as_of: Optional[str] = None,
    sd_scale: float = 1.0,
) -> float:
    """How unsure the model is about one team's rating, in rating points.

    Glicko knows: its ``rd`` is that number, inflated for time since the team
    last played. Everything else is given ``rating_sd``, scaled by experience
    the way a standard error scales — a team with four matches behind it is
    twice as uncertain as one with sixteen, because the error of a mean falls
    with the square root of the sample.

    ``sd_scale`` multiplies whichever of those it ends up with, and it is not a
    fudge factor: it is the knob that turns "should we propagate uncertainty?"
    from an argument into a measurement. Sweeping it in the event backtest asks
    *how much* uncertainty the tournament-level forecast actually wants. 0 is
    the point estimate, 1 takes the model's own posterior at face value, and a
    fitted value in between says that posterior is too wide for this purpose.
    """
    rd = getattr(model, "rd", None)
    if callable(rd):
        try:
            own = float(rd(team, as_of)) if as_of else float(rd(team))
        except TypeError:
            own = float(rd(team))
        return sd_scale * own
    games = max(1.0, float(model.games(team)))
    return sd_scale * rating_sd * math.sqrt(ref_games / games)


def draw_ratings(
    model: Any,
    teams: Sequence[int],
    rng: random.Random,
    rating_sd: float = DEFAULT_RATING_SD,
    ref_games: float = DEFAULT_REF_GAMES,
    as_of: Optional[str] = None,
    sample: bool = True,
    sd_scale: float = 1.0,
    match_uncertainty: bool = False,
):
    """Draw one rating table: ``rating_i + Normal(0, sd_i)`` per team.

    ``sample=False`` returns the point estimates instead, which is the
    comparison this module is built to make rather than a mode anyone should
    forecast with. ``match_uncertainty=True`` returns :class:`ModelRating`
    instead — no draw, and the model's own ``g(rd)``-aware probability per
    series. The two are mutually exclusive by construction, because together
    they would count the same uncertainty twice.
    """
    if match_uncertainty:
        if sample:
            raise ValueError(
                "match_uncertainty and a rating draw would count the same "
                "uncertainty twice; use one or the other"
            )
        return ModelRating(base=model, as_of=as_of)
    offsets = {}
    if sample:
        for team in teams:
            sd = team_sd(model, team, rating_sd, ref_games, as_of, sd_scale)
            offsets[team] = rng.gauss(0.0, sd)
    return SampledRating(
        base=model,
        offsets=offsets,
        scale=model_scale(model),
        correlation=model_correlation(model),
    )


# -- the forecast ------------------------------------------------------------


@dataclass
class TeamForecast:
    """One team's finish distribution, as a Pick'ems would ask for it."""

    team: int
    name: str
    rating: float
    rating_sd: float
    runs: int
    champion: float
    finalist: float
    top4: float
    advanced: float  # out of its first stage
    mean_place: float
    place_counts: dict[int, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "team": self.name,
            "team_id": self.team,
            "rating": round(self.rating, 1),
            "rating_sd": round(self.rating_sd, 1),
            "p_champion": round(self.champion, 4),
            "p_final": round(self.finalist, 4),
            "p_top4": round(self.top4, 4),
            "p_advance": round(self.advanced, 4),
            "mean_place": round(self.mean_place, 2),
        }


@dataclass
class EventForecast:
    """The whole simulated distribution over an event's outcomes."""

    tournament: Tournament
    runs: int
    teams: list[TeamForecast]
    sampled: bool
    # P(a team reaches a given stage), keyed stage then team: the "makes
    # playoffs" question, which for a multi-stage event is the interesting one.
    reached: dict[str, dict[int, float]]
    # Per fixture: how often each team turned up in it, and how often it won it.
    # A Pick'ems is filled in fixture by fixture ("who wins the grand final?"),
    # and for a fixture whose two sides are still TBD that question has no answer
    # until the field of possible occupants is counted. For the opening round,
    # where both sides are known, these collapse to the plain match probability.
    fixtures: dict[str, dict[str, Any]] = field(default_factory=dict)

    def ranked(self) -> list[TeamForecast]:
        return sorted(self.teams, key=lambda t: (-t.champion, t.mean_place))

    def probability(self, team: int, question: str = "champion") -> float:
        for row in self.teams:
            if row.team == team:
                return getattr(row, question)
        return 0.0

    def as_dict(self, top: Optional[int] = None) -> dict:
        rows = self.ranked()
        return {
            "format": self.tournament.describe(),
            "runs": self.runs,
            "ratings_sampled": self.sampled,
            "teams": [r.as_dict() for r in (rows[:top] if top else rows)],
        }


def simulate_event(
    tournament: Tournament,
    model: Any,
    runs: int = 20000,
    seed: int = 0,
    sample: bool = True,
    rating_sd: float = DEFAULT_RATING_SD,
    ref_games: float = DEFAULT_REF_GAMES,
    as_of: Optional[str] = None,
    sd_scale: float = 1.0,
    match_uncertainty: bool = False,
    progress: Optional[Callable[[int], None]] = None,
) -> EventForecast:
    """Play ``tournament`` ``runs`` times and count how often each team finishes where.

    One rating table is drawn per run, not per match: see the module docstring on
    why that distinction is the whole point.
    """
    teams = list(tournament.entrants)
    rng = random.Random(seed)
    champion: dict[int, int] = {t: 0 for t in teams}
    finalist: dict[int, int] = {t: 0 for t in teams}
    top4: dict[int, int] = {t: 0 for t in teams}
    place_sum: dict[int, float] = {t: 0.0 for t in teams}
    place_counts: dict[int, dict[int, int]] = {t: {} for t in teams}
    reached: dict[str, dict[int, int]] = {s.name: {t: 0 for t in teams} for s in tournament.stages}
    fixture_counts: dict[str, dict[str, Any]] = {}

    # "Did they advance?" has to be asked per team, not per stage. In an event
    # with two parallel groups, the stage after group A is group B, and a team
    # in group A never reaches it: counting that as failing to advance would be
    # measuring the wrong thing. So each team gets its own *home* stage — the
    # first one it is entered in — and advancing means turning up in any stage
    # after that one.
    home = home_stages(tournament)
    later_stages = {
        team: [s.name for s in tournament.stages[idx + 1 :]]
        for team, idx in home.items()
    }
    advanced_counts: dict[int, int] = {t: 0 for t in teams}

    for run in range(runs):
        draw = draw_ratings(
            model,
            teams,
            rng,
            rating_sd,
            ref_games,
            as_of,
            sample,
            sd_scale,
            match_uncertainty,
        )

        def p(a: int, b: int, best_of: int) -> float:
            return draw.series_probability(a, b, best_of)

        result = play(tournament, p, rng)
        for played in result.matches:
            slot = fixture_counts.setdefault(
                played.key,
                {"label": played.label, "stage": played.stage, "played": {}, "won": {}},
            )
            for team in (played.team1, played.team2):
                slot["played"][team] = slot["played"].get(team, 0) + 1
            slot["won"][played.winner] = slot["won"].get(played.winner, 0) + 1
        placing = result.placing()
        for team, (best, worst) in placing.items():
            if team not in place_sum:
                continue
            # A tie block at 5th-6th is reported as 5.5: the midpoint is the
            # expected place given the format did not separate them.
            place_sum[team] += (best + worst) / 2
            key = best
            place_counts[team][key] = place_counts[team].get(key, 0) + 1
            if worst <= 1:
                champion[team] += 1
            if worst <= 2:
                finalist[team] += 1
            if worst <= 4:
                top4[team] += 1
        present: dict[str, set[int]] = {}
        for stage, blocks in result.standings.items():
            seen_here = {t for block in blocks for t in block}
            present[stage] = seen_here
            if stage in reached:
                for team in seen_here:
                    if team in reached[stage]:
                        reached[stage][team] += 1
        for team, stages in later_stages.items():
            if any(team in present.get(name, ()) for name in stages):
                advanced_counts[team] += 1
        if progress and (run + 1) % 1000 == 0:
            progress(run + 1)

    rows = []
    for team in teams:
        # A team with no stage after its own was never asked to advance, so the
        # honest answer is 1.0 rather than 0.0: it was already where it needed
        # to be. :func:`valpred.eventbacktest.marker_scores` leaves those rows
        # out of the score rather than counting a certainty nobody forecast.
        advanced = advanced_counts[team] / runs if later_stages.get(team) else 1.0
        rows.append(
            TeamForecast(
                team=team,
                name=tournament.names.get(team, str(team)),
                rating=model.rating(team),
                rating_sd=team_sd(model, team, rating_sd, ref_games, as_of, sd_scale),
                runs=runs,
                champion=champion[team] / runs,
                finalist=finalist[team] / runs,
                top4=top4[team] / runs,
                advanced=advanced,
                mean_place=place_sum[team] / runs,
                place_counts=place_counts[team],
            )
        )
    return EventForecast(
        tournament=tournament,
        runs=runs,
        teams=rows,
        sampled=sample,
        reached={s: {t: c / runs for t, c in counts.items()} for s, counts in reached.items()},
        fixtures={
            key: {
                "label": slot["label"],
                "stage": slot["stage"],
                "played": round(sum(slot["played"].values()) / (2 * runs), 4),
                "sides": sorted(
                    (
                        {
                            "team": tournament.names.get(t, str(t)),
                            "team_id": t,
                            "p_in": round(n / runs, 4),
                            "p_win": round(slot["won"].get(t, 0) / runs, 4),
                            # Conditional on being in it: the number a Pick'ems
                            # wants once the bracket has resolved that far.
                            "p_win_given_in": round(slot["won"].get(t, 0) / n, 4),
                        }
                        for t, n in slot["played"].items()
                    ),
                    key=lambda r: -r["p_in"],
                ),
            }
            for key, slot in fixture_counts.items()
        },
    )


def home_stages(tournament: Tournament) -> dict[int, int]:
    """Team -> the index of the first stage it is entered in.

    With ``draw="full"`` a playoff bracket holds places rather than team ids, so
    only the stages a team literally appears in count as a home, which is
    exactly right: a team's home is where it starts the event.
    """
    out: dict[int, int] = {}
    for idx, stage in enumerate(tournament.stages):
        for team in stage_entrants(stage):
            out.setdefault(team, idx)
    return out


def match_probability_shift(
    model: Any,
    teams: Sequence[int],
    draws: int = 2000,
    seed: int = 0,
    rating_sd: float = DEFAULT_RATING_SD,
    ref_games: float = DEFAULT_REF_GAMES,
    best_of: int = 3,
) -> dict:
    """Measure effect (1) from the module docstring: what sampling does per match.

    Averages the sampled series probability over draws for every pair of teams
    and compares it with the point-estimate one. The expected finding is a tiny
    pull toward 50%, and reporting it is what makes the much larger tournament
    effect interpretable: the two numbers together say "the marginals barely
    move, the joint moves a lot".
    """
    rng = random.Random(seed)
    point = draw_ratings(model, teams, rng, sample=False)
    pairs = [(a, b) for i, a in enumerate(teams) for b in teams[i + 1 :]]
    if not pairs:
        return {}
    totals = {pair: 0.0 for pair in pairs}
    for _ in range(draws):
        drawn = draw_ratings(model, teams, rng, rating_sd, ref_games, sample=True)
        for a, b in pairs:
            totals[(a, b)] += drawn.series_probability(a, b, best_of)
    shifts, abs_shifts = [], []
    for a, b in pairs:
        p_point = point.series_probability(a, b, best_of)
        p_sampled = totals[(a, b)] / draws
        # Fold onto the favourite's side, so "toward 50%" is one direction.
        fav_point = max(p_point, 1 - p_point)
        fav_sampled = p_sampled if p_point >= 0.5 else 1 - p_sampled
        shifts.append(fav_sampled - fav_point)
        abs_shifts.append(abs(fav_sampled - fav_point))
    return {
        "pairs": len(pairs),
        "draws": draws,
        "mean_shift_toward_even": round(-sum(shifts) / len(shifts), 5),
        "mean_abs_shift": round(sum(abs_shifts) / len(abs_shifts), 5),
        "max_abs_shift": round(max(abs_shifts), 5),
    }


def compare_sampling(
    tournament: Tournament,
    model: Any,
    runs: int = 20000,
    seed: int = 0,
    rating_sd: float = DEFAULT_RATING_SD,
    ref_games: float = DEFAULT_REF_GAMES,
    as_of: Optional[str] = None,
    sd_scale: float = 1.0,
) -> dict:
    """Run the same event both ways and report what propagating uncertainty did.

    This is the module's own experiment: identical bracket, identical ratings,
    the only difference being whether the rating table is drawn per run or taken
    as exact. The headline is what happens to the favourite's title chance and
    to the spread of the title distribution.
    """
    point = simulate_event(
        tournament, model, runs=runs, seed=seed, sample=False, as_of=as_of
    )
    sampled = simulate_event(
        tournament,
        model,
        runs=runs,
        seed=seed,
        sample=True,
        rating_sd=rating_sd,
        ref_games=ref_games,
        as_of=as_of,
        sd_scale=sd_scale,
    )
    best_point = point.ranked()[0]
    rows = []
    for a in point.ranked():
        b = next(r for r in sampled.teams if r.team == a.team)
        rows.append(
            {
                "team": a.name,
                "p_champion_point": round(a.champion, 4),
                "p_champion_sampled": round(b.champion, 4),
                "change": round(b.champion - a.champion, 4),
            }
        )
    return {
        "event": tournament.name,
        "runs": runs,
        "favourite": best_point.name,
        "favourite_p_champion": {
            "point_estimate": round(best_point.champion, 4),
            "sampled": round(sampled.probability(best_point.team), 4),
        },
        "title_entropy_bits": {
            "point_estimate": round(_entropy(point), 3),
            "sampled": round(_entropy(sampled), 3),
        },
        "per_team": rows,
    }


def _entropy(forecast: EventForecast) -> float:
    """Entropy of the title distribution, in bits — how open the event looks.

    A single certain champion is 0 bits; *n* equal teams is log2(n). It is the
    one-number summary of "how much does this forecast actually claim", and the
    right way to show that sampling redistributes probability rather than simply
    moving it from one team to another.
    """
    total = 0.0
    for row in forecast.teams:
        p = row.champion
        if p > 0:
            total -= p * math.log2(p)
    return total


def stage_sizes(tournament: Tournament) -> dict[str, int]:
    return {s.name: len(stage_entrants(s)) for s in tournament.stages}


__all__ = [
    "DEFAULT_RATING_SD",
    "EventForecast",
    "SampledRating",
    "TeamForecast",
    "compare_sampling",
    "draw_ratings",
    "match_probability_shift",
    "simulate_event",
    "team_sd",
]
