"""Season-long aggregation and modeling for pre-draft rankings.

This is a DIFFERENT pipeline than the weekly model (features.py/model.py).
The weekly model predicts a single week from THIS season's trailing form -
which doesn't exist before the season starts, so it can't produce a draft
ranking. This module instead predicts a full season's per-game rate from the
PRIOR season's stats plus age/situation, then separately estimates games
played - the right shape for "who should I draft," not "who should I start
this week."
"""

import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline

from ffmodel.features import add_fantasy_target, add_next_gen_features, add_route_features
from ffmodel.paid_data import _normalize_name

SEASON_STAT_COLUMNS = [
    "games_played",
    "ppg",
    "targets_pg",
    "carries_pg",
    "target_share",
    "attempts_pg",
    "passing_yards_pg",
    "passing_tds_pg",
    "passing_epa_pg",
    "routes_run_pg",
    "tprr",
    "yprr",
    "separation",
    "cushion",
    "ngs_air_yards_share",
    "yac_above_exp",
]

# Recency weights for blending the last N seasons of each stat into one
# feature (see add_weighted_history_features) - most recent season first.
HISTORY_WEIGHTS = [0.5, 0.3, 0.2]

# Every SEASON_STAT_COLUMNS entry except games_played - the "how good is this
# player" rate stats, as opposed to the "how often do they play" durability
# stat, which is tracked separately (see add_weighted_history_features and
# aggregate_healthy_season_stats for why they use different source data).
RATE_STAT_COLUMNS = [c for c in SEASON_STAT_COLUMNS if c != "games_played"]

# Age where each position's production typically starts falling off a cliff -
# RBs decline earliest and most sharply, QBs latest/least abruptly (physical
# decline matters far less for a passer than for a player taking hits).
DECLINE_AGE = {"RB": 27, "WR": 30, "TE": 30, "QB": 38}

# RB next-season PPG decline by prior-season touch volume (2010-2024 seasons,
# this project's own data): roughly stable at -12% to -14% from 150 up
# through 349 touches, then ACCELERATES sharply past 350 touches (-21.9%) -
# holds even controlling for age (24-28 prime-years-only subset shows the
# same acceleration), so it's not just an age proxy. Two hinge points
# reproduce that shape: one where the general high-usage effect starts,
# one where it visibly steepens. See add_touch_volume_features.
TOUCH_VOLUME_HINGES = [150, 350]

COMMON_VET_FEATURES = [
    "prev_games_played",
    "prev_made_playoffs",
    "wavg_ppg",
    "years_past_decline_age",
    "team_changed",
    "new_head_coach",
    "new_hc_prior_team_ppg",
    "cap_percent",
    "cap_percent_pos_rank",
    "sos_pts_allowed_pg",
]

SKILL_VET_FEATURES = COMMON_VET_FEATURES + [
    "wavg_targets_pg",
    "wavg_carries_pg",
    "wavg_target_share",
    "wavg_routes_run_pg",
    "wavg_tprr",
    "wavg_yprr",
    "wavg_separation",
    "wavg_cushion",
    "wavg_ngs_air_yards_share",
    "wavg_yac_above_exp",
    "vacated_targets_pg",
    "vacated_carries_pg",
    "vacated_routes_run_pg",
    "prev_snap_share_trend",
    "prev_snap_share_level",
    # Real historical preseason market consensus (see
    # compute_preseason_market_rank) - walk-forward validated 2026-09-04 for
    # RB/WR/TE specifically (12/12 test-season folds improved on the cohort
    # where this project's own stat-based prediction and the market
    # disagree - the exact situation that motivated testing this, see the
    # Brock Bowers investigation in CLAUDE.md). Deliberately NOT added to
    # QB_VET_FEATURES - QB's own version of this test was weaker/mixed
    # (small samples, QB's well-documented extra volatility).
    "preseason_ecr_log",
]

QB_VET_FEATURES = COMMON_VET_FEATURES + [
    "wavg_carries_pg",
    "wavg_attempts_pg",
    "wavg_passing_yards_pg",
    "wavg_passing_tds_pg",
    "wavg_passing_epa_pg",
]

# RB-only: touch-volume hinge features (see add_touch_volume_features) -
# not meaningful for WR/TE, which essentially never reach these touch totals.
#
# wavg_cushion (NGS coverage-distance) is deliberately DROPPED from RB's own
# feature list here (kept for WR/TE, where real NGS coverage is much richer
# - ~41%/26% - and comes from many different players) - found 2026-09-01
# investigating a user-flagged case (Jahmyr Gibbs's 2026 ppg_pred, 18.42
# full-PPR, looking too conservative against 10 other skill players' real
# 2025 PPG). Decomposing his prediction found wavg_cushion alone
# contributing -16.2 points, nearly canceling his own wavg_ppg's +13.6 -
# traced to a real, disqualifying data problem, not just the already-
# documented general Ridge-shrinkage-for-elite-profiles pattern (see the
# QB entries from 2026-08-27/08-28): wavg_cushion has a real (non-imputed)
# value for only 5 of 1,624 RB training rows (0.3%), and ALL FIVE belong to
# the exact same single player (Cordarrelle Patterson, 2017-2021) - a
# unique hybrid WR/RB/returner NGS happens to track as a receiver. The
# fitted coefficient is therefore not a generalizable RB signal at all, it
# is effectively a description of one unusual player's own career
# trajectory, applied by extrapolation to any OTHER RB who happens to have
# real coverage - exactly Gibbs's situation for 2026, a completely
# different receiving-back archetype with no real basis for inheriting
# that coefficient.
#
# Verified before removing it that this isn't a net loss elsewhere: walk-
# forward MAE/Spearman for the full RB population, WITH vs WITHOUT
# wavg_cushion (2018-2025, 8 test seasons) are statistically
# indistinguishable (MAE 2.6739 vs 2.6742, Spearman 0.7414 vs 0.7414,
# paired t-test p=0.19) - expected, since the feature is a near-constant
# (median-imputed) value for 99.7% of RB rows regardless, so removing it
# costs nothing in aggregate while removing a real, demonstrated risk for
# the rare RB who has actual coverage.
RB_VET_FEATURES = [f for f in SKILL_VET_FEATURES if f != "wavg_cushion"] + [
    f"touches_over_{h}" for h in TOUCH_VOLUME_HINGES
]

POSITION_VET_FEATURES = {
    "QB": QB_VET_FEATURES,
    "RB": RB_VET_FEATURES,
    "WR": SKILL_VET_FEATURES,
    "TE": SKILL_VET_FEATURES,
}


def build_enriched_weekly(
    weekly_stats: pd.DataFrame,
    routes: pd.DataFrame,
    ngs_receiving: pd.DataFrame,
    scoring: str = "half_ppr",
) -> pd.DataFrame:
    """Attach fantasy points, routes run, TPRR/YPRR, and Next Gen Stats to
    each raw weekly stat line - the same per-game enrichment the weekly
    model uses, reused here as the input to season-level aggregation.
    """
    df = add_fantasy_target(weekly_stats, scoring=scoring)
    df = add_route_features(df, routes)
    df = add_next_gen_features(df, ngs_receiving)
    return df


def aggregate_season_stats(enriched_weekly: pd.DataFrame) -> pd.DataFrame:
    """Collapse weekly stat lines into one row per player per season:
    games played, and PER-GAME rates for everything else (not season totals -
    per-game rates are what carry over player-to-player and year-to-year;
    games played is handled separately as a durability question, not folded
    into the rate stats).

    Only REGULAR SEASON games (season_type == "REG") count toward
    games_played and the per-game rate stats - none of this project's
    target leagues play fantasy through the NFL playoffs, so postseason
    performance shouldn't be blended into what's meant to represent "points
    per regular season game." This was a real, confirmed bug before this
    filter existed: games_played could run past the 17-game regular season
    (up to 20+) for players whose team made a deep playoff run, quietly
    inflating their per-game averages with extra, non-representative games -
    2,281 player-seasons in this dataset have playoff games mixed in.

    Playoff participation is still informative, though, just not folded into
    the rate stats the same way - a team trusting a player with real snaps
    in January says something about their role/health/team quality heading
    into next season. Captured separately below as `made_playoffs`/
    `playoff_games`/`playoff_ppg` rather than either discarded entirely or
    blended into the regular-season averages.
    """
    reg = enriched_weekly[enriched_weekly["season_type"] == "REG"].copy()
    post = enriched_weekly[enriched_weekly["season_type"] == "POST"]
    reg["touches"] = reg["carries"].fillna(0) + reg["receptions"].fillna(0)

    games_played = (
        reg.groupby(["player_id", "player_display_name", "position", "season"])["week"]
        .nunique()
        .reset_index(name="games_played")
    )

    per_game = (
        reg.groupby(["player_id", "season"])
        .agg(
            ppg=("fantasy_points_target", "mean"),
            targets_pg=("targets", "mean"),
            carries_pg=("carries", "mean"),
            target_share=("target_share", "mean"),
            attempts_pg=("attempts", "mean"),
            passing_yards_pg=("passing_yards", "mean"),
            passing_tds_pg=("passing_tds", "mean"),
            passing_epa_pg=("passing_epa", "mean"),
            routes_run_pg=("routes_run", "mean"),
            tprr=("tprr", "mean"),
            yprr=("yprr", "mean"),
            separation=("avg_separation", "mean"),
            cushion=("avg_cushion", "mean"),
            ngs_air_yards_share=("ngs_air_yards_share", "mean"),
            yac_above_exp=("avg_yac_above_expectation", "mean"),
            touches=("touches", "sum"),
        )
        .reset_index()
    )

    playoff_stats = (
        post.groupby(["player_id", "season"])
        .agg(playoff_games=("week", "nunique"), playoff_ppg=("fantasy_points_target", "mean"))
        .reset_index()
    )

    result = games_played.merge(per_game, on=["player_id", "season"], how="left")
    result = result.merge(playoff_stats, on=["player_id", "season"], how="left")
    result["made_playoffs"] = result["playoff_games"].notna().astype(int)
    result["playoff_games"] = result["playoff_games"].fillna(0)
    return result


def flag_injury_affected_weeks(injuries: pd.DataFrame) -> pd.DataFrame:
    """Flag player-weeks that are part of a PERSISTING injury: the player
    was Questionable or Doubtful for the same body part in both this week
    and the week before (consecutive weeks, same season).

    2026-08-29 postscript: this function briefly grew a broader version
    (is_hurt including "Out", adjacency tolerating a skipped bye week) after
    the Garrett Wilson investigation found a real, verified case it missed.
    That broadened version was REVERTED the same day after a more rigorous
    test - predicting each affected player's REAL NEXT-SEASON ppg (not just
    a single-season Spearman snapshot) across 15+ years, n=720 affected
    player-seasons - found no position with a statistically significant
    benefit and WR showing significant HARM (p=0.0037, chain-fix MAE 2.295
    -> 2.391), TE trending harmful (p=0.13, underpowered). Removing games
    from a trailing average always adds variance from a smaller sample; that
    cost apparently outweighs the bias-correction benefit here, and a real
    injury may also carry forward-looking risk that shouldn't be fully
    erased from the signal. Reverted to this original, narrower, and (by
    the same absence-of-evidence-for-harm standard) not-clearly-harmful
    form. The Wilson case that motivated the broadening was a real,
    individually-verified anecdote - it just didn't generalize into a
    validated population-level improvement, the same lesson this project
    has hit before with plausible-sounding, narrowly-tested ideas (see the
    reverted age x elite interaction, QB streaming multiplier, and general
    games_est shrinkage). Lesson for future injury/durability feature work:
    validate against real NEXT-SEASON outcomes pooled across many years,
    not a single test season's rank correlation - the latter is too coarse
    and noisy to catch a real but modest harm like this.

    Deliberately requires 2+ consecutive weeks of the SAME body part, not
    just any single injury-report appearance - a one-off Friday game-time-
    decision tag that resolves by itself is normal and shouldn't suppress a whole
    season's numbers; a nagging issue a player is visibly playing through
    week after week is what we actually want to catch.

    The week that starts a 2-week streak already counts (it's the second
    consecutive week of the same issue), not just later weeks in a longer
    streak.
    """
    reports = (
        injuries.dropna(subset=["gsis_id"])
        .sort_values("date_modified")
        .drop_duplicates(subset=["season", "week", "gsis_id"], keep="last")
        .rename(columns={"gsis_id": "player_id"})
    ).sort_values(["player_id", "season", "week"])

    reports = reports.copy()
    reports["is_hurt"] = reports["report_status"].isin(["Questionable", "Doubtful"])
    reports["body_part"] = reports["report_primary_injury"].fillna("")

    grouped = reports.groupby("player_id")
    prev_hurt = grouped["is_hurt"].shift(1).fillna(False)
    prev_body_part = grouped["body_part"].shift(1)
    prev_week = grouped["week"].shift(1)
    prev_season = grouped["season"].shift(1)

    reports["injury_affected"] = (
        reports["is_hurt"]
        & prev_hurt
        & (reports["body_part"] == prev_body_part)
        & (reports["body_part"] != "")
        & (reports["season"] == prev_season)
        & (reports["week"] == prev_week + 1)
    )
    return reports[["player_id", "season", "week", "injury_affected"]]


def aggregate_healthy_season_stats(enriched_weekly: pd.DataFrame, injuries: pd.DataFrame) -> pd.DataFrame:
    """Same as aggregate_season_stats, but excluding weeks flagged as part of
    a persisting injury (see flag_injury_affected_weeks) from the per-game
    RATE stats - a player's production while playing through a lingering
    injury understates their true talent level, so those weeks shouldn't
    drag down the historical signal fed to the model (see
    add_weighted_history_features, which uses this as the source for rate
    stats specifically, NOT for games played/durability).

    2026-08-29 postscript - a REJECTED idea, kept here so it isn't
    re-attempted the same way: built and briefly shipped `flag_return_from_
    absence_weeks`, which additionally excluded a player's FIRST game back
    after a real 3+-week injury absence (motivated by Garrett Wilson, then
    "validated" via a peer-reviewed study, two verified 2025 anecdotes -
    Joe Burrow, Jayden Daniels - and an end-to-end backtest showing QB/TE
    Spearman improve when applied to all four positions). All of that
    looked like real support. It was reverted the same day after a more
    decisive test: predicting each affected player's REAL NEXT-SEASON ppg
    (not the single test-season Spearman used to "validate" it), pooled
    across 15+ years (n=858 return-from-absence player-seasons) - this
    exclusion made the resulting trailing average a WORSE predictor of next
    season, not better (MAE 2.415 -> 2.476 pooled, p=0.002). Concretely
    wrong for Brock Bowers specifically: his flagged "return game" (2025
    wk9, after a real knee absence) was his BEST game of the season, and
    the mechanism blindly excluded it regardless of outcome, directly
    contradicting the premise that a return game understates true talent.
    Root cause of why the earlier validation missed this: removing a game
    from a trailing average always adds variance from a smaller sample, and
    a persisting injury may carry real forward-looking risk that shouldn't
    be fully erased from the signal - neither cost showed up in a same-
    season, same-player residual check or a single test-season rank
    correlation, only in a real, pooled, next-season prediction test.
    """
    flags = flag_injury_affected_weeks(injuries)
    healthy = enriched_weekly.merge(flags, on=["player_id", "season", "week"], how="left")
    healthy["injury_affected"] = healthy["injury_affected"].fillna(False).astype(bool)
    healthy = healthy[~healthy["injury_affected"]]
    return aggregate_season_stats(healthy)


def add_age_feature(table: pd.DataFrame, rosters: pd.DataFrame) -> pd.DataFrame:
    """Add age (in years) as of September 1 of the season in `table`.

    Birth date doesn't change, so one lookup (deduped, keeping any available
    non-null birth_date per player) covers every season - no need to match
    the roster pull's own season to the row's season.
    """
    birth = (
        rosters.dropna(subset=["birth_date"])[["gsis_id", "birth_date"]]
        .drop_duplicates(subset="gsis_id")
        .rename(columns={"gsis_id": "player_id"})
    )
    table = table.merge(birth, on="player_id", how="left")
    season_start = pd.to_datetime(table["season"].astype(str) + "-09-01")
    table["age"] = (season_start - pd.to_datetime(table["birth_date"])).dt.days / 365.25
    return table.drop(columns="birth_date")


def add_age_curve_features(table: pd.DataFrame) -> pd.DataFrame:
    """Add `years_past_decline_age`: a position-specific "hinge" that's zero
    until a player passes the age where THAT position's production typically
    falls off a cliff (see DECLINE_AGE), then grows 1-for-1 after - e.g. a
    35-year-old RB gets years_past_decline_age = 8.

    NOTE on things tried and reverted here, kept for anyone revisiting this:
    1. Plain `age`/`age_squared` were tried alongside this hinge and removed.
       The isolated age-term contribution swung ~28-30 points across the RB
       age range while the actual empirical ppg-by-age in this project's
       training data is close to FLAT (age 22 avg 7.8 ppg vs. age 33 avg 6.5
       ppg, no clean monotonic decline). That's a multicollinearity symptom:
       age, age^2, and years_past_decline_age are all highly correlated with
       each other, which let Ridge produce large, unstable coefficients that
       partially canceled out in-sample but distorted predictions at the
       age-30+ tail where training data is sparse (46 rows at 31, 15 at 33).
    2. An interaction term (`years_past_decline_age * wavg_ppg`) was tried to
       let elite players decline more gently than replacement-level players
       at the same age - a real, documented pattern in principle. It came
       back with the WRONG sign (penalized elite-and-aging players MORE, not
       less) and made a known test case (McCaffrey) rank worse, not better.
       Likely cause: the "old AND elite" cell of the training data is tiny
       (very few RB-seasons combine age 30+ with elite production), so the
       interaction coefficient is probably fitting noise in that sparse
       corner rather than a real signal. Reverted rather than shipped on a
       result moving the wrong direction. If revisited, this likely needs
       either much more data at that intersection or a non-linear model
       family that handles sparse interactions more gracefully than Ridge.
    """
    table = table.copy()
    decline_age = table["position"].map(DECLINE_AGE).fillna(30)
    table["years_past_decline_age"] = (table["age"] - decline_age).clip(lower=0)
    return table


def add_touch_volume_features(table: pd.DataFrame) -> pd.DataFrame:
    """Add RB-specific touch-volume hinge features from `prev_touches` (last
    season's total carries + receptions, NOT blended across years - this is
    a single-season-lookback effect per the research, not a career-average
    one). `touches_over_150` and `touches_over_350` are each zero until
    `prev_touches` passes that threshold, then grow 1-for-1 - lets Ridge fit
    a steeper slope specifically above 350 instead of one straight line
    across the whole range.

    Only meaningful for RB (see RB_VET_FEATURES) - WRs/TEs essentially never
    approach these touch totals (their workload is overwhelmingly receptions,
    not combined carries+receptions), so this wasn't researched or intended
    for those positions.
    """
    table = table.copy()
    for hinge in TOUCH_VOLUME_HINGES:
        table[f"touches_over_{hinge}"] = (table["prev_touches"] - hinge).clip(lower=0)
    return table


def compute_snap_share_trend(snap_share: pd.DataFrame) -> pd.DataFrame:
    """For every player-season, compute a PROGRESSIVELY recency-weighted
    average offensive snap share across the whole regular season - each
    week is weighted by its own week number (week 17 counts ~17x as much as
    week 1), so the result reflects where a player's role ENDED UP rather
    than treating every week of the season equally.

    This replaces an earlier first-half/second-half split, which only had
    two discrete buckets and an arbitrary cutoff week - a player whose role
    changed gradually and continuously (the common case) is better captured
    by weighting every week's distance from the end of the season, not by
    which side of one cutoff each week happened to fall on.

    Also returns `snap_share_trend`: the weighted average MINUS the plain
    (unweighted) season average. Positive means the recency-weighted view
    is higher than a flat average would suggest - the role GREW as the
    season progressed (gaining trust, a committee-mate declining); negative
    means it SHRANK. A shrinking-but-still-dominant role reads very
    differently from a shrinking-and-now-shared one, which is why the level
    itself is returned alongside the trend, not just the trend alone.

    REG season only (`game_type == "REG"` in snap_share).
    """
    reg = snap_share[snap_share["game_type"] == "REG"].copy()
    reg["weighted_pct"] = reg["week"] * reg["offense_pct"]

    grouped = reg.groupby(["player_id", "season"])
    weighted_avg = grouped["weighted_pct"].sum() / grouped["week"].sum()
    plain_avg = grouped["offense_pct"].mean()

    result = pd.DataFrame(
        {"snap_share_level": weighted_avg, "snap_share_trend": weighted_avg - plain_avg}
    ).reset_index()
    return result


def add_snap_share_trend_features(table: pd.DataFrame, snap_share_trend: pd.DataFrame) -> pd.DataFrame:
    """Add `prev_snap_share_trend`/`prev_snap_share_level` from the single
    most recent season (NOT blended across years, like prev_touches -
    in-season momentum is inherently a recent-trajectory signal, not
    something to average with two-year-old trends).
    """
    prior = snap_share_trend.rename(
        columns={"snap_share_trend": "prev_snap_share_trend", "snap_share_level": "prev_snap_share_level"}
    )
    prior = prior.assign(season=prior["season"] + 1)
    table = table.merge(prior, on=["player_id", "season"], how="left")
    return table


def add_contract_signal_features(table: pd.DataFrame, contract_history: pd.DataFrame) -> pd.DataFrame:
    """Add `cap_percent`: the player's cap hit (as a share of that year's
    total cap - already comparable across seasons, see
    data.load_contract_history) for the season BEING PREDICTED itself - NOT
    lagged by a season the way performance stats are.

    This is deliberately NOT a `prev_` single-season-lookback feature like
    touches/games_played/snap_share_trend, even though it looks similar.
    Those are lagged because they only EXIST after a season is played - you
    can't know a player's 2026 touches until 2026 happens. A contract is the
    opposite: it's signed BEFORE the season starts and is fully known
    information at prediction time, same as current team or a new head
    coach. Lagging it by a season would mean a player who just got a huge
    new deal this offseason (e.g. a rookie-scale player extended into a
    market-setting contract) shows their OLD, much smaller cap hit instead
    of the new one - exactly backwards for what this feature is trying to
    capture ("how much has the team invested in this player RIGHT NOW").

    This is a "how much has this team invested in / committed to this
    player" signal, distinct from recent performance - a big, guaranteed
    contract reflects the team's own belief in a player's role security
    (and gives them less incentive to bench/replace him), which can matter
    independent of last season's raw stat line.

    Also adds `cap_percent_pos_rank`: cap_percent's PERCENTILE RANK within
    the same season+position, alongside the raw value rather than replacing
    it. Added 2026-08-29 after the user asked to test whether contract share
    of cap correlates with real usage BY POSITION, specifically because RBs
    and TEs are paid far less than QBs/WRs in absolute cap-share terms (a
    real, confirmed scale gap: median cap_percent by position is QB 0.035,
    WR 0.006, TE 0.006, RB 0.005 - QB's median alone is ~6x every other
    position's) - a raw dollar-share threshold that reads as "a real
    investment" for a QB may be unremarkable for an RB, and vice versa.
    Verified real, same-season correlation with actual usage (season snap
    share, 2010-2025, n=1174-2200 per position) BEFORE adding this as a
    feature: raw cap_percent already correlates positively at every
    position (r=0.39-0.51), but the WITHIN-POSITION percentile rank
    correlates MORE STRONGLY at every position too (QB 0.388->0.434, RB
    0.508->0.544, WR 0.489->0.617 - the biggest gain, TE 0.511->0.571) -
    real evidence the position-relative framing captures the signal better,
    not just a theoretical fix. Motivated by Kenneth Walker III's 2026 move
    to KC on a $45M free-agent deal (the richest FA RB contract in NFL
    history per contemporaneous reporting) - his RAW cap_percent (0.019 in
    2026, backloaded like most modern contracts) looks unremarkable next to
    a QB's typical share, but should rank near the very top of the REAL RB
    contract market that season.
    """
    table = table.merge(contract_history, on=["player_id", "season"], how="left")
    table["cap_percent"] = table["cap_percent"].fillna(0)
    table["cap_percent_pos_rank"] = table.groupby(["season", "position"])["cap_percent"].rank(pct=True)
    return table


def _team_by_season(rosters: pd.DataFrame) -> pd.DataFrame:
    """Each player's team for each season they were rostered - the most
    common team that season, in the rare case a mid-season trade means more
    than one row. Shared by add_team_change_feature and
    compute_vacated_opportunity, which both need "who was on what team when."
    """
    return (
        rosters.groupby(["gsis_id", "season"])["team"]
        .agg(lambda s: s.mode().iat[0] if not s.mode().empty else None)
        .reset_index()
        .rename(columns={"gsis_id": "player_id"})
    )


def add_team_change_feature(table: pd.DataFrame, rosters: pd.DataFrame) -> pd.DataFrame:
    """Add `team_changed`: did this player switch teams between the season
    used as features (season - 1) and the season being predicted?

    A team change (trade, free agency, cut-and-signed) can meaningfully
    change a player's role independent of their own talent/health, so it's
    worth flagging even though we don't model exactly which direction it'll
    push a given player.
    """
    team_by_season = _team_by_season(rosters)
    prev_team = team_by_season.rename(columns={"team": "prev_team"})
    prev_team = prev_team.assign(season=prev_team["season"] + 1)

    table = table.merge(team_by_season, on=["player_id", "season"], how="left")
    table = table.merge(prev_team, on=["player_id", "season"], how="left")
    table["team_changed"] = (
        table["team"].notna() & table["prev_team"].notna() & (table["team"] != table["prev_team"])
    ).astype(int)
    return table


def compute_vacated_opportunity(season_stats: pd.DataFrame, rosters: pd.DataFrame) -> pd.DataFrame:
    """For every team and season, sum the PRIOR season's per-game usage
    (targets, carries, routes run) of every player who was on that team last
    season but isn't this season - left via free agency, trade, retirement,
    or release.

    This is a TEAM-level "how much opportunity is now up for grabs" signal,
    not a prediction of who specifically absorbs it - that's left to each
    remaining/incoming player's own features (target share, depth chart
    role, etc.) to sort out. Computed for every season in the data (not just
    the season being projected) so the model can actually learn whether
    vacated opportunity predicts anything, rather than having it applied
    only at prediction time with no historical grounding.
    """
    team_by_season = _team_by_season(rosters)

    prior = team_by_season.rename(columns={"team": "prior_team", "season": "prior_season"})
    prior = prior.assign(season=prior["prior_season"] + 1)

    compare = prior.merge(team_by_season, on=["player_id", "season"], how="left")
    departed = compare[compare["team"].isna() | (compare["team"] != compare["prior_team"])]

    prior_stats = season_stats[["player_id", "season", "targets_pg", "carries_pg", "routes_run_pg"]].rename(
        columns={"season": "prior_season"}
    )
    departed = departed.merge(prior_stats, on=["player_id", "prior_season"], how="inner")

    return (
        departed.groupby(["prior_team", "season"])
        .agg(
            vacated_targets_pg=("targets_pg", "sum"),
            vacated_carries_pg=("carries_pg", "sum"),
            vacated_routes_run_pg=("routes_run_pg", "sum"),
        )
        .reset_index()
        .rename(columns={"prior_team": "team"})
    )


def add_vacated_opportunity_features(table: pd.DataFrame, vacated: pd.DataFrame) -> pd.DataFrame:
    """Merge in the team-level vacated-opportunity signal (see
    compute_vacated_opportunity) for the player's CURRENT team/season.
    Teams with no departures (or players not matched to a team) get 0,
    not NaN - no vacancy is a real, informative value here, not missing data.
    """
    table = table.merge(vacated, on=["team", "season"], how="left")
    for col in ["vacated_targets_pg", "vacated_carries_pg", "vacated_routes_run_pg"]:
        table[col] = table[col].fillna(0)
    return table


_NAME_SUFFIX_RE = re.compile(r"\s+(Jr\.?|Sr\.?|I{2,3}|IV)$", re.IGNORECASE)


def _normalize_player_name(name: str) -> str:
    """Lowercase, strip suffixes/punctuation - the same normalization
    paid_data._normalize_name already applies elsewhere in this project for
    matching an external source's names against player_display_name. Kept
    local rather than cross-imported (paid_data.py's own helper is private,
    and this project's convention - see consensus.py's own name-matching
    helpers - is a small self-contained normalizer per module rather than
    reaching into another module's private function).
    """
    name = _NAME_SUFFIX_RE.sub("", str(name)).strip()
    name = name.replace(".", "").replace("'", "")
    return name.lower()


def compute_preseason_market_rank(ecr_history: pd.DataFrame, player_table: pd.DataFrame) -> pd.DataFrame:
    """Real historical preseason FantasyPros position-rank consensus (see
    data.load_market_ecr_history), reduced to one row per (player_id,
    season): the LATEST snapshot in the Aug 1 - Sep 10 window that year -
    the closest real approximation to "what did the market think right
    before Week 1," fully known before that season is played (no leakage -
    this is a real, dated historical record, not the CURRENT market's
    opinion applied retroactively). `ecr` in the source data IS the
    position rank already (fractional - FantasyPros averages several
    sub-pages/experts per scrape), log-transformed here the same way
    `fit_rookie_curve` already treats draft pick (another real, market-set
    ordinal).

    Walk-forward validated 2026-09-04 (see CLAUDE.md) as a real, generalizable
    signal - critically, tested against REAL FUTURE OUTCOMES, not against how
    well it matches the market's own opinion (the test this project has
    correctly and repeatedly rejected ideas on before, e.g. the routes x
    YPRR interaction feature 2026-08-27). Specifically improved accuracy, in
    every one of 12 tested walk-forward folds (RB/WR/TE x 2022-2025), in the
    exact cohort motivating this feature: players where this project's own
    stat-based model and the market diverge by a lot (|model rank - ECR
    rank| >= 8) - the Brock Bowers-shaped case (young/recently-injured
    talent the market rates far above what trailing box-score stats alone
    would suggest). The "convergent" cohort (model and market already
    roughly agree) showed no consistent benefit, as expected - matches
    SKILL_VET_FEATURES' own docstring note on why this isn't added for QB
    (weaker/mixed there, smaller samples).
    """
    ecr = ecr_history.copy()
    ecr["season"] = ecr["scrape_date"].dt.year
    preseason = ecr[
        (ecr["scrape_date"].dt.month == 8) | ((ecr["scrape_date"].dt.month == 9) & (ecr["scrape_date"].dt.day <= 10))
    ]
    preseason = preseason.sort_values("scrape_date")
    latest = preseason.groupby(["season", "page_type", "player"], as_index=False).last()
    latest["position"] = latest["page_type"].str.removeprefix("redraft-").str.upper()
    latest["normalized_name"] = latest["player"].map(_normalize_player_name)

    # Per-season crosswalk (a player's own charted name/position for THAT
    # season, not one global lookup) - matches build_name_crosswalk's
    # existing per-season design in paid_data.py.
    players = player_table[["player_id", "player_display_name", "position", "season"]].drop_duplicates()
    players["normalized_name"] = players["player_display_name"].map(_normalize_player_name)
    players = players.drop_duplicates(subset=["season", "position", "normalized_name"], keep="first")

    merged = latest.merge(players, on=["season", "position", "normalized_name"], how="inner")
    merged["preseason_ecr_log"] = np.log(merged["ecr"])
    return merged[["player_id", "season", "preseason_ecr_log"]]


def add_preseason_market_features(table: pd.DataFrame, market_rank: pd.DataFrame) -> pd.DataFrame:
    """Merge preseason_ecr_log onto a training/prediction table. Left join -
    NaN (median-imputed downstream, same treatment as every other sparse
    feature in this pipeline) for any player/season with no resolvable
    market snapshot: seasons before this project's data source has real
    August coverage (2020 and earlier - see compute_preseason_market_rank),
    or a name that didn't cross-walk.
    """
    return table.merge(market_rank, on=["player_id", "season"], how="left")


def build_head_coach_history(schedules: pd.DataFrame) -> pd.DataFrame:
    """One row per team per season with that team's head coach, built from
    schedules' `home_coach`/`away_coach` (one row per game - nflreadpy has
    no OC-level equivalent anywhere; see the separately maintained OC
    dataset in data/coaching/ for that piece, which only covers 2026 since
    it required manual research, not a structured data source).

    Takes the most common coach that season per team, in the rare case of
    an in-season firing/interim change.
    """
    home = schedules[["season", "home_team", "home_coach"]].rename(
        columns={"home_team": "team", "home_coach": "head_coach"}
    )
    away = schedules[["season", "away_team", "away_coach"]].rename(
        columns={"away_team": "team", "away_coach": "head_coach"}
    )
    games = pd.concat([home, away], ignore_index=True).dropna(subset=["head_coach"])
    return (
        games.groupby(["team", "season"])["head_coach"]
        .agg(lambda s: s.mode().iat[0] if not s.mode().empty else None)
        .reset_index()
    )


def compute_team_offensive_output(season_stats: pd.DataFrame, rosters: pd.DataFrame) -> pd.DataFrame:
    """Team-level offensive output per season: average combined PPG across
    all QB/RB/WR/TE on that team's roster. A simple, objective proxy for
    "how productive was this offense," computed entirely from data already
    in this pipeline - not a subjective coach rating.
    """
    team_by_season = _team_by_season(rosters)
    with_team = season_stats.merge(team_by_season, on=["player_id", "season"], how="inner")
    return with_team.groupby(["team", "season"])["ppg"].mean().reset_index(name="team_offensive_ppg")


def compute_team_season_pace(play_volume: pd.DataFrame) -> pd.DataFrame:
    """Roll load_team_play_volume's per-game rows up to one row per team per
    season: offensive plays per game, and the pass/rush split.

    First piece of the plays-per-game opportunity model (see
    apply_team_opportunity_cap's docstring for the problem this is meant to
    eventually replace - a proportional cap is a safety net, not a real fix,
    since it can't tell a true bell-cow rookie apart from a genuine
    committee back, it just trims a team's group evenly). This function
    only computes the HISTORICAL side; see project_team_pace for turning it
    into a forward-looking estimate for a season that hasn't happened yet.
    """
    season_totals = (
        play_volume.groupby(["team", "season"])
        .agg(games=("game_id", "nunique"), total_plays=("total_plays", "sum"), pass_plays=("pass_plays", "sum"))
        .reset_index()
    )
    season_totals["plays_per_game"] = season_totals["total_plays"] / season_totals["games"]
    season_totals["pass_rate"] = season_totals["pass_plays"] / season_totals["total_plays"]
    return season_totals[["team", "season", "plays_per_game", "pass_rate"]]


HC_SCHEME_IMPORT_WEIGHT = 0.7


def _incoming_coach_pass_rate(
    coach_history: pd.DataFrame, season_pace: pd.DataFrame, target_season: int
) -> pd.DataFrame:
    """For every team with a NEW head coach in `target_season` who was
    already a head coach elsewhere in `target_season - 1`, look up that
    coach's own team's pass_rate from that prior season - the scheme
    they're bringing with them. One row per team with a real prior-HC
    scheme to import; teams with no coaching change, a first-time HC, or an
    internal promotion (no "elsewhere" team to look up) simply don't appear.
    """
    this_year = coach_history[coach_history["season"] == target_season]
    last_year = coach_history[coach_history["season"] == target_season - 1].rename(
        columns={"head_coach": "prev_head_coach"}
    )
    changes = this_year.merge(last_year[["team", "prev_head_coach"]], on="team", how="left")
    changes = changes[changes["prev_head_coach"].notna() & (changes["head_coach"] != changes["prev_head_coach"])]

    prior_team = last_year.rename(columns={"team": "prior_team", "prev_head_coach": "coach_lookup"})
    changes = changes.merge(
        prior_team, left_on="head_coach", right_on="coach_lookup", how="inner"
    )
    changes = changes[changes["prior_team"] != changes["team"]]

    prior_pace = season_pace[season_pace["season"] == target_season - 1].rename(
        columns={"team": "prior_team", "pass_rate": "import_pass_rate"}
    )
    result = changes.merge(prior_pace[["prior_team", "import_pass_rate"]], on="prior_team", how="inner")
    return result[["team", "import_pass_rate"]]


def project_team_pace(
    season_pace: pd.DataFrame, target_season: int, coach_history: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Project each team's plays-per-game and pass-rate for `target_season`
    as a recency-weighted average of their last 3 seasons (same 50/30/20
    HISTORY_WEIGHTS used throughout this pipeline, renormalized for teams
    with less history - e.g. a franchise that relocated only 2 seasons ago).
    Pace and scheme tendency are fairly sticky team/coaching-staff traits
    year to year, but do shift (a new coordinator can speed up or slow down
    an offense), so recent seasons count for more rather than an unweighted
    average.

    If `coach_history` is given, a team getting a NEW head coach who was
    already a head coach somewhere else last season blends in that coach's
    own prior team's pass_rate (their scheme identity) at
    HC_SCHEME_IMPORT_WEIGHT, rather than relying solely on THIS team's own
    trailing history (which reflects the OLD coach's scheme, not the
    incoming one). Tested against every real coaching change 2011-2025
    (n=8 - genuinely rare events, so treat the exact weight as directional
    rather than finely tuned): guessing the incoming coach's own prior-team
    pass_rate cut error nearly in half vs. pure team continuity (mean abs
    error 0.040 vs 0.077), and error dropped monotonically as more weight
    shifted toward the import guess, all the way to 100%. Deliberately
    chose 70%, not the in-sample-best 100% - hedges against personnel
    constraints capping how much of an old scheme a new coach can truly
    import, given how small and noisy this sample necessarily is (real HC
    changes are infrequent). This does NOT extend to plays_per_game (raw
    tempo): the same test showed the import guess was WORSE than
    continuity there (not significant, p=0.83) - tempo is much less
    cleanly a "scheme the coach brings with them" trait than pass/run
    identity is, so plays_per_game is left as pure continuity regardless of
    coaching changes.

    Deliberately does NOT scale plays_per_game by team offensive quality,
    despite the intuitive "better offenses stay on the field more" case for
    it: tested directly (2010-2025) and while offensive quality DOES
    correlate with plays_per_game in the same season (r=0.40) and even
    lagged a season for projection use (r=0.22), that entire relationship
    turned out to already be captured by a team's own pace continuity -
    once continuity is already known, the ADDITIONAL signal from offensive
    quality on top of it is small, statistically significant, and actually
    slightly NEGATIVE (r=-0.135, p=0.004). Adding it as an extra positive
    scaling factor would have been redundant with what continuity already
    captures, and directionally wrong on top of that.
    """
    import_rates = (
        _incoming_coach_pass_rate(coach_history, season_pace, target_season).set_index("team")["import_pass_rate"]
        if coach_history is not None
        else pd.Series(dtype=float)
    )

    rows = []
    for team, team_history in season_pace.groupby("team"):
        by_season = team_history.set_index("season")
        weighted_plays = weighted_pass_rate = weight_total = 0.0
        for lag, weight in enumerate(HISTORY_WEIGHTS, start=1):
            season = target_season - lag
            if season not in by_season.index:
                continue
            weighted_plays += by_season.loc[season, "plays_per_game"] * weight
            weighted_pass_rate += by_season.loc[season, "pass_rate"] * weight
            weight_total += weight
        if weight_total == 0:
            continue

        continuity_pass_rate = weighted_pass_rate / weight_total
        pass_rate_pred = continuity_pass_rate
        if team in import_rates.index:
            pass_rate_pred = (
                HC_SCHEME_IMPORT_WEIGHT * import_rates[team] + (1 - HC_SCHEME_IMPORT_WEIGHT) * continuity_pass_rate
            )

        rows.append(
            {
                "team": team,
                "season": target_season,
                "plays_per_game_pred": weighted_plays / weight_total,
                "pass_rate_pred": pass_rate_pred,
            }
        )
    return pd.DataFrame(rows)


def compute_defense_strength(enriched_weekly: pd.DataFrame) -> pd.DataFrame:
    """For every (team, season, position), the average fantasy points that
    team's DEFENSE allowed per game to that position across the whole
    regular season - e.g. "the 2025 Broncos allowed 9.2 PPG to opposing
    RBs." A season-level measure, unlike the weekly model's trailing-5-week
    version (features.add_matchup_features) - this pipeline projects a
    whole season, so it needs a whole-season baseline for the opponents,
    not an in-season rolling one.

    Needs the WEEKLY-grain `opponent_team` field (not in season_stats, which
    has no notion of a single game's opponent), so this takes the enriched
    weekly table, not season_stats.
    """
    reg = enriched_weekly[enriched_weekly["season_type"] == "REG"]
    points_allowed_by_week = (
        reg.groupby(["opponent_team", "season", "week", "position"])["fantasy_points_target"]
        .sum()
        .reset_index()
    )
    return (
        points_allowed_by_week.groupby(["opponent_team", "season", "position"])["fantasy_points_target"]
        .mean()
        .reset_index()
        .rename(columns={"opponent_team": "team", "fantasy_points_target": "pts_allowed_pg"})
    )


def compute_strength_of_schedule(schedules: pd.DataFrame, defense_strength: pd.DataFrame) -> pd.DataFrame:
    """For every team and season, a position-specific strength-of-schedule
    score: the average points that season's ACTUAL opponents allowed to
    that position in the PRIOR season (the most recent complete season
    knowable going into any given season - defense_strength itself has no
    "future" leakage since it's real historical results, but using the
    opponent's OWN current-season defense would be circular/unknowable in
    advance).

    Weighted naturally by how many times each opponent is actually played -
    a division rival faced twice contributes two rows to the average, not
    one, correctly reflecting that you really do play them twice.

    Computed for every season present in both `schedules` and
    `defense_strength` (not just the season being projected), so the model
    can learn whether SOS actually predicts anything rather than having it
    applied only at prediction time with no historical grounding.
    """
    home = schedules[["season", "home_team", "away_team"]].rename(
        columns={"home_team": "team", "away_team": "opponent"}
    )
    away = schedules[["season", "away_team", "home_team"]].rename(
        columns={"away_team": "team", "home_team": "opponent"}
    )
    matchups = pd.concat([home, away], ignore_index=True)

    prior_defense = defense_strength.rename(columns={"team": "opponent"})
    prior_defense = prior_defense.assign(season=prior_defense["season"] + 1)

    merged = matchups.merge(prior_defense, on=["opponent", "season"], how="inner")
    return (
        merged.groupby(["team", "season", "position"])["pts_allowed_pg"]
        .mean()
        .reset_index()
        .rename(columns={"pts_allowed_pg": "sos_pts_allowed_pg"})
    )


def add_strength_of_schedule_features(table: pd.DataFrame, sos: pd.DataFrame) -> pd.DataFrame:
    """Merge in `sos_pts_allowed_pg` for the player's own team/season/
    position - each position can face a very different schedule difficulty
    even on the same team's slate (a team's opponents might be tough against
    the run but weak against the pass, for instance), so this is matched on
    position too, not just team.
    """
    table = table.merge(sos, on=["team", "season", "position"], how="left")
    return table


def build_weekly_matchups(schedules: pd.DataFrame, season: int) -> pd.DataFrame:
    """One row per team per REG-season week for `season`: who they play that
    week. A team with a bye simply has no row for that week - callers that
    need every week explicitly represented (e.g. a 0-point bye-week row)
    should reindex against the full week range themselves.
    """
    reg = schedules[(schedules["season"] == season) & (schedules["game_type"] == "REG")]
    home = reg[["week", "home_team", "away_team"]].rename(columns={"home_team": "team", "away_team": "opponent"})
    away = reg[["week", "away_team", "home_team"]].rename(columns={"away_team": "team", "home_team": "opponent"})
    return pd.concat([home, away], ignore_index=True)


# Real, currently-known statuses (2026-09-11 snapshot) that mean a player
# cannot suit up for their NEXT game specifically - not "elevated risk
# sometime this season" (that's what games_est already captures at the
# SEASON level), a concrete, contemporaneous "will not play this game"
# signal. Only IR/Out have been observed on a real board so far; PUP/NFI/
# Suspended/Exempt/Doubtful are included pre-emptively since they carry the
# same real meaning and could appear on a future week's live pull.
# "Questionable" is deliberately NOT included - it does not reliably mean a
# missed game (see flag_injury_affected_weeks elsewhere in this file), and
# real competitor sites don't zero a Questionable player's weekly number
# either.
# "Out" stays in the set even though a Tuesday lock often sees LAST week's tag.
# Tested 2026-12-22 on 2018-2025 regulars ruled Out who were not on reserve the
# next week (n=1,289): only 35% played the next game. For those averaging 8+ ppg
# (n=483), projecting 0 missed by 3.2 points on average vs. 10.6 for a normal
# projection. Clear a confirmed return with MANUAL_WEEKLY_CLEAR_OUT instead.
# "Sus" is how Sleeper spells suspended.
WEEKLY_DEFINITE_OUT_STATUSES = {"Out", "IR", "PUP", "NFI", "Suspended", "Sus", "Exempt", "Doubtful"}

# nflverse roster status for injured reserve, PUP and NFI. Checked alongside
# Sleeper's tag because Sleeper has no usable ID for most players, and the
# scheduled weekly refresh may only have an old Sleeper file.
RESERVE_ROSTER_STATUS = "RES"

# How the weekly projections react to this season's results. Chosen on 2019-2025, where they lowered
# error (RMSE) for every position in every season, then checked on 2026 (see CLAUDE.md, 2026-12-22).
PRESEASON_GAMES = 5  # the preseason rate counts as much as this many real games
MATCHUP_STRENGTH = 0.5  # share of the full matchup adjustment to apply


def update_rate(ppg_pred, points, games):
    """Average the preseason rate with this season's real games.

    Example: projected at 9.4 a game, then 220 points in 10 games -> (5 * 9.4 + 220) / 15 = 17.8.
    With no games yet, this is just the preseason rate.
    """
    return (PRESEASON_GAMES * ppg_pred + points) / (PRESEASON_GAMES + games)


def update_board_with_results(board: pd.DataFrame, results: pd.DataFrame, week: int) -> pd.DataFrame:
    """Update each player's `ppg_pred` using this season's results from BEFORE `week` only.

    `results` is one row per player per game: player_id, week, season_type, fantasy_points_target.
    The original number is kept as `preseason_ppg`, next to `games_so_far`.
    """
    earlier = results[(results["season_type"] == "REG") & (results["week"] < week)]
    totals = earlier.groupby("player_id")["fantasy_points_target"].agg(["sum", "size"])
    board = board.copy()
    board["preseason_ppg"] = board["ppg_pred"]
    board["games_so_far"] = board["player_id"].map(totals["size"]).fillna(0).astype(int)
    points = board["player_id"].map(totals["sum"]).fillna(0)
    board["ppg_pred"] = update_rate(board["preseason_ppg"], points, board["games_so_far"])
    return board


def project_weekly_points(
    board: pd.DataFrame,
    weekly_matchups: pd.DataFrame,
    defense_strength: pd.DataFrame,
    target_season: int,
    matchup_strength: float = 1.0,
) -> pd.DataFrame:
    """Distribute each player's season-level `ppg_pred` across the actual
    2026 schedule, week by week, scaled up or down by how tough that
    specific week's opponent is at the player's position - rather than
    assuming a flat, identical points total every week.

    Deliberately does NOT re-predict each week from scratch (that would be
    a much bigger, separately-validated model). Instead it redistributes
    the ALREADY-validated season rate: `weekly_points = ppg_pred *
    matchup_factor`, where `matchup_factor` is that week's opponent's
    points-allowed-per-game at the player's position (from the most recent
    completed season - `target_season` itself hasn't happened yet, same
    leak-safe convention as compute_strength_of_schedule) divided by the
    LEAGUE-AVERAGE points allowed to that position that same season. A
    factor of 1.0 means a perfectly average matchup that week; >1 means an
    easier-than-average matchup (weaker defense); <1 means tougher. Bye
    weeks, and any week where the player carries a real, currently-known
    "will not play this game" status (see WEEKLY_DEFINITE_OUT_STATUSES) or
    a manual status override of 0 games, get an explicit 0.

    `matchup_strength` shrinks that adjustment: 0.5 turns a 1.20 matchup into
    a 10% boost. The weekly locks use MATCHUP_STRENGTH, with a `ppg_pred`
    already updated by update_board_with_results.

    Does NOT multiply by games_est/17 (a real, deliberate change from this
    function's original design - see the 2026-09-11 CLAUDE.md entry for the
    full walk-forward evidence). That original design conflated two
    different questions: games_est is a SEASON-level durability estimate
    (how many of 17 games this player is likely to appear in, spread evenly
    because there's no signal for WHICH specific weeks) - applying that same
    season-average discount to EVERY SINGLE upcoming week systematically
    under-predicted real single-game output. Walk-forward tested against
    real historical weekly actuals (2019-2025, ~33k player-weeks the player
    actually suited up for): the season-average discount produced a real,
    large, position-general bias (pooled -2.02 ppg; QB -4.84, RB -2.26, WR
    -1.44, TE -1.35) while assuming the player plays (no discount) is
    close to unbiased at every position (pooled -0.08; QB -0.89, RB -0.18,
    WR +0.17, TE 0.00) - QB even improves on raw MAE too (6.73 vs 7.58).
    RB/WR/TE take a small MAE cost from dropping the discount (worse by
    ~0.05-0.85 ppg depending on position) - a real, honestly-reported
    trade-off, not a strict win on every metric - but the bias fix is what
    actually matters for a single week's point estimate (an unbiased
    number that's occasionally off in either direction beats a number
    that's reliably low), and it directly resolves the same conflation
    this function's own now-superseded original docstring reasoned through
    (a season-level "how many games total" signal doesn't tell you whether
    THIS SPECIFIC upcoming game is one of the ones they'll miss - and for
    the one case where we DO know that with real confidence, a
    contemporaneous injury/exempt status, that's now checked directly).
    Matchup factors are NOT renormalized to force an exact reconciliation
    with the season's total_points_pred - real schedules aren't perfectly
    balanced (a team's bye and its specific 17 opponents are what they
    are), so drift between the weekly sum and the season total is expected.

    Needs `games_est`, `current_injury_status`, `status` and
    `manual_override_note` on `board` (all already-existing board columns) to apply the definite-out zeroing -
    reflects whatever was live at LOCK time, which is exactly the
    per-week-specific signal this needs (this function is meant to be
    called once per week, right before that week's games - see
    build_weekly_projections.py).

    Drops any board row with a null player_id before building the weekly
    schedule - a handful of very-late-round/UDFA rookies have no resolvable
    gsis_id (see load_draft_pick_capital's crosswalk docstring) and a
    left-merge keyed on player_id treats every null as matching every other
    null, which would silently scramble weekly rows across unrelated
    players (the same class of bug already fixed once for the depth-chart
    merge in build_draft_rankings.py).
    """
    board = board.dropna(subset=["player_id"]).copy()
    if "current_injury_status" not in board.columns:
        board["current_injury_status"] = None
    if "status" not in board.columns:
        board["status"] = None
    if "manual_override_note" not in board.columns:
        board["manual_override_note"] = None

    league_avg = defense_strength.groupby(["season", "position"])["pts_allowed_pg"].mean().reset_index(
        name="league_avg_pts_allowed_pg"
    )
    opponent_defense = defense_strength.rename(columns={"team": "opponent"})
    opponent_defense = opponent_defense.assign(season=opponent_defense["season"] + 1)
    opponent_defense = opponent_defense.merge(
        league_avg.assign(season=league_avg["season"] + 1), on=["season", "position"], how="left"
    )
    opponent_defense = opponent_defense[opponent_defense["season"] == target_season]
    opponent_defense["matchup_factor"] = (
        opponent_defense["pts_allowed_pg"] / opponent_defense["league_avg_pts_allowed_pg"]
    )

    weeks = pd.DataFrame({"week": weekly_matchups["week"].unique()})
    schedule = board[
        ["player_id", "team", "position", "ppg_pred", "games_est", "current_injury_status", "status", "manual_override_note"]
    ].merge(weeks, how="cross")
    schedule = schedule.merge(weekly_matchups, on=["team", "week"], how="left")

    schedule = schedule.merge(
        opponent_defense[["opponent", "position", "matchup_factor"]], on=["opponent", "position"], how="left"
    )
    schedule["matchup_factor"] = schedule["matchup_factor"].fillna(1.0)
    schedule["is_bye"] = schedule["opponent"].isna()
    definite_out = (
        schedule["current_injury_status"].isin(WEEKLY_DEFINITE_OUT_STATUSES)
        | (schedule["status"] == RESERVE_ROSTER_STATUS)
        # A note alone isn't enough: Josh Jacobs kept one after he was cleared to
        # play (games_est 9), and was wrongly projected at 0 every week.
        | (schedule["manual_override_note"].notna() & (schedule["games_est"] == 0))
    )
    schedule["weekly_points_pred"] = (
        schedule["ppg_pred"] * (1 + matchup_strength * (schedule["matchup_factor"] - 1))
    ).where(~(schedule["is_bye"] | definite_out), 0.0)
    return schedule[["player_id", "week", "opponent", "is_bye", "matchup_factor", "weekly_points_pred"]]


def compute_weekly_walk_forward_residuals(
    training_table: pd.DataFrame,
    enriched_weekly: pd.DataFrame,
    defense_strength: pd.DataFrame,
    start_season: int = 2019,
    end_season: int = 2026,
) -> pd.DataFrame:
    """Real historical (actual - predicted) errors for a SINGLE WEEK's point
    estimate, made the same way as the weekly locks (preseason rate updated
    with that season's earlier games, then the reduced matchup adjustment -
    see update_rate and MATCHUP_STRENGTH), pooled by position - the raw material for
    simulate_weekly_outcomes.

    Deliberately a SEPARATE residual pool from compute_walk_forward_residuals
    (the season-level one): a season average smooths out real week-to-week
    variance a single game doesn't have, so reusing the season pool would
    understate weekly boom/bust range.

    Only pooled by POSITION, not further split by a matchup-difficulty
    bucket (unlike the games_est bucketing _draw_simulated_totals uses) -
    tested first, not assumed: real weekly residual std varies only
    trivially across matchup_factor quartiles at every position (QB
    7.95-8.45, RB 6.31-6.81, WR 5.70-6.11, TE 4.47-4.85 - noise-level
    spread, and if anything slightly HIGHER in the easiest-matchup quartile
    at every position, not the toughest), and correlating matchup extremity
    with absolute residual gives r=0.02-0.05 (statistically detectable at
    this sample size but practically negligible - under 0.3% of variance
    explained). Bucketing by matchup difficulty would add real complexity
    for no real gain, matching this project's standing discipline against
    shipping a plausible-sounding conditioning variable the data doesn't
    support (2026-09-11 investigation - also separately found and rejected,
    same session: a defense-specific personnel-package weakness, e.g. "bad
    vs 11 personnel," which showed real year-over-year persistence on its
    own (r=0.22-0.29) but added ZERO incremental predictive value over the
    existing matchup_factor once tested decisively, r=0.02 with the
    existing model's own residual - a defense that looks personnel-
    specific-weak is, once you dig in, just a defense that's generally weak
    against that position, which matchup_factor already captures; and
    real matchup difficulty was ALSO tested against snap-share reallocation
    by position - r < 0.05 everywhere, no real game-script-driven volume
    shift detected).

    Only includes weeks the player actually has a real stat line (an actual
    game played) - this is a RATE residual pool, not a play/no-play one
    (project_weekly_points already handles play/no-play separately via
    WEEKLY_DEFINITE_OUT_STATUSES).
    """
    league_avg = defense_strength.groupby(["season", "position"])["pts_allowed_pg"].mean().reset_index(
        name="league_avg_pts_allowed_pg"
    )
    opponent_defense = defense_strength.rename(columns={"team": "opponent"})
    opponent_defense = opponent_defense.merge(
        league_avg, on=["season", "position"], how="left"
    )
    opponent_defense["matchup_factor"] = (
        opponent_defense["pts_allowed_pg"] / opponent_defense["league_avg_pts_allowed_pg"]
    )
    opponent_defense_lagged = opponent_defense.assign(season=opponent_defense["season"] + 1)

    real_weekly = enriched_weekly[enriched_weekly["season_type"] == "REG"][
        ["player_id", "season", "week", "position", "opponent_team", "fantasy_points_target"]
    ].rename(columns={"opponent_team": "opponent"}).sort_values("week")
    # What each player had done that season before each game (the game itself is subtracted out)
    player_season = real_weekly.groupby(["player_id", "season"])["fantasy_points_target"]
    real_weekly["games_so_far"] = player_season.cumcount()
    real_weekly["points_so_far"] = player_season.cumsum() - real_weekly["fantasy_points_target"]

    results = []
    for test_season in range(start_season, end_season):
        train = training_table[training_table["season"] < test_season]
        test = training_table[training_table["season"] == test_season].dropna(subset=["wavg_ppg"]).copy()
        if train.empty or test.empty:
            continue
        models = fit_vet_models_by_position(train)
        test["ppg_pred"] = predict_vet_ppg(models, test)

        merged = real_weekly[real_weekly["season"] == test_season].merge(
            test[["player_id", "position", "ppg_pred"]], on=["player_id", "position"], how="inner"
        )
        merged = merged.merge(
            opponent_defense_lagged[opponent_defense_lagged["season"] == test_season][
                ["opponent", "position", "matchup_factor"]
            ],
            on=["opponent", "position"], how="left",
        )
        merged["matchup_factor"] = merged["matchup_factor"].fillna(1.0)
        rate = update_rate(merged["ppg_pred"], merged["points_so_far"], merged["games_so_far"])
        predicted = rate * (1 + MATCHUP_STRENGTH * (merged["matchup_factor"] - 1))
        merged["weekly_resid"] = merged["fantasy_points_target"] - predicted
        results.append(merged[["position", "weekly_resid"]])

    if not results:
        return pd.DataFrame(columns=["position", "weekly_resid"])
    return pd.concat(results, ignore_index=True)


def simulate_weekly_outcomes(
    week_board: pd.DataFrame, weekly_residuals: pd.DataFrame, n_sims: int = 10000, seed: int = 42
) -> pd.DataFrame:
    """Monte Carlo single-week simulation - real single-week residuals (see
    compute_weekly_walk_forward_residuals) resampled around each player's
    own `weekly_points_pred` (already computed by project_weekly_points),
    same reporting shape as simulate_season_outcomes (p10/p25/median/p75/
    p90, bust/boom probabilities) but at the player-WEEK grain.

    `week_board` must have `player_id`, `position`, `weekly_points_pred`,
    `is_bye`. A definite-out or bye week (weekly_points_pred already forced
    to 0 by project_weekly_points) is NOT simulated - it stays a
    deterministic 0, since there's no real variance question left once we
    already know they're not playing.

    Floored at -2.0 (not 0) - real single-game fantasy weeks can go
    slightly negative (a fumble-and-two-INT kind of week for a low-volume
    player), matching the real observed range in the residual pool, unlike
    a season TOTAL (simulate_season_outcomes floors at 0), which realistically
    never goes negative once summed across a real number of games.

    bust_prob/boom_prob bars are computed fresh from `week_board` itself
    (that week's own real slate), matching simulate_season_outcomes'
    dynamic-bar convention rather than a hardcoded number:
    - sim_bust_prob: P(simulated points < 3.0) - a low, fixed bar (roughly
      "did this pick contribute anything") rather than a replacement-level
      concept, which doesn't translate cleanly to a single week.
    - sim_boom_prob: P(simulated points >= that week's own top-10 average
      at the position) - directly analogous to the season version.
    """
    rng = np.random.default_rng(seed)
    n_players = len(week_board)
    n_weeks_sim = n_sims
    draws = np.zeros((n_players, n_weeks_sim))
    positions = week_board["position"].to_numpy()
    base = week_board["weekly_points_pred"].to_numpy()
    simulate_mask = ~(week_board["is_bye"].to_numpy()) & (base != 0.0)

    for position in pd.unique(positions):
        pool = weekly_residuals.loc[weekly_residuals["position"] == position, "weekly_resid"].to_numpy()
        row_mask = (positions == position) & simulate_mask
        if not row_mask.any():
            continue
        if len(pool) < 20:
            continue
        idx = rng.integers(0, len(pool), size=(row_mask.sum(), n_weeks_sim))
        draws[row_mask] = np.clip(base[row_mask][:, None] + pool[idx], -2.0, None)

    # deterministic rows (bye / definite-out / no residual pool) just repeat their own point estimate
    deterministic_mask = ~simulate_mask
    draws[deterministic_mask] = base[deterministic_mask][:, None]

    boom_by_pos = week_board.groupby("position")["weekly_points_pred"].apply(lambda s: s.nlargest(10).mean())
    boom_bar = week_board["position"].map(boom_by_pos).fillna(np.inf).to_numpy()[:, None]

    out = week_board[["player_id"]].copy()
    out["sim_p10"] = np.percentile(draws, 10, axis=1)
    out["sim_p25"] = np.percentile(draws, 25, axis=1)
    out["sim_median"] = np.percentile(draws, 50, axis=1)
    out["sim_p75"] = np.percentile(draws, 75, axis=1)
    out["sim_p90"] = np.percentile(draws, 90, axis=1)
    out["sim_bust_prob"] = (draws < 3.0).mean(axis=1)
    out["sim_boom_prob"] = (draws >= boom_bar).mean(axis=1)
    return out


def add_head_coach_features(
    table: pd.DataFrame, coach_history: pd.DataFrame, team_output: pd.DataFrame
) -> pd.DataFrame:
    """Add `new_head_coach` (1/0: did this team change HC from last season to
    this one) and `new_hc_prior_team_ppg` (that incoming coach's team's
    offensive output in the season right before this one, from
    compute_team_offensive_output - 0 if the coach wasn't a HC anywhere the
    prior season, e.g. a first-time HC or someone promoted from within, or
    if there was no coaching change at all).

    This only tracks HEAD coaches, not coordinators (see
    build_head_coach_history for why) - a new OC running the same HC's
    system is a real, common case this feature won't catch, by design/data
    limitation, not an oversight.
    """
    prev_coach = coach_history.rename(columns={"head_coach": "prev_head_coach"})
    prev_coach = prev_coach.assign(season=prev_coach["season"] + 1)

    merged = coach_history.merge(prev_coach, on=["team", "season"], how="left")
    merged["new_head_coach"] = (
        merged["prev_head_coach"].notna() & (merged["head_coach"] != merged["prev_head_coach"])
    ).astype(int)

    # the new coach's own team+season from last year (wherever they were, if anywhere)
    prev_output = team_output.rename(columns={"team": "prev_hc_team", "team_offensive_ppg": "new_hc_prior_team_ppg"})
    prev_coach_team = coach_history.rename(columns={"team": "prev_hc_team", "head_coach": "coach_lookup"})
    prev_coach_team = prev_coach_team.assign(season=prev_coach_team["season"] + 1)
    merged = merged.merge(
        prev_coach_team, left_on=["head_coach", "season"], right_on=["coach_lookup", "season"], how="left"
    )
    merged = merged.merge(prev_output, on=["prev_hc_team", "season"], how="left")
    # only relevant when there WAS a coaching change and the new team differs from where they just were
    merged.loc[
        (merged["new_head_coach"] == 0) | (merged["prev_hc_team"] == merged["team"]), "new_hc_prior_team_ppg"
    ] = 0
    merged["new_hc_prior_team_ppg"] = merged["new_hc_prior_team_ppg"].fillna(0)

    table = table.merge(
        merged[["team", "season", "new_head_coach", "new_hc_prior_team_ppg"]], on=["team", "season"], how="left"
    )
    table["new_head_coach"] = table["new_head_coach"].fillna(0)
    table["new_hc_prior_team_ppg"] = table["new_hc_prior_team_ppg"].fillna(0)
    return table


def add_offensive_coordinator_context(
    board: pd.DataFrame, oc_data: pd.DataFrame, team_output: pd.DataFrame
) -> pd.DataFrame:
    """Merge in the maintained offensive-coordinator dataset (see
    data/coaching/offensive_coordinators_2026.csv) as INFORMATIONAL board
    columns - NOT a trained model feature. OC lineage has no structured
    historical data source anywhere (unlike head coaches - see
    build_head_coach_history), so this file only covers 2026, researched by
    hand. Once several seasons accumulate here, it could become a real
    trained feature the same way new_head_coach is; for now it's context for
    the human reading the board, refreshed by hand each offseason.

    `oc_prev_team_ppg` is only populated when `previous_role` was explicitly
    an "offensive coordinator" job at another identifiable NFL team (looked
    up via compute_team_offensive_output for the season right before this
    one) - internal promotions and non-OC prior roles (position coach, etc.)
    don't have a comparable external track record to look up.
    """
    oc = oc_data.copy()
    oc["lookup_season"] = oc["season"] - 1
    prev_output = team_output.rename(
        columns={"team": "previous_team", "season": "lookup_season", "team_offensive_ppg": "oc_prev_team_ppg"}
    )
    oc = oc.merge(prev_output, on=["previous_team", "lookup_season"], how="left")
    oc.loc[oc["previous_role"] != "offensive coordinator", "oc_prev_team_ppg"] = pd.NA

    return board.merge(
        oc[
            [
                "team",
                "offensive_coordinator",
                "previous_team",
                "previous_role",
                "is_internal_promotion",
                "oc_prev_team_ppg",
            ]
        ],
        on="team",
        how="left",
    )


def add_weighted_history_features(
    table: pd.DataFrame,
    season_stats: pd.DataFrame,
    healthy_season_stats: pd.DataFrame | None = None,
    weights: list[float] = HISTORY_WEIGHTS,
    full_season_games: int = 17,
) -> pd.DataFrame:
    """Blend the last `len(weights)` seasons of each stat into one
    recency-weighted feature (`wavg_<stat>`) instead of relying only on the
    single most recent season.

    This is what lets a proven player coming off one down/injury year still
    show up as good on paper: someone who put up 18 ppg for two years then
    had a 12-ppg down year lands around 15-16 here (weighted toward, but not
    solely anchored to, the down year) instead of being fully anchored to it
    the way a single prior-season feature would be.

    Weights default to 50/30/20 for the last 3 seasons, renormalized per
    player based on how many of those seasons actually exist - e.g. a
    2nd-year player with only 1 prior season just uses that season at full
    weight, not 50% weight against two missing/zero seasons.

    Each season's contribution to the RATE-stat blend (not games_played -
    see below) is ALSO scaled by how many games it contains relative to a
    full season (games_played / full_season_games, capped at 1), on top of
    the base recency weight. Without this, a heavily injury-SHORTENED
    season gets the SAME weight as a full healthy season purely because of
    when it happened, letting a small, unrepresentative sample dominate a
    player's history - e.g. McCaffrey's 4-game 2024 was getting full 30%
    recency weight in wavg_ppg despite being a tiny sample, even though his
    very next season (2025, a full 17 games) already showed he'd fully
    recovered. `games_played`'s own blend is NOT reliability-weighted this
    way - scaling games played by games played would be circular.

    `healthy_season_stats`, if given, is used as the source for every RATE
    stat (RATE_STAT_COLUMNS - ppg, targets_pg, etc.) INSTEAD of season_stats -
    i.e. built with weeks affected by a persisting injury excluded (see
    aggregate_healthy_season_stats), so a lingering injury doesn't drag down
    what we treat as a player's true talent level. `games_played`
    (durability) always comes from the unfiltered `season_stats` regardless -
    durability should reflect games ACTUALLY played, healthy or not.
    """
    if healthy_season_stats is None:
        healthy_season_stats = season_stats

    table = table.copy()
    lag_cols_by_stat = {stat: [] for stat in SEASON_STAT_COLUMNS}
    games_col_by_lag = {}

    for lag, _ in enumerate(weights, start=1):
        games_col = f"_lag{lag}_games_played"
        games_shifted = season_stats[["player_id", "season", "games_played"]].rename(
            columns={"games_played": games_col}
        )
        games_shifted = games_shifted.assign(season=games_shifted["season"] + lag)
        table = table.merge(games_shifted, on=["player_id", "season"], how="left")
        lag_cols_by_stat["games_played"].append(games_col)
        games_col_by_lag[lag] = games_col

        rate_cols = [f"_lag{lag}_{c}" for c in RATE_STAT_COLUMNS]
        rate_shifted = healthy_season_stats.rename(columns=dict(zip(RATE_STAT_COLUMNS, rate_cols)))
        rate_shifted = rate_shifted.assign(season=rate_shifted["season"] + lag)
        table = table.merge(
            rate_shifted[["player_id", "season", *rate_cols]], on=["player_id", "season"], how="left"
        )
        for stat, col in zip(RATE_STAT_COLUMNS, rate_cols):
            lag_cols_by_stat[stat].append(col)

    weight_arr = np.array(weights)
    # How "full" each lag's season was (0-1), 0 (not NaN) when that season
    # doesn't exist at all - avoids NaN propagating into the weighted sums.
    reliability_by_lag = np.column_stack(
        [
            np.nan_to_num(
                (table[games_col_by_lag[lag]].to_numpy(dtype=float) / full_season_games).clip(0, 1),
                nan=0.0,
            )
            for lag in range(1, len(weights) + 1)
        ]
    )

    for stat, cols in lag_cols_by_stat.items():
        values = table[cols].to_numpy(dtype=float)
        available = ~np.isnan(values)
        effective_weight = (
            np.broadcast_to(weight_arr, values.shape)
            if stat == "games_played"
            else weight_arr[np.newaxis, :] * reliability_by_lag
        )
        weighted_sum = np.nansum(np.nan_to_num(values, nan=0.0) * effective_weight, axis=1)
        weight_total = (available * effective_weight).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            table[f"wavg_{stat}"] = np.where(weight_total > 0, weighted_sum / weight_total, np.nan)
        table = table.drop(columns=cols)

    return table


def build_season_training_table(
    season_stats: pd.DataFrame,
    rosters: pd.DataFrame,
    schedules: pd.DataFrame,
    snap_share: pd.DataFrame,
    contract_history: pd.DataFrame,
    sos: pd.DataFrame,
    ecr_history: pd.DataFrame,
    healthy_season_stats: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the veteran training table: for each player-season Y where we
    also have that player's season Y-1 stats, attach recency-weighted
    multi-season history (`wavg_`, see add_weighted_history_features) plus
    last season's games played (`prev_games_played`, for durability) as
    features, and season Y's `ppg` as the target.

    Players with no season Y-1 row (true rookies, or anyone who missed the
    entire prior season) are excluded here - the model literally has nothing
    to condition on for them. They're handled by the separate rookie model
    (see build_rookie_training_table), which uses draft capital instead.

    `healthy_season_stats`, if given, is passed through to
    add_weighted_history_features so the `wavg_` rate features are built
    from injury-affected weeks excluded (see aggregate_healthy_season_stats).
    """
    prior_games = season_stats.rename(
        columns={"games_played": "prev_games_played", "made_playoffs": "prev_made_playoffs", "touches": "prev_touches"}
    )
    prior_games = prior_games.assign(season=prior_games["season"] + 1)
    prior_games = prior_games[["player_id", "season", "prev_games_played", "prev_made_playoffs", "prev_touches"]]

    table = season_stats.merge(prior_games, on=["player_id", "season"], how="inner")
    table = add_weighted_history_features(table, season_stats, healthy_season_stats)
    table = add_age_feature(table, rosters)
    table = add_age_curve_features(table)
    table = add_touch_volume_features(table)
    table = add_team_change_feature(table, rosters)
    table = add_vacated_opportunity_features(table, compute_vacated_opportunity(season_stats, rosters))
    coach_history = build_head_coach_history(schedules)
    team_output = compute_team_offensive_output(season_stats, rosters)
    table = add_head_coach_features(table, coach_history, team_output)
    table = add_snap_share_trend_features(table, compute_snap_share_trend(snap_share))
    table = add_contract_signal_features(table, contract_history)
    table = add_strength_of_schedule_features(table, sos)
    table = add_preseason_market_features(table, compute_preseason_market_rank(ecr_history, season_stats))
    return table


def find_players_returning_from_lost_season(
    season_stats: pd.DataFrame, rosters: pd.DataFrame, target_season: int
) -> pd.DataFrame:
    """Find players who have NO season_stats row for `target_season - 1`
    (zero games played that season - hurt all year, on IR, suspended, etc.)
    but DO have real games in `target_season - 2` or `target_season - 3`,
    AND are on an active roster for `target_season` itself - i.e. a real,
    currently-rostered player returning from a fully lost season, not
    someone whose career simply ended.

    Found 2026-08-27 via the team-PPG-consistency check: Cleveland's real
    depth_chart_rank==1 QB is Deshaun Watson (confirmed 2026 Week 1 starter
    as of a real news check, after missing the entire 2025 season with a
    second Achilles tear) - but he was completely ABSENT from the board,
    not floored or discounted. Root cause: build_prediction_features only
    ever looked at season_stats[target_season - 1], and a player with ZERO
    games that season has no row there at all - a structural gap, not a
    calibration issue. Checked the scope before fixing: 42 real, currently
    active 2026 roster players are missing this same way (Watson, Will
    Levis, Tank Dell, Jonathon Brooks, and 38 much less relevant deep-bench
    names) - most would be correctly near-irrelevant even if included, but
    a few (Watson chief among them) are real, board-relevant misses.

    Validated this is a fittable population before adding it, not just
    patched in blind: the RAW "missed a season, had games before" cohort
    (2012-2025, unconditioned) is 90% players whose careers had simply
    ended (mean 0.59 games in the return season) - clearly not comparable
    to Watson. But conditioned the SAME way as every other role-transition
    check this session (current depth_chart_rank==1, from the
    contemporaneous week-1/2 snapshot): a completely different, much
    healthier population - mean 11.55 games played, median 14 (n=44). This
    is close enough to the already-validated 1-7-games-missed role-upgrade
    cohort's own outcome (QB healthy constant: 11.00 games) that it's
    reasonably treated as the SAME underlying phenomenon (a current starter
    with little-to-no recent track record) rather than needing its own
    separate calibration - once these players get a row at all, the
    existing role-upgrade machinery (prev_games_played < 8 already
    naturally includes 0) picks them up automatically.

    Deliberately does NOT extend build_season_training_table (the model-
    FITTING path) the same way - the Ridge model's own ppg_pred is not
    where the real accuracy comes from for this population anyway (the
    board-build-time role-upgrade replacement functions are), and training
    on this rare, thin-signal population risked destabilizing the model's
    coefficients for the much larger, well-behaved normal population with
    little benefit. This function only feeds the PREDICTION path.

    BUG FOUND AND FIXED 2026-09-01, during a routine live-data refresh:
    `active_roster` originally required status == "ACT" specifically, which
    silently re-excludes exactly the population this function exists to
    catch, the moment a real preseason roster-cutdown pull updates their
    status to a non-CUT/RET reserve designation. Caught via the board-vs-
    previous-board diff: Tank Dell (HOU WR, this function's own docstring
    example of "hurt all year, on IR") disappeared from the board the
    instant his 2026 status flipped from ACT to RES - the exact Watson-
    shaped gap this function was built to close, reopened by a stricter
    status filter than the rest of the pipeline uses. The main board's own
    final status filter (EXCLUDED_STATUSES = {"RET", "CUT"} in
    build_draft_rankings.py) already treats "still on an NFL roster in any
    non-retired/non-cut capacity" as worth ranking - IR/PUP/Reserve
    included, since that's precisely the state a real injury-recovery
    return case sits in. This function's own gate was stricter than that
    without a stated reason, and directly conflicted with it for the one
    population it targets. Fixed to use the same RET/CUT-only exclusion,
    so a real player toggling between ACT and a reserve designation (a
    normal, frequent occurrence around roster cutdown and in-season IR
    moves) no longer flips them on and off the board for a reason that has
    nothing to do with whether they're actually still on the team.
    """
    excluded = {"RET", "CUT"}
    had_prev = set(season_stats[season_stats["season"] == target_season - 1]["player_id"])
    had_earlier = set(
        season_stats[season_stats["season"].isin([target_season - 2, target_season - 3])]["player_id"]
    )
    active_roster = set(
        rosters[(rosters["season"] == target_season) & (~rosters["status"].isin(excluded))]["gsis_id"]
    )
    returning_ids = (had_earlier - had_prev) & active_roster
    if not returning_ids:
        return pd.DataFrame(columns=["player_id", "player_display_name", "position", "games_played",
                                      "made_playoffs", "touches"])

    latest = (
        season_stats[season_stats["player_id"].isin(returning_ids)]
        .sort_values("season")
        .drop_duplicates(subset="player_id", keep="last")[["player_id", "player_display_name", "position"]]
    )
    latest["games_played"] = 0
    latest["made_playoffs"] = 0
    latest["touches"] = 0
    return latest


def build_prediction_features(
    season_stats: pd.DataFrame,
    target_season: int,
    rosters: pd.DataFrame,
    schedules: pd.DataFrame,
    snap_share: pd.DataFrame,
    contract_history: pd.DataFrame,
    sos: pd.DataFrame,
    ecr_history: pd.DataFrame,
    healthy_season_stats: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build feature rows for predicting `target_season`, which hasn't been
    played yet (so it has no row of its own in season_stats) - from each
    returning player's recency-weighted recent history.

    Same construction as build_season_training_table, just for a single
    target season that doesn't need to already exist in the data. Includes
    players who have a season_stats row for target_season - 1 (i.e. played
    last season), PLUS players returning from a fully lost season (see
    find_players_returning_from_lost_season) - true rookies with zero NFL
    history at all are handled separately (see build_rookie_training_table/
    project_rookies).
    """
    prior = season_stats[season_stats["season"] == target_season - 1].copy()
    returning = find_players_returning_from_lost_season(season_stats, rosters, target_season)
    cols = ["player_id", "player_display_name", "position", "games_played", "made_playoffs", "touches"]
    table = pd.concat([prior[cols], returning[cols]], ignore_index=True).rename(
        columns={"games_played": "prev_games_played", "made_playoffs": "prev_made_playoffs", "touches": "prev_touches"}
    )
    table["season"] = target_season
    table = add_weighted_history_features(table, season_stats, healthy_season_stats)
    table = add_age_feature(table, rosters)
    table = add_age_curve_features(table)
    table = add_touch_volume_features(table)
    table = add_team_change_feature(table, rosters)
    table = add_vacated_opportunity_features(table, compute_vacated_opportunity(season_stats, rosters))
    coach_history = build_head_coach_history(schedules)
    team_output = compute_team_offensive_output(season_stats, rosters)
    table = add_head_coach_features(table, coach_history, team_output)
    table = add_snap_share_trend_features(table, compute_snap_share_trend(snap_share))
    table = add_contract_signal_features(table, contract_history)
    table = add_strength_of_schedule_features(table, sos)
    table = add_preseason_market_features(table, compute_preseason_market_rank(ecr_history, table))
    return table


def make_vet_pipeline() -> Pipeline:
    """Same shape as the weekly model's pipeline (median-impute + Ridge) -
    simple and explainable, and this dataset is much smaller (one row per
    player per season, not per week), so a heavier model has even less to
    work with here than it did for the weekly model.
    """
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("ridge", Ridge(alpha=1.0))])


def fit_vet_models_by_position(train: pd.DataFrame) -> dict[str, Pipeline]:
    """Fit one Ridge model per position predicting next season's PPG from
    recency-weighted multi-season history (`wavg_`) + age + team_changed.
    """
    models = {}
    for position, feature_cols in POSITION_VET_FEATURES.items():
        pos_train = train[train["position"] == position].dropna(subset=["wavg_ppg"])
        if pos_train.empty:
            continue
        pipeline = make_vet_pipeline()
        pipeline.fit(pos_train[feature_cols], pos_train["ppg"])
        models[position] = pipeline
    return models


def predict_vet_ppg(models: dict[str, Pipeline], rows: pd.DataFrame) -> pd.Series:
    """Predict next-season PPG for each row using its position's model."""
    preds = pd.Series(index=rows.index, dtype=float)
    for position, feature_cols in POSITION_VET_FEATURES.items():
        mask = rows["position"] == position
        if not mask.any() or position not in models:
            continue
        preds.loc[mask] = models[position].predict(rows.loc[mask, feature_cols])
    return preds


DURABILITY_FEATURES = [
    "prev_games_played", "wavg_games_played", "prev_made_playoffs", "wavg_ppg",
    "years_past_decline_age", "team_changed", "cap_percent",
]
"""Feature set for the GBM durability model (see fit_durability_models_by_
position) - deliberately includes wavg_ppg (a talent/role proxy), unlike
the old linear formula which only ever looked at trailing games history.
That's what lets a tree-based model discover the elite x recent-injury
interaction (2026-08-28) automatically, instead of it needing to be found
by hand and hand-patched as a separate correction.
"""


DURABILITY_MONOTONIC_CST = [1, 1, 0, 0, 0, 0, 0]
"""Monotonic constraints for make_durability_pipeline, aligned to
DURABILITY_FEATURES: prev_games_played and wavg_games_played are forced
non-decreasing (more trailing health can never predict FEWER expected
games at the same level of the other features) - added 2026-08-28 after
catching a real anomaly in the unconstrained model (Jahmyr Gibbs, a
perfectly healthy elite RB, initially predicted BELOW several less-healthy
comps - a sparse-region overfit artifact, the same class of instability
this project has repeatedly guarded against with linear models). Verified
this wasn't just a band-aid: walk-forward MAE with the constraint is equal
to or slightly BETTER than unconstrained (2012-2025: ALL 3.251->3.239),
so it's a strict improvement, not an accuracy/safety tradeoff. The other
five features (prev_made_playoffs, wavg_ppg, years_past_decline_age,
team_changed, cap_percent) are left unconstrained since their true
relationship to durability isn't monotonic in isolation - it's the
elite x recent-injury INTERACTION (wavg_ppg combined with a low
prev_games_played) that GBM needs the freedom to learn, not a flat rule.
"""

DURABILITY_USAGE_FEATURE = "wavg_target_share"
DURABILITY_USAGE_POSITIONS = {"RB", "TE"}
"""RB/TE-only addition to the durability feature set, appended after the
base DURABILITY_FEATURES. Added 2026-08-29 investigating Brock Bowers: the
GBM's elite-talent detection runs off wavg_ppg, but a high-volume, catch-
heavy TE's raw half-PPR ppg can look unremarkable even when his real
opportunity (target share) is elite - Bowers' own wavg_ppg (~9.1) doesn't
read as elite despite a 92% snap share and a real target-hog role, which
plausibly explains why the "elite player, clean recovery from a real
injury" pattern the GBM is supposed to rediscover (see fit_durability_
models_by_position's docstring) doesn't fire for a case like his.

Tested (not assumed) before shipping, same rigor established earlier this
session (multi-season walk-forward, not a single test-season snapshot):
across 6 independent test seasons (2020-2025), adding wavg_target_share to
the durability feature set improved MAE for RB (3.363->3.341) and TE
(3.075->3.062), was flat for QB (3.054->3.053, no signal - target_share
isn't a meaningful concept for a passer), and was slightly WORSE for WR
(3.164->3.172, small but consistently in the wrong direction) - directly
matching this session's "don't blanket, check by position" rule, so this
is RB/TE only, not all four positions.

Also tested directly on the narrow cohort this is actually meant to help
(elite usage - top-quartile wavg_target_share within position - AND a
recent short season, prev_games_played<14, Bowers' exact profile): the
BASE model currently under-predicts this cohort's real games_played by a
real, systematic margin (RB resid +0.77, TE resid +1.79 games - the model
is too conservative specifically here); adding wavg_target_share narrows
both gaps (RB resid +0.77->+0.63, TE resid +1.79->+1.66) - real, if
modest, movement in the right direction. WR's OWN cohort residual was
already near zero either way (-0.03 to -0.06), consistent with WR not
needing this signal - the base model isn't miscalibrated for high-usage
WRs the way it is for RB/TE.
"""


def make_durability_pipeline(mono_cst: list[int] | None = None) -> Pipeline:
    """GBM pipeline for durability (real games_played) prediction."""
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("gbm", HistGradientBoostingRegressor(max_depth=3, random_state=42,
                                                             monotonic_cst=mono_cst or DURABILITY_MONOTONIC_CST))])


def durability_features_for_position(position: str) -> list[str]:
    """DURABILITY_FEATURES, plus DURABILITY_USAGE_FEATURE for RB/TE only -
    see DURABILITY_USAGE_POSITIONS' docstring for why this is position-
    gated rather than shared across all four positions."""
    if position in DURABILITY_USAGE_POSITIONS:
        return DURABILITY_FEATURES + [DURABILITY_USAGE_FEATURE]
    return DURABILITY_FEATURES


def durability_monotonic_cst_for_position(position: str) -> list[int]:
    """DURABILITY_MONOTONIC_CST, extended with an unconstrained (0) slot for
    DURABILITY_USAGE_FEATURE when it's included - see durability_features_
    for_position."""
    if position in DURABILITY_USAGE_POSITIONS:
        return DURABILITY_MONOTONIC_CST + [0]
    return DURABILITY_MONOTONIC_CST


def fit_durability_models_by_position(train: pd.DataFrame) -> dict[str, Pipeline]:
    """Fit one GBM model per position predicting real games_played from
    DURABILITY_FEATURES - REPLACES the old estimate_games_played (a
    recency-weighted average of trailing games_played, clip(upper=17),
    plus a pile of hand-found/hand-patched corrections: RECENT_INJURY_
    THRESHOLD-gated bounce-back, a QB-specific bounce-back refit, and an
    elite-player-recent-injury boost).

    Found and shipped 2026-08-28, following a long investigation chain:
    user pushback on Patrick Mahomes (near-replacement despite elite real
    talent) and Dak Prescott (below replacement despite a full healthy
    2025, dragged down by a fully-resolved 2024 hamstring injury still
    sitting at 30% recency weight) - both traced to real, individually-
    validated corrections that nonetheless left real players looking
    wrong. Rather than keep hand-discovering and hand-patching one
    interaction at a time (the elite x recent-injury boost shipped
    earlier the same day was already the fourth distinct correction layered
    onto the base formula), tested whether a fundamentally different
    approach captures these patterns automatically.

    First tested whether the LINEAR WEIGHTING SCHEME itself (the 0.5/0.3/
    0.2 three-year recency weights, shared with the rate-stat blend but
    never separately validated for durability) was the problem - it
    wasn't. Directly tested the user's "punished too much for one bad
    year" hypothesis via the natural robust-statistic fix (median of the
    last 3 seasons, which would fully ignore a single outlier injury year
    - exactly what would rescue Dak's specific case, median(17,8,17)=17)
    - walk-forward evaluated across 2010-2025 (n=3513-5912 depending on
    window): median performs WORSE than the current weighted mean in
    EVERY position (e.g. overall MAE 3.71 vs 3.64), as do equal weights,
    fewer years of history, or "max of last 2." The current weighting is
    already close to optimal among simple reweighting/robust-statistic
    alternatives - real injuries carry genuine recurrence signal on
    average across the population, even though any INDIVIDUAL case (like
    Dak's) might turn out fine; a statistic that fully ignores a bad year
    throws away real predictive information. Only a 4-year window with a
    modest 4th-year weight (0.4/0.3/0.2/0.1) beat the current 3-year
    scheme, and only marginally (~0.5-1%).

    The GBM alternative, by contrast, is a real, substantial, robustly
    validated improvement - not from reweighting the same information
    differently, but from using MORE information (talent level via
    wavg_ppg, age, job security via cap_percent) and letting a tree find
    real interactions (like elite x recent-injury) automatically instead
    of requiring each one to be hand-discovered. Backtested through every
    season with enough trailing history to predict at all (2012-2025, 14
    seasons, minimum 391 players in any single test season - all data,
    not a cherry-picked recent window): QB MAE 3.164->3.117 (+1.5%), RB
    3.859->3.443 (+10.8%), WR 3.598->3.197 (+11.1%), TE 3.362->3.200
    (+4.8%), ALL 3.555->3.251 (+8.6%) - a real, consistent, position-
    general improvement, most pronounced at RB/WR where durability
    matters most and QB's own gain is real but modest (QB has the
    smallest per-season sample of the four positions).

    User's explicit decision on scope: GBM REPLACES the base formula
    (including the bounce-back correction and the elite-recent-injury
    boost - GBM should rediscover both automatically via its feature set)
    but does NOT replace the role-transition corrections
    (apply_role_upgrade_durability_boost, apply_qb_backup_games_est,
    apply_qb_starter_floor) - those are about a player's CURRENT depth-
    chart role, a live signal a model trained only on trailing historical
    stats has no way to see, and remain layered on top of this base
    model's output exactly as they were layered on top of the old linear
    formula.

    Real, VALIDATED anomaly caught before shipping (see
    DURABILITY_MONOTONIC_CST): the unconstrained model initially predicted
    Jahmyr Gibbs (a perfectly healthy elite RB, prev_games_played=17,
    wavg_games_played=16.6) BELOW several less-healthy comps - a real
    instability, not a typo. Checked whether this was overfit noise or a
    real pattern before "fixing" it either way: real historical RBs with
    prev_games_played==17 average only 13.57 games the FOLLOWING season
    (n=75), and the elite-and-perfectly-healthy subset matching Gibbs'
    profile averages 14.07-14.42 (n=19-30) - so the LOW number itself is
    real and validated, not an artifact; RB workload risk is largely
    independent of recent health, a real pattern the old linear formula
    (which had nothing to correct for a fully healthy player) never
    captured at all. The instability that WAS a real problem - GBM
    initially ranking a perfectly healthy player BELOW some less-healthy
    ones, not just lower than intuition suggested - was fixed with
    DURABILITY_MONOTONIC_CST, which came back equal-or-better on walk-
    forward accuracy, a genuine improvement rather than an accuracy
    tradeoff.
    """
    models = {}
    for position in POSITION_VET_FEATURES:
        feats = durability_features_for_position(position)
        pos_train = train[train["position"] == position].dropna(subset=feats + ["games_played"])
        if pos_train.empty:
            continue
        pipeline = make_durability_pipeline(durability_monotonic_cst_for_position(position))
        pipeline.fit(pos_train[feats], pos_train["games_played"].clip(upper=17))
        models[position] = pipeline
    return models


def predict_durability(models: dict[str, Pipeline], rows: pd.DataFrame, max_games: int = 17) -> pd.Series:
    """Predict real games_played for each row using its position's GBM
    durability model (see fit_durability_models_by_position), clipped to a
    real season length.
    """
    preds = pd.Series(index=rows.index, dtype=float)
    for position in POSITION_VET_FEATURES:
        mask = rows["position"] == position
        if not mask.any() or position not in models:
            continue
        feats = durability_features_for_position(position)
        preds.loc[mask] = np.clip(models[position].predict(rows.loc[mask, feats]), 0, max_games)
    return preds


def find_players_missing_career_stats(
    season_stats: pd.DataFrame, draft_picks: pd.DataFrame, rosters: pd.DataFrame, target_season: int
) -> pd.DataFrame:
    """Find real, drafted QB/RB/WR/TE picks from ANY season before
    `target_season` who have NEVER recorded a single season_stats row in
    their whole career, but ARE on an active `target_season` roster (not
    RET/CUT) - i.e. a real, currently-rostered player this pipeline has no
    trailing performance data for at all, and never will via the normal
    veteran path (which needs a `target_season - 1` row) or the rookie path
    (which only looks at `target_season`'s own draft class).

    Found 2026-09-01, investigating Travis Hunter's absence (WR/CB,
    Jacksonville, real 2025 #2 overall pick) - confirmed his gsis_id
    (00-0040718, resolvable via `current_depth_chart` and `draft_picks`, so
    not a crosswalk problem) has ZERO rows anywhere in `weekly_stats`,
    offense or defense, for any week - a genuine upstream gap in
    nflreadpy's own stat tracking for him specifically (plausibly because
    he's a rare true two-way player and the provider's classification
    doesn't cleanly bucket him), not something fixable by re-joining. He
    falls into the same structural hole `find_players_returning_from_lost_
    season` was built to close, but for a different reason - that function
    requires real games 2-3 seasons back to distinguish a genuine return
    case from a finished career, and a rookie who's never had any NFL row
    at all obviously can't clear that bar.

    Checked the scope before building a fix, not just patching this one
    name: 13 real players league-wide fit this shape (drafted, zero career
    stats, currently active) - most are legitimately thin/irrelevant
    (deep-round backup QBs who've never played a snap, a longtime fullback
    with real per-play production too small to generate a qualifying stat
    row, TEs buried on a depth chart) and would be correctly near-worthless
    even if included. Hunter is the one name in this group that's actually
    draft-capital-significant (pick 2 overall) and has real, current offensive
    usage (JAX depth chart: WR, pos_rank 4) - but the fix is general, keyed
    on the real underlying condition, not a name-driven special case.

    Fed into the ROOKIE curve (fit_rookie_curve/project_rookies), not the
    veteran model - same reasoning as a true rookie: there's no trailing
    performance to condition a Ridge model on, so the pick->production
    curve is the only usable signal, even though the pick number here is
    stale (from a prior draft class, not this year's). This is an honest,
    bounded approximation, not a precise projection - it will systematically
    UNDER-credit a player like Hunter who has real usage growth since being
    drafted that the rookie curve (calibrated on TRUE first-season outcomes)
    has no way to see - a real, known limitation of routing a second-year-
    plus player through a rookie-only curve, worth remembering rather than
    treating the resulting number as precise.
    """
    picks = draft_picks[
        (draft_picks["season"] < target_season)
        & draft_picks["position"].isin(POSITION_VET_FEATURES)
        & draft_picks["gsis_id"].notna()
    ]
    ever_had_stats = set(season_stats["player_id"])
    active_roster = set(
        rosters[(rosters["season"] == target_season) & (~rosters["status"].isin({"RET", "CUT"}))]["gsis_id"]
    )
    missing = picks[~picks["gsis_id"].isin(ever_had_stats) & picks["gsis_id"].isin(active_roster)]
    return missing.sort_values("season").drop_duplicates(subset="gsis_id", keep="last")


def build_rookie_training_table(season_stats: pd.DataFrame, draft_picks: pd.DataFrame) -> pd.DataFrame:
    """Find each drafted player's actual rookie season (their first season
    with a recorded stat line matching their draft class year) and attach
    their draft round/pick.

    Drafted skill-position players who never recorded a single game that
    season (hurt all year, buried on the depth chart, etc.) are added back
    in as zero production, not silently excluded - otherwise the historical
    average is quietly conditioned on "drafted AND played at least once,"
    which overstates the true expected value of a given draft slot. This
    means a round's average, e.g., 8.5 ppg, is a true expected value across
    everyone drafted at that slot historically - including the real chance
    of a rookie contributing nothing at all - not "8.5 ppg if they play."
    """
    picks = draft_picks.dropna(subset=["gsis_id"]).rename(
        columns={"gsis_id": "player_id", "season": "draft_season", "position": "draft_position"}
    )
    picks = picks[picks["draft_position"].isin(POSITION_VET_FEATURES)]

    # Use season_stats' own charted position (actual NFL usage) for players
    # who DID play, in case it ever differs from their draft-listed position
    # (e.g. a college DB drafted as a WR project) - keep draft_position
    # around separately as the fallback for players who never played at all.
    rookie_stats = season_stats.merge(picks, on="player_id", how="inner")
    rookie_stats = rookie_stats[rookie_stats["season"] == rookie_stats["draft_season"]]

    played_keys = rookie_stats[["player_id", "draft_season"]].drop_duplicates()
    never_played = picks.merge(played_keys, on=["player_id", "draft_season"], how="left", indicator=True)
    never_played = never_played[never_played["_merge"] == "left_only"].drop(columns="_merge")
    never_played = never_played.assign(
        position=never_played["draft_position"], season=never_played["draft_season"], games_played=0, ppg=0.0
    )

    combined = pd.concat([rookie_stats.drop(columns="draft_position"), never_played], ignore_index=True)
    return combined


ROOKIE_GAMES_CEILING = {"QB": 17, "RB": 15, "WR": 15, "TE": 17}
"""Per-position cap on the rookie games curve's raw fit - replaces a flat
17 (see project_rookies/compute_rookie_walk_forward_residuals). QB's raw
fit never exceeds 17 in the first place (games_intercept ~16), so it's
left at 17 (a no-op). RB/WR/TE all have a raw fit that blows past 17 at
the top of the draft (intercepts of 23.2/22.5/29.2) - real historical top-
15-pick averages are RB 14.75, WR 12.90, TE 15.17 (2010-2025), so a flat
17 silently flattened nearly every early-round pick to an identical,
unrealistically optimistic number (Jeremiyah Love, pick 3, and Jadarian
Price, pick 32, both got exactly 17.0 despite an enormous real gap in
draft capital - the SAME differentiation problem the ppg curve was
originally built to fix, just on the games side).

Walk-forward tested candidate ceilings (12-17) against real outcomes,
2015-2025: RB/WR both show a small, real improvement at ceiling=15-16 (RB
MAE 4.556->4.547, WR 4.511->4.501) with no benefit from going lower (13:
worse, 12: worse); TE shows NO benefit from lowering at all (17 stays
best) - left unchanged. The AGGREGATE improvement is small because only a
handful of real picks are early enough to ever hit the old ceiling (RB:
n=12 in the top 15 across 15 years) - but that's exactly the point: this
fixes a small number of real, high-profile cases (a top pick shouldn't
get the identical games_est as a mid-first-rounder) without materially
changing anything for the much larger bulk of the class.

Chose 15 (not the raw top-15-pick empirical mean of ~13-15) deliberately
more generously than the raw average - matching the veteran durability
principle validated the same day: an expected-value MEAN sitting below a
full season does NOT mean "assume everyone misses games," it means a real
fraction of the historical cohort did, which pulls the average down even
though many players in the same cohort played all 17. The mean staying
below 17 is correct; showing that many still DO hit 17 is what the
Monte Carlo simulation's percentiles/boom_prob are for, not the point
estimate itself.
"""


ROOKIE_MARKET_FEATURE_POSITIONS = {"RB", "WR", "TE"}
"""Positions whose rookie curve blends in preseason_ecr_log alongside
log(pick) - see fit_rookie_curve. QB deliberately excluded: walk-forward
tested 2026-09-04 alongside RB/WR/TE and came back the wrong direction
(pooled MAE 4.47 -> 4.72, Spearman 0.523 -> 0.491, divergent-cohort
MAE -0.25) - the same weaker/mixed QB result already found for the
VETERAN version of this feature (see SKILL_VET_FEATURES), now confirmed
separately for rookies too. QB stays on the pure log(pick) curve.
"""


def _with_display_name_fallback(table: pd.DataFrame) -> pd.DataFrame:
    """draft_picks-derived tables (current_picks in project_rookies, the
    never-played branch of build_rookie_training_table) carry
    `pfr_player_name`, not `player_display_name` - compute_preseason_
    market_rank's crosswalk needs the latter. Falls back only where
    player_display_name is missing/null, never overwrites a real one.
    """
    table = table.copy()
    if "player_display_name" not in table.columns:
        table["player_display_name"] = pd.NA
    if "pfr_player_name" in table.columns:
        table["player_display_name"] = table["player_display_name"].fillna(table["pfr_player_name"])
    return table


def fit_rookie_curve(rookie_table: pd.DataFrame, ecr_history: pd.DataFrame) -> pd.DataFrame:
    """Historical rookie-season PPG and games played as a smooth function of
    OVERALL DRAFT PICK, fit per position - the whole "model" for projecting
    incoming rookies, since there's no prior-NFL-season data to anchor a
    regression on. For RB/WR/TE (see ROOKIE_MARKET_FEATURE_POSITIONS), also
    blends in the rookie's OWN real preseason market consensus rank
    (`preseason_ecr_log` - see compute_preseason_market_rank), the same
    real, dated historical signal already validated for the veteran model.

    Replaces a coarser round-bucket average. That approach gave every rookie
    in the same (position, round) bucket an IDENTICAL projection, which
    broke down badly at the top of round 1: the 2026 class has Jeremiyah
    Love (RB, pick 3 overall - a true top-3-overall selection, extraordinary
    for a running back) and Jadarian Price (RB, pick 32 - the very last pick
    of the same round) landing in the same bucket and getting the same
    ppg_pred/games_est, which is obviously wrong given how differently those
    two draft slots are actually valued.

    Base fit is a simple log-linear regression, `ppg ~ a + b*log(pick)` (and
    the same shape for games_played), per position - not a black-box model,
    matching this project's preference for something easily inspected and
    second-guessed. log(pick) rather than raw pick because draft capital
    value decays roughly log-linearly (well documented in draft-value chart
    literature, e.g. the Jimmy Johnson/Rich Hill AV curves) - value drops
    fast from pick 1 to pick 30, then flattens out through the late rounds,
    which a straight linear fit in raw pick number would not capture.

    Historical fit quality (2010-2025 draft classes, R² of ppg ~ log(pick)):
    QB 0.45, RB 0.35, TE 0.32, WR 0.30 - real, usable signal (a flat
    within-bucket average has an effective R² of 0), though naturally
    noisier than the veteran models since a single college/combine profile
    says much less than a played NFL season does.

    preseason_ecr_log addition (2026-09-04, prompted by three flagged
    players - Matthew Golden, KC Concepcion, Makai Lemon - whose landing-
    spot/situational upside the pick-only curve structurally can't see):
    walk-forward tested (2021-2025, same methodology as the veteran
    feature) for real improvement on REAL rookie-season outcomes, not
    market opinion. Real, consistent gains at every one of RB/WR/TE:
    Spearman improved in every WR fold tested; pooled MAE improved for all
    three (RB 2.94->2.93, WR 2.28->2.25, TE 1.76->1.64); the divergent
    cohort (pick-only prediction and real market rank disagree by >=8
    spots - exactly the Concepcion/Lemon shape) improved for all three
    (RB +0.08, WR +0.03, TE +0.10, n=98/158/69). QB tested the same way and
    came back the wrong direction (see ROOKIE_MARKET_FEATURE_POSITIONS) -
    excluded, matching the veteran feature's own QB exclusion.

    Sparse (pre-2021 draft classes have no real August ECR coverage, and a
    handful of names never cross-walk) - median-imputed within each
    position's training data, same treatment SKILL_VET_FEATURES gets via
    its own pipeline's SimpleImputer. The impute value is stored per
    position (`ecr_impute_value`) so project_rookies can apply the exact
    same fallback to a player whose OWN class doesn't yet have a resolvable
    preseason snapshot.
    """
    rookie_table = _with_display_name_fallback(rookie_table)
    market_rank = compute_preseason_market_rank(ecr_history, rookie_table)
    rookie_table = rookie_table.merge(market_rank, on=["player_id", "season"], how="left")

    rows = []
    for position, pos_table in rookie_table.groupby("position"):
        log_pick = np.log(pos_table["pick"].to_numpy(dtype=float))
        games_slope, games_intercept = np.polyfit(log_pick, pos_table["games_played"].to_numpy(dtype=float), 1)

        use_market = position in ROOKIE_MARKET_FEATURE_POSITIONS and pos_table["preseason_ecr_log"].notna().any()
        if use_market:
            ecr_impute_value = pos_table["preseason_ecr_log"].median()
            ecr_filled = pos_table["preseason_ecr_log"].fillna(ecr_impute_value).to_numpy(dtype=float)
            X = np.column_stack([log_pick, ecr_filled])
            reg = LinearRegression().fit(X, pos_table["ppg"].to_numpy(dtype=float))
            ppg_intercept, ppg_pick_coef, ppg_ecr_coef = reg.intercept_, reg.coef_[0], reg.coef_[1]
        else:
            ppg_pick_coef, ppg_intercept = np.polyfit(log_pick, pos_table["ppg"].to_numpy(dtype=float), 1)
            ppg_ecr_coef, ecr_impute_value = 0.0, 0.0

        rows.append(
            {
                "position": position,
                "ppg_intercept": ppg_intercept,
                "ppg_pick_coef": ppg_pick_coef,
                "ppg_ecr_coef": ppg_ecr_coef,
                "ecr_impute_value": ecr_impute_value,
                "games_intercept": games_intercept,
                "games_slope": games_slope,
                "n": len(pos_table),
            }
        )
    return pd.DataFrame(rows)


def project_rookies(
    current_draft_picks: pd.DataFrame, rookie_curve: pd.DataFrame, ecr_history: pd.DataFrame
) -> pd.DataFrame:
    """Apply each position's historical pick -> production curve (see
    fit_rookie_curve) to this year's actual draft class, giving each rookie
    a `ppg_pred` and `games_est` the same way veterans get one from the
    trained model - varying smoothly with the rookie's own pick number
    (and, for RB/WR/TE, their own real preseason market consensus rank -
    see fit_rookie_curve) instead of only their draft round.
    """
    picks = current_draft_picks[current_draft_picks["position"].isin(POSITION_VET_FEATURES)].copy()
    picks = picks.rename(columns={"gsis_id": "player_id"})

    # Row-level market rank for THIS draft class - a real, dated snapshot
    # (compute_preseason_market_rank only ever returns real historical
    # rows, so a class with no resolvable preseason coverage yet - e.g. a
    # very late UDFA no site bothered ranking - correctly gets NaN here,
    # not a fabricated value; the ecr_impute_value fallback below handles it
    # the same way training-time gaps are handled).
    picks_for_crosswalk = _with_display_name_fallback(picks)
    market_rank = compute_preseason_market_rank(ecr_history, picks_for_crosswalk)
    picks = picks.merge(market_rank, on=["player_id", "season"], how="left")

    picks = picks.merge(rookie_curve, on="position", how="left")
    log_pick = np.log(picks["pick"])
    ecr_value = picks["preseason_ecr_log"].fillna(picks["ecr_impute_value"])
    picks["ppg_pred"] = (
        picks["ppg_intercept"] + picks["ppg_pick_coef"] * log_pick + picks["ppg_ecr_coef"] * ecr_value
    ).clip(lower=0)
    raw_games = picks["games_intercept"] + picks["games_slope"] * log_pick
    ceiling = picks["position"].map(ROOKIE_GAMES_CEILING).fillna(17)
    picks["games_est"] = raw_games.clip(lower=0).combine(ceiling, min)
    return picks.drop(columns=[
        "ppg_intercept", "ppg_pick_coef", "ppg_ecr_coef", "ecr_impute_value",
        "games_intercept", "games_slope", "n", "preseason_ecr_log",
    ])


def _round_bucket(round_num: pd.Series) -> pd.Series:
    """Collapse draft round into 1/2/3/4/'5-7' buckets - rounds 5-7 ("Day 3")
    grouped together since per-round sample sizes get noisy fast that deep.
    Used only for the outcome-range display below, where a real grouped
    sample of actual outcomes is what's wanted (unlike the point-estimate
    curve above, a percentile isn't something you want to extrapolate from
    a smooth fit).
    """
    return round_num.clip(upper=5).map({1: "1", 2: "2", 3: "3", 4: "4", 5: "5-7"})


def compute_rookie_outcome_range(rookie_table: pd.DataFrame) -> pd.DataFrame:
    """Historical 10th/90th percentile rookie-season PPG by position and
    draft round - real spread, not a discount.

    Tested (and rejected) using a rookie-specific uncertainty discount on
    the point estimate itself: checked whether the outcome distribution at
    the top of the RB draft is right-skewed (a handful of stars like
    Barkley/Elliott inflating an unrepresentative mean) - it isn't. For RB
    picks 1-15 (2010-2025, n=12) mean and median are essentially identical
    (13.54 vs 13.60 ppg, skew -0.20, actually slightly LEFT-skewed) - the
    point estimate is already a fair summary of the typical outcome, not
    one a few outliers are dragging up. Also tested whether a competing
    established teammate on the roster (comp_max, a recency-weighted
    "who's the strongest returning competitor" signal) should scale the
    point estimate down: real and significant on pure opportunity share
    (r=-0.155, p=0.011) but adds ~nothing once you already know draft pick
    when tested on the actual predicted quantity, ppg (R² 0.392 -> 0.393,
    noise-level) - pick number already implicitly captures most of what
    roster crowding would tell you, so this was NOT shipped as a
    ppg_pred adjustment.

    Given both direct discount mechanisms came back unsupported, this
    exposes the real spread as CONTEXT instead: a low/high band a human
    can weigh against their own risk tolerance, rather than the model
    silently shrinking the number for everyone. Genuinely gappy real-world
    situational information this project doesn't have data for yet
    (offensive line quality, expected game script, beat-reporter camp
    intel) is exactly the kind of thing that SHOULD inform a call within
    this range - it just can't be systematically modeled from what's
    available here.
    """
    table = rookie_table.assign(round_bucket=_round_bucket(rookie_table["round"]))
    ranges = (
        table.groupby(["position", "round_bucket"])["ppg"]
        .quantile([0.1, 0.9])
        .unstack()
        .rename(columns={0.1: "ppg_outcome_low", 0.9: "ppg_outcome_high"})
        .reset_index()
    )
    return ranges


def add_rookie_outcome_range(rookies: pd.DataFrame, outcome_range: pd.DataFrame) -> pd.DataFrame:
    """Attach ppg_outcome_low/high (see compute_rookie_outcome_range) to a
    rookie board by position + draft round.
    """
    rookies = rookies.assign(round_bucket=_round_bucket(rookies["round"]))
    rookies = rookies.merge(outcome_range, on=["position", "round_bucket"], how="left")
    return rookies.drop(columns="round_bucket")


def compute_walk_forward_residuals(
    training_table: pd.DataFrame, start_season: int = 2018, end_season: int = 2026
) -> pd.DataFrame:
    """Real historical (ppg_resid, games_resid) pairs for the VETERAN model:
    train on everything before each test season, predict that season, and
    keep how wrong the prediction actually was (actual - predicted) - the
    same walk-forward mechanics `backtest()` in build_draft_rankings.py
    already uses to report Spearman/hit-rate, just keeping the raw errors
    instead of summarizing them.

    This is the raw material for simulate_season_outcomes: instead of
    trusting a single point estimate, resample from what prediction errors
    have REALLY looked like, by position, to build a realistic distribution
    of possible outcomes around today's prediction.

    ppg_resid and games_resid are kept as PAIRED draws (same player-season,
    same row) rather than sampled independently in simulate_season_outcomes -
    a season that fell short on games (e.g. a real injury) often also has a
    correlated rate effect, and drawing the two independently would invent
    unrealistic combinations (e.g. a near-zero games_est stacked with a
    strongly positive rate surprise) that never actually happen together.

    Reflects BASE-MODEL variance only - not the additional board-time
    corrections (role-security discount, role-upgrade boosts, QB backup
    games_est, team opportunity cap, QB starter floor) applied afterward in
    build_draft_rankings.py, which are bias fixes to the mean, not
    variance estimates. simulate_season_outcomes applies this same
    positional variance around the FINAL, corrected point estimate - a
    reasonable MVP simplification, but it means a player in one of those
    special-case cohorts (e.g. a role-upgrade QB like Malik Willis) likely
    has WIDER true uncertainty than a normal established player at the same
    position, which this does not yet capture. Worth revisiting if the
    simulation output is used heavily for exactly those edge cases.
    """
    results = []
    for test_season in range(start_season, end_season):
        train = training_table[training_table["season"] < test_season]
        test = training_table[training_table["season"] == test_season].dropna(subset=["wavg_ppg"]).copy()
        if train.empty or test.empty:
            continue
        models = fit_vet_models_by_position(train)
        test["ppg_pred"] = predict_vet_ppg(models, test)
        durability_models = fit_durability_models_by_position(train)
        test["games_est"] = predict_durability(durability_models, test)
        test["ppg_resid"] = test["ppg"] - test["ppg_pred"]
        test["games_resid"] = test["games_played"] - test["games_est"]
        results.append(test[["player_id", "season", "position", "games_est", "ppg_resid", "games_resid"]])
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame(
        columns=["player_id", "season", "position", "games_est", "ppg_resid", "games_resid"]
    )


def compute_rookie_walk_forward_residuals(
    rookie_table: pd.DataFrame, ecr_history: pd.DataFrame, start_season: int = 2018, end_season: int = 2026
) -> pd.DataFrame:
    """Same idea as compute_walk_forward_residuals, but for the ROOKIE curve
    (fit_rookie_curve) instead of the veteran Ridge model - a true rookie
    has no NFL track record to anchor a prediction on, so it's a much
    noisier, higher-variance guess than a veteran's own trailing history,
    and using veteran residual variance for rookies in simulate_season_
    outcomes would understate that. Walk-forward: fit the pick->production
    curve (pick + preseason_ecr_log for RB/WR/TE, see fit_rookie_curve) on
    draft classes before each test season, apply it to that season's real
    class, and keep the real (actual - predicted) errors.
    """
    # fit_rookie_curve does its own preseason_ecr_log merge internally (for
    # whatever `train` slice it's given each fold) - only `test` needs one
    # computed here, and separately, to avoid a duplicate-column collision
    # from merging the same market_rank table twice onto the same rows.
    rookie_table_named = _with_display_name_fallback(rookie_table)
    market_rank = compute_preseason_market_rank(ecr_history, rookie_table_named)

    results = []
    for test_season in range(start_season, end_season):
        train = rookie_table[rookie_table["season"] < test_season]
        test = rookie_table[rookie_table["season"] == test_season].copy()
        if train.empty or test.empty:
            continue
        test = test.merge(market_rank, on=["player_id", "season"], how="left")
        curve = fit_rookie_curve(train, ecr_history)
        test = test.merge(curve, on="position", how="left").dropna(subset=["ppg_pick_coef"])
        if test.empty:
            continue
        log_pick = np.log(test["pick"].to_numpy(dtype=float))
        ecr_value = test["preseason_ecr_log"].fillna(test["ecr_impute_value"])
        ppg_pred = (
            test["ppg_intercept"] + test["ppg_pick_coef"] * log_pick + test["ppg_ecr_coef"] * ecr_value
        ).clip(lower=0)
        raw_games = test["games_intercept"] + test["games_slope"] * log_pick
        ceiling = test["position"].map(ROOKIE_GAMES_CEILING).fillna(17)
        games_pred = raw_games.clip(lower=0).combine(ceiling, min)
        test["ppg_resid"] = test["ppg"] - ppg_pred
        test["games_resid"] = test["games_played"] - games_pred
        test["games_est"] = games_pred
        results.append(test[["player_id", "season", "position", "games_est", "ppg_resid", "games_resid"]])
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame(
        columns=["player_id", "season", "position", "games_est", "ppg_resid", "games_resid"]
    )


GAMES_EST_BUCKETS = [0, 8, 13, 15, 17.01]
"""Bucket boundaries for conditioning a simulated games_resid draw on the
target player's OWN games_est level, not just position - see
_draw_simulated_totals's docstring for why this matters.
"""


def _draw_simulated_totals(
    sub_board: pd.DataFrame,
    vet_residuals: pd.DataFrame,
    rookie_residuals: pd.DataFrame,
    n_sims: int,
    seed: int,
    max_games: int = 17,
) -> tuple[np.ndarray, np.ndarray]:
    """Shared low-level Monte Carlo draw, used by both simulate_season_
    outcomes (phase 1 - every player on the board) and
    simulate_roster_outcomes (phase 2 - a specific drafted roster).

    For each row of `sub_board`, draws n_sims (ppg_resid, games_resid) PAIRS
    (same historical player-season, not sampled independently - see
    compute_walk_forward_residuals) from the real historical error
    distribution for players at the SAME position AND a similar games_est
    LEVEL (GAMES_EST_BUCKETS), using vet_residuals for established players
    and rookie_residuals for `is_rookie` rows. Adds each draw to the row's
    own final ppg_pred/games_est, clips to realistic bounds (ppg >= 0, games
    in [0, max_games]), and returns the resulting (n_players, n_sims) array
    of simulated season totals, in the same row order as `sub_board`.

    BUG FOUND AND FIXED while building phase 2 (roster simulation), 2026-
    08-28: the first version pooled residuals by position only, ignoring
    what the historical row's OWN games_est had been. Real games_played is
    hard-bounded at [0, 17], so a historical row with a high games_est
    (e.g. 16) has much less room to be UNDER-estimated (games_resid > 0,
    clipped near the ceiling) than to be OVER-estimated (games_resid < 0,
    plenty of room down to 0) - real, correct asymmetry for that specific
    row. But applying that SAME pooled (asymmetric-at-the-high-end)
    residual distribution to every player regardless of their own
    games_est, then re-clipping again at 17, silently punished exactly the
    players whose own games_est was ALREADY high (a real bell-cow, e.g.
    Jahmyr Gibbs at 16.6) - re-clipping a second time truncates the upside
    they didn't actually need much of anyway, while the low-games_est
    residuals in the same pool get applied unclipped, dragging the
    simulated MEAN below the calibrated point estimate. Caught via phase 2:
    summing 10 stud-heavy roster players' simulated totals landed ~9% below
    the naive sum of their own total_points_pred - a discrepancy that
    should not exist if games_est is genuinely the calibrated MEAN (it is -
    see estimate_games_played's own walk-forward validation). Quantified
    directly: pooling-only games_resid produced a mean gap of -18.4 points
    (-15.5%) for the games_est 15-16 bucket and +5.6 points (+326%, small
    base) for the 5-10 bucket - a real, systematic, opposite-direction bias
    at both ends, not noise. Fixed by bucketing the residual pool by the
    historical row's OWN games_est (GAMES_EST_BUCKETS) before drawing, so a
    16.6-games_est target player draws from historical rows that ALSO had
    a similarly high games_est - the correct asymmetry (real, deserved) is
    preserved without cross-contaminating from low-games_est rows whose
    resampled residuals don't reflect the same real ceiling proximity.

    Returns (total_draws, games_draws) - both (n_players, n_sims) arrays.
    games_draws is exposed separately (not just folded into total_draws) so
    callers can report real per-player probabilities like "how often does
    this player actually play a full season" (see sim_full_season_prob in
    simulate_season_outcomes) - a genuinely different question from the
    total-points percentiles, prompted 2026-08-28 by a direct challenge to
    the mean-based games_est: is 17 games actually the modal/majority
    outcome for a healthy player, or just assumed to be? Backtested
    directly (not assumed): even among players who were THEMSELVES
    perfectly healthy the prior season (prev_games_played==17), only
    25-31% repeat a full 17-game season the following year (45-50% hit
    16+), across all four positions - so 17 is not a hidden majority
    outcome the mean is obscuring; the real distribution is genuinely
    spread out even in the best-case cohort, and games_est being an
    average below 17 is a fair summary of it, not an artifact.
    """
    rng = np.random.default_rng(seed)
    ppg_pred = sub_board["ppg_pred"].to_numpy()
    games_est = sub_board["games_est"].to_numpy()
    is_rookie = sub_board["is_rookie"].fillna(0).to_numpy().astype(bool)
    positions = sub_board["position"].to_numpy()
    games_bucket = pd.cut(sub_board["games_est"], GAMES_EST_BUCKETS)
    n_players = len(sub_board)
    total_draws = np.zeros((n_players, n_sims))
    games_draws_out = np.zeros((n_players, n_sims))

    vet_residuals = vet_residuals.assign(_bucket=pd.cut(vet_residuals["games_est"], GAMES_EST_BUCKETS))
    rookie_residuals = rookie_residuals.assign(_bucket=pd.cut(rookie_residuals["games_est"], GAMES_EST_BUCKETS))

    for position in pd.unique(positions):
        for bucket in games_bucket.cat.categories:
            row_mask = (positions == position) & (games_bucket == bucket).to_numpy()
            if not row_mask.any():
                continue
            vet_pool = vet_residuals[(vet_residuals["position"] == position) & (vet_residuals["_bucket"] == bucket)]
            rookie_pool = rookie_residuals[
                (rookie_residuals["position"] == position) & (rookie_residuals["_bucket"] == bucket)
            ]
            # Fall back to the whole position (ignoring the games_est bucket)
            # if a specific (position, bucket) cell is too sparse to trust -
            # still far better than the pre-fix pooled-across-everything
            # behavior, since it only falls back for the rare thin cell.
            if len(vet_pool) < 20:
                vet_pool = vet_residuals[vet_residuals["position"] == position]
            if len(rookie_pool) < 20:
                rookie_pool = rookie_residuals[rookie_residuals["position"] == position]

            for role_mask, primary_pool, fallback_pool in (
                (row_mask & is_rookie, rookie_pool, vet_pool),
                (row_mask & ~is_rookie, vet_pool, rookie_pool),
            ):
                if not role_mask.any():
                    continue
                use_pool = primary_pool if not primary_pool.empty else fallback_pool
                idx = rng.integers(0, len(use_pool), size=(role_mask.sum(), n_sims))
                ppg_draws = np.clip(ppg_pred[role_mask][:, None] + use_pool["ppg_resid"].to_numpy()[idx], 0, None)
                games_draws = np.clip(
                    np.round(games_est[role_mask][:, None] + use_pool["games_resid"].to_numpy()[idx]), 0, max_games
                )
                total_draws[role_mask] = ppg_draws * games_draws
                games_draws_out[role_mask] = games_draws
    return total_draws, games_draws_out


def simulate_season_outcomes(
    board: pd.DataFrame,
    vet_residuals: pd.DataFrame,
    rookie_residuals: pd.DataFrame,
    n_sims: int = 10000,
    seed: int = 42,
    max_games: int = 17,
) -> pd.DataFrame:
    """Monte Carlo season-outcome simulation for every player on the final
    board (not just rookies, which already had a static p10/p90 lookup via
    compute_rookie_outcome_range - this gives the whole board a real
    simulated distribution, not just two percentile numbers).

    Reports the simulated distribution as percentiles (p10/p25/median/p75/
    p90 of total points) plus two derived, decision-relevant probabilities:
    - sim_bust_prob: P(simulated total < this position's replacement level)
      - "how often does this pick fail to outscore what's on the wire."
    - sim_boom_prob: P(simulated total >= this position's own current top-10
      average total_points_pred) - a dynamic, self-consistent "elite tier"
      bar (recomputed from the board itself each run, not a hardcoded
      number), answering "how often does this pick have a top-10-at-position
      caliber season" - directly useful for the "draft for upside" framing
      this project has repeatedly validated over discounting for volatility
      (see the rejected risk-adjusted-VBD research). Widened from top-5 to
      top-10 (2026-09-04, user request) - top-5 made "boom" too rare a bar
      to be a useful decision signal outside true elite-tier players.
    - sim_full_season_prob: P(simulated games_played >= 16) - "how often
      does this player actually play a (near-)full season," added
      2026-08-28 in direct response to a challenge that games_est (a mean)
      might be under-representing how many players just play all 17. Real
      answer, backtested rather than assumed: even among players who were
      THEMSELVES perfectly healthy the prior season, only 45-50% repeat
      16+ games the following year - so this number is usually well below
      50% for most players, correctly reflecting genuine, backtest-
      confirmed spread in the distribution, not an artifact of the mean.
    """
    total_draws, games_draws = _draw_simulated_totals(board, vet_residuals, rookie_residuals, n_sims, seed, max_games)
    replacement_by_pos = board.groupby("position")["replacement_points"].first()
    boom_by_pos = board.groupby("position")["total_points_pred"].apply(lambda s: s.nlargest(10).mean())
    replacement_pts = board["position"].map(replacement_by_pos).fillna(0.0).to_numpy()[:, None]
    boom_pts = board["position"].map(boom_by_pos).fillna(np.inf).to_numpy()[:, None]

    return pd.DataFrame(
        {
            "player_id": board["player_id"].to_numpy(),
            "sim_p10": np.percentile(total_draws, 10, axis=1),
            "sim_p25": np.percentile(total_draws, 25, axis=1),
            "sim_median": np.percentile(total_draws, 50, axis=1),
            "sim_p75": np.percentile(total_draws, 75, axis=1),
            "sim_p90": np.percentile(total_draws, 90, axis=1),
            "sim_bust_prob": (total_draws < replacement_pts).mean(axis=1),
            "sim_boom_prob": (total_draws >= boom_pts).mean(axis=1),
            "sim_full_season_prob": (games_draws >= 16).mean(axis=1),
        }
    )


RB_TEAMMATE_COUPLING_SLOPE = -0.0751
"""Real, walk-forward-validated (2018-2025) same-team RB opportunity-sharing
effect: `ppg_resid ~ slope * (sum of same-team RB teammates' games_resid)`,
fit via OLS on this project's own real walk-forward residuals. Confirmed
real and reproducible - significant in BOTH a calibration (2018-2021,
p=0.040) and validation (2022-2025, p=0.00011) half, and the effect didn't
fade out of sample (it got stronger: slope -0.051 -> -0.096). Direction
matches real football logic: when a teammate plays MORE games than the
model expected (positive games_resid for them), MY own rate comes in LOWER
than expected, and vice versa when a teammate misses unexpected time -
touches/targets are a shared, roughly zero-sum pool within a backfield.

NOT shipped as a point-estimate correction, deliberately - the exact
MAGNITUDE doesn't transfer precisely: applying the calibration-period slope
to the validation period did not reduce ppg_resid MAE (2.4645 -> 2.4667,
flat/slightly worse), meaning the effect is real in sign but too noisy in
size to sharpen any single player's point estimate. Used ONLY here, in the
roster-level Monte Carlo simulation, where the goal is a more REALISTIC
JOINT distribution across a roster's own same-team RBs (do their outcomes
correctly show real anti-correlation, not treated as independent) rather
than a sharper individual prediction - a genuinely different bar than point
accuracy, and one this real, reproducible-in-direction effect does clear.
Uses the full 2018-2025 pooled fit (not shrunk further) since this isn't
promising point-estimate precision. Checked RB/WR/TE for this same pattern
before choosing RB: WR showed a much weaker effect (r=-0.025 vs RB's -0.08)
and TE showed no real signal (p=0.19) - RB only, matching where the real,
validated signal actually is. See CLAUDE.md 2026-09-04 for the full test.
"""


def _apply_rb_teammate_coupling(roster_board: pd.DataFrame, total_draws: np.ndarray, games_draws: np.ndarray) -> np.ndarray:
    """Couples same-team RB teammates' simulated draws (see
    RB_TEAMMATE_COUPLING_SLOPE) - within EACH simulated universe, a
    teammate's own games_resid draw (how far above/below their games_est
    they played in that universe) shifts a player's simulated ppg in the
    opposite direction, before re-multiplying by that player's own
    (unchanged) games draw. Only touches RB rows that have a real RB
    teammate elsewhere in `roster_board` (same `team`) - every other row,
    including RBs with no roster teammate, passes through unchanged.
    """
    if "team" not in roster_board.columns:
        return total_draws
    positions = roster_board["position"].to_numpy()
    teams = roster_board["team"].to_numpy()
    games_est = roster_board["games_est"].to_numpy()
    rb_mask = positions == "RB"
    if rb_mask.sum() < 2:
        return total_draws

    adjusted = total_draws.copy()
    games_resid = games_draws - games_est[:, None]
    for team in pd.unique(teams[rb_mask]):
        if pd.isna(team):
            continue
        idxs = np.where(rb_mask & (teams == team))[0]
        if len(idxs) < 2:
            continue
        team_games_resid_sum = games_resid[idxs].sum(axis=0)
        for i in idxs:
            teammate_resid_sum = team_games_resid_sum - games_resid[i]
            ppg_draws_i = np.divide(
                adjusted[i], games_draws[i], out=np.zeros_like(adjusted[i]), where=games_draws[i] > 0
            )
            adjusted_ppg_i = np.clip(ppg_draws_i + RB_TEAMMATE_COUPLING_SLOPE * teammate_resid_sum, 0, None)
            adjusted[i] = adjusted_ppg_i * games_draws[i]
    return adjusted


def simulate_roster_outcomes(
    roster_board: pd.DataFrame,
    vet_residuals: pd.DataFrame,
    rookie_residuals: pd.DataFrame,
    n_sims: int = 10000,
    seed: int = 42,
    max_games: int = 17,
) -> dict:
    """Monte Carlo simulation for a full drafted fantasy ROSTER's season-
    total outcome distribution - phase 2 of this project's simulation work
    (see simulate_season_outcomes for phase 1, per-player).

    The real value over just reading each player's own phase-1 percentiles
    off the board: this SUMS each simulation draw ACROSS the roster (same
    simulated universe, same draw index) rather than combining separately-
    computed per-player percentiles, which would be statistically wrong -
    P10 + P10 is not the P10 of a sum. This answers "how does MY team's
    total season output vary," not just "how does each player individually
    vary."

    Models ONE piece of real cross-player correlation (2026-09-04, phase 3 -
    scoped in CLAUDE.md): same-team RB teammates' outcomes are coupled via
    RB_TEAMMATE_COUPLING_SLOPE, so owning two RBs from the same real NFL
    backfield in this roster now correctly shows some real anti-correlation
    (one's bad-health draw partially offsetting into the other's opportunity
    gain) rather than being treated as fully independent. A QB dragging his
    own pass-catchers down/up together was tested too and found real but too
    weak (Pearson r=0.067, not significant) to build - not modeled. Every
    other cross-player relationship (a non-RB injury opening a teammate's
    workload, etc.) is still treated as independent - this remains a
    reasonable FLOOR on team-level uncertainty outside the RB case, not the
    final word on every possible correlation.

    `roster_board` is the subset of the full board for exactly the drafted
    roster (needs player_display_name/position/team/ppg_pred/games_est/
    is_rookie, same as simulate_season_outcomes plus `team` for the RB
    coupling above).

    Returns a dict:
    - `team_totals`: the raw (n_sims,) array of simulated team season
      totals, for further analysis or plotting.
    - `summary`: team-level percentiles (p10/p25/median/p75/p90/mean).
    - `player_detail`: each player's own simulated contribution (mean/p10/
      median/p90), so a user can see which roster spots are driving the
      team's own variance, not just the aggregate number.
    """
    total_draws, games_draws = _draw_simulated_totals(roster_board, vet_residuals, rookie_residuals, n_sims, seed, max_games)
    total_draws = _apply_rb_teammate_coupling(roster_board, total_draws, games_draws)
    team_totals = total_draws.sum(axis=0)

    player_detail = pd.DataFrame(
        {
            "player_display_name": roster_board["player_display_name"].to_numpy(),
            "position": roster_board["position"].to_numpy(),
            "sim_mean": total_draws.mean(axis=1),
            "sim_p10": np.percentile(total_draws, 10, axis=1),
            "sim_median": np.percentile(total_draws, 50, axis=1),
            "sim_p90": np.percentile(total_draws, 90, axis=1),
        }
    ).sort_values("sim_mean", ascending=False)

    summary = {
        "n_players": len(roster_board),
        "team_mean": float(team_totals.mean()),
        "team_p10": float(np.percentile(team_totals, 10)),
        "team_p25": float(np.percentile(team_totals, 25)),
        "team_median": float(np.percentile(team_totals, 50)),
        "team_p75": float(np.percentile(team_totals, 75)),
        "team_p90": float(np.percentile(team_totals, 90)),
    }
    return {"team_totals": team_totals, "summary": summary, "player_detail": player_detail}


# Sleeper and nflverse otherwise agree on team codes, but use different
# abbreviations for these two teams - normalize to nflverse's convention
# (used everywhere else in this pipeline) before comparing/using Sleeper's
# team field, or every Cardinals/Rams player falsely shows up as a "mismatch".
SLEEPER_TEAM_CODE_FIXES = {"LAR": "LA", "OAK": "LV"}


def fill_missing_sleeper_ids(sleeper_players: pd.DataFrame, board: pd.DataFrame) -> pd.DataFrame:
    """Give Sleeper players with no gsis_id the ID of the matching board player.

    Sleeper leaves gsis_id blank for most rostered players (692 of 854 QB/RB/WR/TE
    on 2026-12-22), so their injury status was silently dropped. A match needs the
    same name, position AND team, and must be unique on both sides. A player who
    just changed teams can therefore stay unmatched, which is safer than giving
    him someone else's injury.
    """
    key = ["_name", "position", "_team"]
    known_ids = set(sleeper_players["gsis_id"].dropna())
    candidates = board.dropna(subset=["player_id", "team"])
    candidates = candidates[~candidates["player_id"].isin(known_ids)]
    candidates = candidates.assign(_name=candidates["player_display_name"].map(_normalize_name), _team=candidates["team"])
    candidates = candidates.drop_duplicates(key, keep=False).set_index(key)["player_id"]

    missing = sleeper_players[sleeper_players["gsis_id"].isna() & sleeper_players["team"].notna()]
    missing = missing.assign(
        _name=missing["full_name"].map(_normalize_name), _team=missing["team"].replace(SLEEPER_TEAM_CODE_FIXES)
    ).drop_duplicates(key, keep=False)
    found = pd.Series(
        candidates.reindex(pd.MultiIndex.from_frame(missing[key])).to_numpy(), index=missing.index, dtype=object
    ).dropna()
    sleeper_players = sleeper_players.copy()
    sleeper_players.loc[found.index, "gsis_id"] = found
    return sleeper_players


def apply_current_team_from_sleeper(board: pd.DataFrame, sleeper_players: pd.DataFrame) -> pd.DataFrame:
    """Override each player's team with Sleeper's, when available, and add
    current injury/depth-chart context from the same source.

    nflverse's roster snapshot (used everywhere else in this pipeline for
    historical team-by-season lookups) is a periodic pull and can lag real
    transactions by days to weeks. Sleeper is a live fantasy platform that
    needs to stay current for its own users, so it tends to reflect very
    recent moves faster - confirmed empirically: as of 2026-08-09, nflverse's
    roster pull still showed Stefon Diggs on NE (released back in March 2026)
    while Sleeper already had his correct signing with WAS from the prior
    week. `team` here is kept as the SLEEPER-preferred value used everywhere
    downstream; the original nflverse-derived value is kept as `team_nflverse`
    and `team_mismatch` flags any disagreement, so a mismatch is visible
    rather than silently overwritten.
    """
    sleeper = (
        fill_missing_sleeper_ids(sleeper_players, board)
        .dropna(subset=["gsis_id"])
        .drop_duplicates(subset="gsis_id")
        # Sleeper's own "player_id" column is THEIR internal numeric ID, not
        # gsis_id - drop it first so renaming gsis_id -> player_id below
        # doesn't collide and produce two same-named columns.
        .drop(columns="player_id")
        .rename(
            columns={
                "gsis_id": "player_id",
                "team": "sleeper_team",
                "injury_status": "current_injury_status",
                "injury_body_part": "current_injury_body_part",
                "depth_chart_order": "sleeper_depth_chart_order",
            }
        )
    )
    sleeper["sleeper_team"] = sleeper["sleeper_team"].replace(SLEEPER_TEAM_CODE_FIXES)
    keep = [
        "player_id",
        "sleeper_team",
        "current_injury_status",
        "current_injury_body_part",
        "sleeper_depth_chart_order",
    ]
    board = board.rename(columns={"team": "team_nflverse"}).merge(sleeper[keep], on="player_id", how="left")
    board["team"] = board["sleeper_team"].fillna(board["team_nflverse"])
    board["team_mismatch"] = (
        board["team_nflverse"].notna() & board["sleeper_team"].notna() & (board["team_nflverse"] != board["sleeper_team"])
    )
    return board


def apply_depth_chart_team_fallback(board: pd.DataFrame, depth_chart: pd.DataFrame) -> pd.DataFrame:
    """Fill any `team` still null after apply_current_team_from_sleeper from
    the live current-season depth chart, when it has one.

    Found 2026-08-29 while root-causing WHY 58 players end up with no
    resolvable team (see apply_unrostered_games_est) - checked whether that
    population was really all genuinely-unrostered players (verified several
    via web search: Nick Chubb retired, Hopkins/Lockett/Ekeler are real
    free agents - `team=NaN` is correct for all of them) or partly a data-
    freshness gap. It's both: 11 of the 58 DO have a team in
    current_depth_chart (a live, frequently-refreshed feed) despite being
    absent from both nflverse's rosters pull AND Sleeper's player list -
    e.g. Najee Harris, confirmed via web search to have signed a one-year
    deal with the Giants in August 2026, so recently that neither of the
    other two sources had caught up yet, but the depth chart already listed
    him at RB, pos_rank 3, team NYG. Depth chart's own `team` column already
    uses the same standard codes as everywhere else in this pipeline (ARI/
    LA/LAC/LV, not the AZ/GNB-style variants some other nflverse tables use)
    so no TEAM_CODE_FIXES-style normalization is needed here.

    Applied as a THIRD tier after nflverse (periodic) and Sleeper (live but
    still has real gaps) - the depth chart update cadence is the fastest of
    the three, catching very recent signings the other two haven't reflected
    yet. Deliberately only fills remaining nulls, never overrides an
    existing team - Sleeper stays authoritative when it has an answer, same
    precedence rule apply_current_team_from_sleeper already established for
    nflverse vs. Sleeper.
    """
    depth_team = (
        depth_chart[["gsis_id", "team"]]
        .dropna(subset=["gsis_id"])
        .drop_duplicates(subset="gsis_id")
        .rename(columns={"gsis_id": "player_id", "team": "depth_chart_team"})
    )
    board = board.merge(depth_team, on="player_id", how="left")
    board["team"] = board["team"].fillna(board["depth_chart_team"])
    return board.drop(columns=["depth_chart_team"])


UNROSTERED_GAMES_EST = {"injured": 4.27, "healthy": 5.68}
"""Direct-replacement games_est for a veteran with NO current team resolved
by either nflverse or Sleeper (`team` still null after
apply_current_team_from_sleeper) - split by whether their prev_games_played
was <8 ("injured" - a real recent injury plausibly explains why no team has
signed them yet) or >=8 ("healthy" - no obvious injury explanation, an even
stronger signal the market has passed on them). See
apply_unrostered_games_est's docstring for the full derivation.
"""


def apply_unrostered_games_est(board: pd.DataFrame) -> pd.DataFrame:
    """REPLACE games_est for any veteran with no current team resolved by
    either data source (`team` is null) - the durability model has no
    roster-status signal at all (DURABILITY_FEATURES is built entirely from
    trailing performance/health stats), so a player who is genuinely
    unrostered gets a games_est as if they were a normal veteran with that
    same trailing history, with no awareness that they don't currently have
    a job to show up for at all.

    Found 2026-08-28, investigating Tyreek Hill specifically (`team` null,
    games_est 7.31 from the GBM base model using his real 2025 history -
    prev_games_played=4, from a Week 4 dislocated knee/multi-ligament tear).
    Verified the real situation via web search before assuming anything:
    Miami actually released him (not just an unresolved data gap - he
    genuinely has no team), and as of the most recent reporting he still
    has "no power" in his leg with no set 2026 timeline - `team` being null
    is CORRECT here, not a bug. The real question was whether games_est
    should be lower given he currently has no job to report to at all, a
    signal the model has no way to see.

    Tested this directly and generally (58 players on the current board
    share this null-team situation, not just Hill) using the same
    contemporaneous-depth-chart methodology already validated elsewhere in
    this pipeline (role security discount, QB backup games_est) as a real
    historical proxy for "had no team at this point in the year": for
    2019-2024, checked whether a player being ABSENT from every team's real
    week-1/2 depth chart - despite having enough trailing history to get a
    real games_est from the base model - predicts a bias beyond what the
    model (which has no roster-status feature) already accounts for.

    Result: a real, large, and NOT position/injury-specific effect.
    Unrostered-with-recent-injury (prev_games_played<8, Hill's shape):
    mean games_resid -1.82 (p<0.0001, n=256) - real actual games played
    averaged only 4.27, not the ~7 the trailing-stats-only model gives.
    Unrostered-but-otherwise-healthy (prev_games_played>=8, e.g. an aging
    veteran cut with no obvious injury): mean games_resid -2.96 (p<0.0001,
    n=216) - actually a LARGER effect - real mean games played only 5.68,
    despite games_est built from a normal recent health record. Makes
    sense: a player who was healthy last year but is STILL unsigned has an
    even stronger "the market has moved on" signal than an injured one,
    since there's no obvious injury to explain the gap.

    Calibrated (2019-2021) and validated (2022-2024) separately for both
    buckets - both replicate cleanly out of sample (injured: 4.63 vs 3.96
    actual games; healthy: 5.65 vs 5.70 - both p<1e-7 in both halves). This
    is a REPLACEMENT (not an additive patch, matching the role-upgrade-
    durability precedent) because the player's own trailing stats are
    genuinely uninformative here - what actually matters is roster status,
    which DURABILITY_FEATURES has no way to see at all, the same
    "replace, don't patch a structurally uninformative base" reasoning
    already established for the role-upgrade durability fix.

    Applied to EVERY unrostered veteran (not just Hill), regardless of
    position - the underlying mechanism (no roster = no path to games,
    whatever the reason) isn't position-specific. Naturally a no-op for
    rookies (who always resolve to their real draft-team) and for any
    veteran who DOES have a team, so no new gate is needed beyond checking
    `team.isna()`.
    """
    board = board.copy()
    unrostered = board["team"].isna()
    bucket = np.where(board["prev_games_played"] < 8, UNROSTERED_GAMES_EST["injured"], UNROSTERED_GAMES_EST["healthy"])
    board.loc[unrostered, "games_est"] = bucket[unrostered]
    board["total_points_pred"] = board["ppg_pred"] * board["games_est"]
    return board


def evaluate_rankings(
    df: pd.DataFrame,
    actual_col: str = "total_points",
    pred_col: str = "total_points_pred",
    top_n: int = 24,
) -> pd.DataFrame:
    """Evaluate draft-ranking quality per position: Spearman rank correlation
    (are players in the right ORDER, which is what a draft actually needs -
    not point-level precision) and top-N hit rate (of our predicted top N at
    a position, how many actually finished top N that season).
    """
    rows = []
    for position, group in df.groupby("position"):
        group = group.dropna(subset=[actual_col, pred_col])
        if len(group) < 2:
            continue
        spearman = group[actual_col].corr(group[pred_col], method="spearman")

        n = min(top_n, len(group))
        actual_top = set(group.sort_values(actual_col, ascending=False).head(n)["player_id"])
        pred_top = set(group.sort_values(pred_col, ascending=False).head(n)["player_id"])
        hit_rate = len(actual_top & pred_top) / n

        rows.append(
            {"position": position, "spearman": spearman, f"top{top_n}_hit_rate": hit_rate, "n": len(group)}
        )
    return pd.DataFrame(rows)


TEAM_POSITION_CEILING = {"QB": 444.6, "RB": 570.3, "WR": 782.2, "TE": 460.9}
"""The highest total fantasy points any single team's players at a position
have EVER combined for in a season (2010-2025): QB 444.6 (2024 MIN), RB
570.3 (2024 DET), WR 782.2 (2016 GB), TE 460.9 (2011 NE). Superseded by
compute_team_position_ceiling as the default ceiling source (see its
docstring) - kept only as the fallback for a team/position with no pace
projection available (e.g. a relocated/expansion franchise with no play
volume history to project from).
"""

EFFICIENCY_CEILING_PERCENTILE = 0.95


def compute_efficiency_ceiling(season_stats: pd.DataFrame, rosters: pd.DataFrame, play_volume: pd.DataFrame) -> dict:
    """The 95th-percentile historical points-per-team-attempt at each
    position (2010-2025): how many fantasy points a team's players at a
    position combined for, per rush attempt (RB) or per pass attempt
    (QB/WR/TE) that team actually ran that season. A generous but bounded
    real efficiency rate - the 95th percentile of real team-seasons, not an
    unbounded "best case."
    """
    team_by_season = _team_by_season(rosters)
    ss = season_stats.merge(team_by_season, on=["player_id", "season"], how="inner")
    ss = ss.assign(total_points=ss["ppg"] * ss["games_played"])
    team_totals = ss.groupby(["team", "season", "position"])["total_points"].sum().reset_index()

    season_totals = (
        play_volume.groupby(["team", "season"])
        .agg(total_pass_plays=("pass_plays", "sum"), total_rush_plays=("rush_plays", "sum"))
        .reset_index()
    )
    merged = team_totals.merge(season_totals, on=["team", "season"], how="inner")
    merged["attempts"] = merged["total_rush_plays"].where(merged["position"] == "RB", merged["total_pass_plays"])
    merged["pts_per_attempt"] = merged["total_points"] / merged["attempts"]
    return merged.groupby("position")["pts_per_attempt"].quantile(EFFICIENCY_CEILING_PERCENTILE).to_dict()


def compute_team_position_ceiling(
    pace_pred: pd.DataFrame, efficiency_ceiling: dict, games: int = 17
) -> pd.DataFrame:
    """Team- and position-specific opportunity ceiling: a team's own
    projected attempt volume (from project_team_pace) times a generous but
    real, bounded per-attempt efficiency rate (compute_efficiency_ceiling) -
    replaces the flat TEAM_POSITION_CEILING (the same historical all-time
    max applied to every team regardless of how many plays they're actually
    projected to run) with one that scales with a team's own real pace and
    scheme.

    This is what actually "wires in" the plays-per-game model (step 1) to
    predictions: previously it was pure infrastructure, validated but
    unused. Concretely fixes the flat cap's biggest blind spot: Arizona is a
    pass-heavy team (65%+ pass rate) with comparatively little rushing
    volume, so its real RB ceiling (~420 points) is well BELOW the flat
    all-time-max (570) that applied equally to every team regardless of
    tendency - while a run-heavy team like Baltimore or a run-committed
    incoming-coach case like the Giants (see project_team_pace's HC-scheme
    docstring) gets a HIGHER ceiling than the flat constant, since they
    actually have the volume to support more combined RB production.
    """
    rows = []
    for _, row in pace_pred.iterrows():
        rush_attempts = row["plays_per_game_pred"] * (1 - row["pass_rate_pred"]) * games
        pass_attempts = row["plays_per_game_pred"] * row["pass_rate_pred"] * games
        rows.append(
            {
                "team": row["team"],
                "RB": rush_attempts * efficiency_ceiling["RB"],
                "QB": pass_attempts * efficiency_ceiling["QB"],
                "WR": pass_attempts * efficiency_ceiling["WR"],
                "TE": pass_attempts * efficiency_ceiling["TE"],
            }
        )
    return pd.DataFrame(rows).melt(id_vars="team", var_name="position", value_name="ceiling")


def compute_slot_track_starters(depth_chart: pd.DataFrame) -> pd.DataFrame:
    """For WR, flags each player who is the STARTER of their own depth-
    chart track (X/Z/slot - `pos_slot`), i.e. the lowest `pos_rank` among
    all players sharing that team+pos_slot - even when their OVERALL
    pos_rank (a flattened 1-7 enumeration across all three tracks, the
    field this pipeline uses as `depth_chart_rank`) looks like "3rd
    string." A team running real 3-WR personnel has THREE simultaneous
    starters, not one starter + two bench guys, and the flattened ladder
    can't tell those apart on its own - see apply_role_security_discount.

    Found 2026-09-04, investigating why Matthew Golden/Makai Lemon/De'Zhaun
    Stribling (real starters per contemporaneous news - Jordan Love named
    Golden the 2026 starting X receiver) all showed depth_chart_rank==3 and
    were getting the WR role-security discount as if bench. Checked league-
    wide: 32 players share this exact pos_rank==3/pos_slot==8 signature
    (one on almost every team), including established real starters (Cooper
    Kupp, Keenan Allen, Calvin Ridley, Jakobi Meyers, Jauan Jennings).

    Walk-forward VALIDATED before shipping, not just a plausible live-data
    anecdote (this project has reverted corrections that skipped this step
    before - the age x elite interaction, the QB streaming multiplier).
    nflverse's HISTORICAL depth chart uses a different, cruder schema (no
    pos_slot - see load_current_depth_chart) with `depth_team`, where
    MULTIPLE real players legitimately tie at depth_team==1 for a 3-WR
    set (confirmed: 212 real team-seasons 2018-2025 show a 3-way tie there,
    212 show a 2-way tie) - the historical analog of "starter of your own
    track" is simply "tied at the team's own minimum depth_team," since
    that schema doesn't separate WHICH track each tied player belongs to.
    Merged this against this project's own real walk-forward veteran-model
    residuals (compute_walk_forward_residuals, same real-outcomes standard
    as every other feature test here): a 3-way-tied WR starter shows
    essentially ZERO bias (mean resid -0.02 ppg, n=290, p=0.93) -
    statistically indistinguishable from a clean, uncontested WR1/WR2
    (+0.27 ppg, p=0.15, also not significant) - while genuine bench
    (depth_team >= 2) shows a real, highly significant overprediction bias
    (-0.50 ppg, n=449, p<0.0001). The direct tied-starter-vs-bench
    comparison is itself significant (mean diff +0.48 ppg, p=0.026) -
    real evidence these are two different populations, not an artifact of
    one live anecdote. RB/TE essentially never have 3 real co-starters at
    one position (n=1 and n=2 historical team-seasons respectively, too few
    to test) - this exemption is WR-only, matching where the real signal is.
    """
    wr = depth_chart[depth_chart["pos_abb"] == "WR"].copy()
    wr["is_slot_track_starter"] = wr.groupby(["team", "pos_slot"])["pos_rank"].transform("min") == wr["pos_rank"]
    return wr[["gsis_id", "is_slot_track_starter"]].dropna(subset=["gsis_id"]).rename(columns={"gsis_id": "player_id"})


ROLE_SECURITY_DEPTH_THRESHOLD = {"RB": 3, "WR": 3, "TE": 2, "QB": 2}
"""Current depth_chart_rank at or above which a player gets the role-
security discount (ROLE_SECURITY_DISCOUNT). See apply_role_security_discount's
docstring for QB's derivation (added 2026-08-28, after the original QB
"not needed" conclusion was retested and found wrong).
"""

ROLE_SECURITY_DISCOUNT = {"RB": 0.78, "WR": 0.78, "TE": 0.84, "QB": 0.71}


def apply_role_security_discount(board: pd.DataFrame) -> pd.DataFrame:
    """Discount ppg_pred/total_points_pred for players with no real role
    security, using CURRENT depth_chart_rank - already a live-updatable
    signal in this pipeline (sourced from load_current_depth_chart's live
    snapshot, re-pullable anytime), not a static external scrape, so this
    stays correct as real depth charts change during the season.

    Root problem (found 2026-08-27, via user pushback that the TE board
    still looked wrong after the TE_MARKET_REPLACEMENT_RANK fix): cross-
    checked our board against real-market sources (FantasyPros ECR/ADP,
    FantasyFootballCalculator's real mock drafts, FantasyCalc's real trade-
    value market) - all showed bench-tier TE/RB/WR getting real positive
    total_points_pred and mid-board ranks here despite the market treating
    many of them as nearly worthless. TE_MARKET_REPLACEMENT_RANK only
    shifts the WHOLE position's baseline - it can't target individual
    under-secure players, which is what this function does.

    IMPORTANT METHODOLOGY CORRECTION, kept here as a record of a real
    mistake caught before shipping: the first version of this function used
    thresholds/discount calibrated by matching FantasyCalc's real-market
    RANKING (confusion-matrix precision against their ~193-player valued
    universe) - which produced a much more aggressive discount (0.375) and
    an extra TE-only secondary gate for low-volume nominal starters (e.g.
    Tommy Tremble, Pat Freiermuth). That was chasing MARKET OPINION, not
    validated against REAL, REALIZED outcomes - and when actually tested
    against real outcomes it did not hold up:
    1. A `routes_run_pg * yprr` interaction feature correlates well with
       FantasyCalc's real ranking (Spearman 0.75-0.85 for TE/WR, notably
       better than our own model's own ranking) but added as an explicit
       Ridge feature and walk-forward tested (2018-2025) against ACTUAL
       next-season ppg, it changes accuracy by a rounding error (WR
       Spearman 0.7594->0.7596, TE 0.7334->0.7331) - matching the market's
       opinion better does NOT mean predicting real outcomes better. Not
       shipped.
    2. The TE low-volume-starter secondary gate came back NULL against real
       outcomes: TE1 starters with wavg_targets_pg < 3.0 (the Tremble/
       Freiermuth case) actually score ppg 1.14x their own model's
       prediction on average (i.e. UNDER-predicted, not over-predicted),
       statistically indistinguishable from higher-volume TE1 starters
       (1.08x, p=0.87). The real market's near-zero valuation of these
       specific players is not supported by how they actually perform.
       Not shipped - Freiermuth/Tremble remain a known, honest gap between
       our board and market sentiment, and the evidence says the MARKET is
       the one overreacting here, not our model.

    What DID hold up, tested the right way: CONTEMPORANEOUS (current/same-
    season, not lagged) depth_chart_rank against REAL walk-forward ppg
    residuals (2018-2025, using nfl.load_depth_charts' week-1/2 snapshot
    each season as the historical analog of "the preseason depth chart for
    the season being predicted"). This is a different, and better-founded,
    test than the EARLIER null result from this same session (depth-chart-
    rank vs. ppg residual, p=0.16-0.86) - that test used LAST season's
    depth chart to predict a bias in the NEXT season, which mostly
    duplicates information the trailing performance features already
    capture. THIS test uses the CURRENT season's own depth chart (known at
    prediction time, same treatment as contracts/coaching elsewhere in this
    pipeline) - a genuine role signal the trailing-stats-only model has no
    other way to see (a player promoted or buried on the CURRENT depth
    chart hasn't necessarily had that show up in last year's rate stats
    yet). Result: real, large, highly significant overprediction bias
    for backups at every position (RB p=5e-6, WR p=2e-6, TE p=1e-7).

    Thresholds and discount ratios both come directly from this real-
    outcomes test (mean actual ppg / mean model-predicted ppg for gated
    players, gate>=threshold, n=123-412 per position):
    - RB: depth_chart_rank>=3 (rank 2 alone wasn't a strong enough signal -
      ratio 0.937, barely biased; committee-share RB2s often keep real
      value) -> ratio 0.783
    - WR: depth_chart_rank>=3 -> ratio 0.779 (rank>=4 has too few real
      week-1/2 observations to validate at all - the position's bench
      stays too deep/inconsistently charted that far down to measure
      reliably, so this pipeline doesn't try to go deeper than rank 3)
    - TE: depth_chart_rank>=2 -> ratio 0.844
    - QB: depth_chart_rank>=2 -> ratio 0.71 (added 2026-08-28, see below -
      the ORIGINAL "not needed" conclusion here was wrong and has been
      corrected)

    QB ADDED 2026-08-28, investigating the LV Fernando Mendoza/Kirk Cousins
    situation: Mendoza (a rookie, depth_chart_rank==2, LV's real Week 1
    starter genuinely undecided per live reporting as of late August)
    projected at total_points_pred=253.78 via the rookie curve alone -
    nearly a full healthy-starter season - with nothing discounting him for
    not currently being QB1, while Cousins (the actual current
    depth_chart_rank==1) sat at 95.38. The original "no threshold - zero
    QB mismatches in FantasyPros top 200" conclusion predates essentially
    every QB-specific fix shipped since (role-upgrade boost, starter floor,
    durability redesign) and was a much weaker, indirect signal (aggregate
    rank alignment) than the CONTEMPORANEOUS walk-forward test actually
    used to derive RB/WR/TE's thresholds - worth directly re-testing with
    the same rigor rather than trusting a stale conclusion. Ran the exact
    same test (week-1/2 historical depth chart, 2018-2024 - 2025 uses a
    different live-only schema, see load_current_depth_chart - vs.
    walk-forward QB Ridge predictions): depth_chart_rank>=2 shows a real,
    large, highly significant overprediction bias (n=163, ratio 0.712,
    mean actual-minus-predicted -2.17 ppg, p<0.0001) - even larger/more
    significant than RB/WR/TE's own numbers, and unlike RB, rank==2 ALONE
    is already strongly significant here (n=138, ratio 0.707) with no need
    for a rank>=3-only gate - consistent with QB being a binary, no-
    committee-value position (a real backup QB essentially never plays
    meaningful snaps behind a healthy starter, unlike a committee RB2/WR2).
    depth_chart_rank==1 (real starters) shows ratio 1.08, matching the
    same slight-underprediction pattern already seen at RB1/WR1 - further
    confirming this is the same real phenomenon, not something special to
    QB. This one fix closes both this session's Mendoza investigation AND
    the previously-flagged-but-unfixed Will Levis (TEN) durability gap
    (2026-08-27 entry) - both were symptoms of the same missing QB gate.

    Applied BEFORE apply_team_opportunity_cap in the pipeline - discounting
    a gated backup's points first means they contribute less to their
    team's summed total, so the team cap (a separate, team-level check)
    isn't needlessly triggered by a player who's already been individually
    corrected.
    """
    board = board.copy()
    depth_threshold = board["position"].map(ROLE_SECURITY_DEPTH_THRESHOLD)
    discount = board["position"].map(ROLE_SECURITY_DISCOUNT)
    gated = (board["depth_chart_rank"] >= depth_threshold).fillna(False)

    # WR-only exemption for a real starter of their own depth-chart track
    # (X/Z/slot) whose OVERALL depth_chart_rank looks like "3rd string"
    # purely because it flattens 3 separate tracks into one ladder - see
    # compute_slot_track_starters for the walk-forward validation.
    if "is_slot_track_starter" in board.columns:
        exempt = board["is_slot_track_starter"].fillna(False) & (board["position"] == "WR")
        gated = gated & ~exempt

    board.loc[gated, "ppg_pred"] = board.loc[gated, "ppg_pred"] * discount[gated]
    board["total_points_pred"] = board["ppg_pred"] * board["games_est"]
    return board


QB_BACKUP_GAMES_EST_PICK_TIERS = [(32, 6.5), (64, 5.0), (100, 4.0)]
QB_BACKUP_GAMES_EST_UNDRAFTED = 3.0
"""Real games_played tier lookup for a CURRENT QB backup (depth_chart_rank
>= 2), by the player's own career draft pick number - see
apply_qb_backup_games_est's docstring. Ordered (upper_pick_bound, games)
pairs, checked in order; anyone drafted later than pick 100, or never
drafted at all, gets QB_BACKUP_GAMES_EST_UNDRAFTED.
"""


def apply_qb_backup_games_est(board: pd.DataFrame, draft_picks: pd.DataFrame) -> pd.DataFrame:
    """Replace games_est for a CURRENT QB backup (depth_chart_rank >= 2)
    with a real, empirically-derived value based on the player's own career
    draft pick - the games_est a backup QB arrives with (the rookie pick-
    curve for a rookie, or the standard veteran durability estimate for an
    established backup) has NOTHING to do with their current backup role,
    since neither path knows about depth_chart_rank at all.

    Found 2026-08-28, same investigation as apply_role_security_discount's
    QB addition: LV's Fernando Mendoza (2026 #1 overall pick,
    depth_chart_rank==2 behind Kirk Cousins, confirmed via real reporting to
    be working mostly with the second team) still ranked ABOVE Malik Willis
    (an actual current QB1) even after the ppg-rate discount above, because
    Mendoza's games_est (15.98, from the rookie curve, which only knows his
    draft pick - not that he's a backup) was left untouched - the ppg
    discount alone doesn't fix a QB whose real problem is durability
    (expected snaps), not rate.

    A QB backup is structurally different from a backup at any other
    position here: apply_role_security_discount deliberately leaves
    games_est alone for RB/WR/TE backups, because a bench RB/WR/TE still
    dresses and plays real (if limited) snaps almost every week - only their
    RATE is suppressed. An NFL team active-rosters exactly one primary
    backup QB who, unless the starter is hurt or benched, plays close to
    ZERO meaningful snaps all season - so a real QB backup's constraint is
    almost entirely about durability (how many games does the starter
    ahead of them actually miss), not rate.

    Verified this directly rather than assuming it: pulled REAL games_played
    (including true zero-game seasons - a left-join against season_stats,
    which only has rows for players with >=1 game, would otherwise
    survivorship-bias this UP) for every QB at a real, contemporaneous
    week-1/2 depth_chart_rank>=2 snapshot, 2018-2024 (n=317). Mean games
    played is 3.96, MEDIAN 3.0 - most backup QBs play almost nothing all
    season. Checked whether this is uniform or varies with something
    knowable at prediction time: draft pick number correlates meaningfully
    (r=-0.341, n=225 with a known pick) - a real, plausible signal, since a
    team is more likely to eventually turn to a highly-drafted backup than a
    journeyman. Bucketed by pick (matching standard round boundaries):
    picks 1-32 average 6.56 games (median 6.0), 33-64 average 4.95 (median
    4.0), 65-100 average 4.02 (median 4.0), 100+/undrafted average ~2.9-3.0
    (median 2.0-3.0) - real signal, not noise (a clean, monotonic decline
    across buckets). Checked one more candidate split (had_real_starter_
    season, i.e. a proven-but-demoted veteran backup) - real but modest
    (4.85 vs 3.78 games, n=54 vs 263) and much weaker than the pick-tier
    signal, so not added as a second dimension - keeping this to the one
    well-powered, clearly-monotonic signal rather than stacking a smaller
    effect onto a small subgroup (the same sparse-intersection trap this
    project has been burned by before - see add_age_curve_features).

    This is a REPLACEMENT, not a multiplicative discount (matching the
    "replace, don't patch" precedent from apply_role_upgrade_durability_
    boost's redesign) - the existing games_est for a backup carries no real
    information about their true situation (a rookie curve or veteran
    durability estimate answers "how good/durable is this player," not "how
    many snaps will the guy ahead of them leave on the table"), so patching
    it multiplicatively would still be anchored to a mostly-irrelevant base
    number.

    Uses each player's own career draft pick (any season, not just this
    draft class) - deliberately NOT limited to rookies. A veteran QB who was
    highly drafted years ago but is a backup again this year (e.g. after
    losing a job) draws on the same real signal, and restricting this to
    rookies only would arbitrarily ignore that population.

    Applied after apply_role_security_discount (so the ppg discount and this
    games replacement both land on the board), before compute_vbd.
    """
    board = board.copy()
    picks = (
        draft_picks.dropna(subset=["gsis_id"])
        .sort_values("season")
        .drop_duplicates(subset="gsis_id", keep="first")[["gsis_id", "pick"]]
        .rename(columns={"gsis_id": "player_id", "pick": "career_draft_pick"})
    )
    board = board.merge(picks, on="player_id", how="left")

    def games_for_pick(pick: float) -> float:
        if pd.isna(pick):
            return QB_BACKUP_GAMES_EST_UNDRAFTED
        for upper, games in QB_BACKUP_GAMES_EST_PICK_TIERS:
            if pick <= upper:
                return games
        return QB_BACKUP_GAMES_EST_UNDRAFTED

    is_backup = (board["position"] == "QB") & (board["depth_chart_rank"] >= 2)
    board.loc[is_backup, "games_est"] = board.loc[is_backup, "career_draft_pick"].apply(games_for_pick)
    board["total_points_pred"] = board["ppg_pred"] * board["games_est"]
    return board.drop(columns=["career_draft_pick"])


QB_ROLE_UPGRADE_MIN_GAMES = 8
QB_ROLE_UPGRADE_BOOST = 5.02


def apply_qb_role_upgrade_boost(board: pd.DataFrame) -> pd.DataFrame:
    """Boost ppg_pred/total_points_pred for a QB who is the CURRENT starter
    (depth_chart_rank == 1) despite a thin trailing track record
    (prev_games_played < QB_ROLE_UPGRADE_MIN_GAMES) - the complement of
    apply_role_security_discount, using the same live-updatable
    depth_chart_rank signal. Requires `had_real_starter_season` (see
    add_prior_starter_season_flag) already merged onto the board.

    Found 2026-08-27 investigating why Malik Willis (MIA's nominal 2026
    starter per the current depth chart, but a career backup with a thin,
    mostly-bad multi-year track record - 2/7/6/4 games played 2022-2025)
    ranked far below FantasyCalc's real trade-value market. The trailing-
    stats-only wavg_ features have no way to see that a player has just WON
    a starting job - a backup who takes over typically outperforms what
    their own limited-snap history alone would predict, since even a
    mediocre STARTING quarterback gets far more fantasy-relevant volume
    than a good backup ever does - QB is uniquely binary this way (RB/WR/TE
    roles are far more graduated/continuous, which is exactly why the same
    test came back null for those three positions).

    RECALIBRATED 2026-08-27, same day as the games_est redesign
    (apply_role_upgrade_durability_boost) - for the same reason. The
    original +3.45 constant was calibrated BEFORE add_prior_starter_season_
    flag existed, so it was fit on a cohort that still included players
    like Kyler Murray (an established starter with a full 2024 season, just
    hurt in 2025) mixed in with true never-started backups like Willis -
    the same conflation already found and fixed on the durability side.
    Re-derived on the correctly-narrowed cohort (excludes players with a
    real starter season - >=13 games - anywhere in their 3-year lookback):
    the bias is real and substantially BIGGER than the unrefined estimate,
    +6.63 ppg for a clean/no-recent-injury QB (p=0.002, n=12) - Murray-style
    cases, which need less correction, were diluting the original number.
    Calibrate(2018-2022)/validate(2023-2025): calibration mean +4.86,
    validation mean +5.32 (held up out-of-sample, validation p=0.061 -
    borderline given the now-smaller refined sample, but consistent in
    sign and magnitude, not shrinking toward zero). Final constant (5.02)
    is the full 2018-2025 pooled mean on the refined cohort.

    Unlike the durability side, did NOT split this by injury history
    (`had_real_injury`) - tested, and the split cohort's "had injury"
    sub-group (n=6) isn't independently significant (p=0.45) at a sample
    this small, so a single pooled constant is the honestly-supported
    choice here, not a forced split for consistency with the durability
    fix. Also confirmed unchanged from the original derivation: RB/WR/TE
    remain not significant for this pattern once refined the same way
    (WR p=0.46, TE p=0.15, both n<15) - still QB-only.

    This is exactly the kind of situation this pipeline needs to keep
    getting right automatically as real 2026 games are played: an in-
    season injury or benching that hands a backup the starting job should
    trigger this boost the next time depth charts/rosters are re-pulled,
    without needing another manual investigation.
    """
    board = board.copy()
    upgraded = (
        (board["position"] == "QB")
        & (board["depth_chart_rank"] == 1)
        & (board["prev_games_played"] < QB_ROLE_UPGRADE_MIN_GAMES)
        & (~board["had_real_starter_season"])
    ).fillna(False)

    board.loc[upgraded, "ppg_pred"] = board.loc[upgraded, "ppg_pred"] + QB_ROLE_UPGRADE_BOOST
    board["total_points_pred"] = board["ppg_pred"] * board["games_est"]
    return board


ROLE_UPGRADE_MIN_GAMES = 8

REAL_STARTER_SEASON_THRESHOLD = 13
"""A season with at least this many games played counts as real evidence
the player has actually held a starting-caliber role before - see
add_prior_starter_season_flag and apply_role_upgrade_durability_boost's
docstring for why this distinction matters.
"""

ROLE_UPGRADE_GAMES_EST_HEALTHY = {"QB": 11.00, "RB": 13.88, "WR": 12.00, "TE": 11.16}
ROLE_UPGRADE_GAMES_EST_INJURY_HISTORY = {"QB": 9.75, "RB": 13.06, "WR": 11.09, "TE": 9.36}


def add_recent_injury_history_flag(board: pd.DataFrame, injuries: pd.DataFrame, target_season: int) -> pd.DataFrame:
    """Add `had_real_injury`: did this player appear on the OFFICIAL injury
    report with a serious designation (Out, Doubtful, or IR) at any point in
    `target_season - 1` - i.e. the same season prev_games_played already
    looks back to. Deliberately excludes Questionable (a routine game-time
    tag, not evidence of a real injury) - see apply_role_upgrade_durability_
    boost's docstring for why this distinction matters for the role-upgrade
    correction specifically.
    """
    serious = injuries[injuries["report_status"].isin(["Out", "Doubtful", "IR"])].dropna(subset=["gsis_id"])
    had_injury = (
        serious[serious["season"] == target_season - 1]
        .drop_duplicates(subset="gsis_id")[["gsis_id"]]
        .rename(columns={"gsis_id": "player_id"})
    )
    had_injury["had_real_injury"] = True
    board = board.merge(had_injury, on="player_id", how="left")
    board["had_real_injury"] = board["had_real_injury"].fillna(False).astype(bool)
    return board


def add_prior_starter_season_flag(board: pd.DataFrame, season_stats: pd.DataFrame, target_season: int) -> pd.DataFrame:
    """Add `had_real_starter_season`: did this player have AT LEAST ONE
    season with >= REAL_STARTER_SEASON_THRESHOLD games played anywhere in
    the 3 seasons before `target_season` (the same lookback window used
    elsewhere in this pipeline, e.g. add_weighted_history_features).

    This is what separates two very different populations that a naive
    "prev_games_played < 8" filter alone conflates: a true backup who has
    never held a real starting role (e.g. Malik Willis: 2/7/6/4 games
    2022-2025, never above 7) versus an ESTABLISHED starter who just had
    one bad injury year (e.g. Kyler Murray: 11/8/17/5 - a real, full 17-
    game starter season as recently as 2 years before the thin one).
    Confirmed empirically why this split matters - see
    apply_role_upgrade_durability_boost's docstring.
    """
    recent = season_stats[season_stats["season"].between(target_season - 3, target_season - 1)]
    had_starter_season = (
        recent[recent["games_played"] >= REAL_STARTER_SEASON_THRESHOLD][["player_id"]]
        .drop_duplicates()
        .assign(had_real_starter_season=True)
    )
    board = board.merge(had_starter_season, on="player_id", how="left")
    board["had_real_starter_season"] = board["had_real_starter_season"].fillna(False).astype(bool)
    return board


TE_ELITE_USAGE_THRESHOLD = 0.125
"""75th-percentile wavg_target_share within TE, computed from the full
2010-2025 training history (not the live board's own distribution, to stay
leak-safe) - the "elite usage" gate for apply_te_elite_usage_durability_
boost."""

TE_ELITE_USAGE_RECENT_INJURY_GAMES_BOOST = 1.05
"""Additive games_est boost for TE only - see apply_te_elite_usage_
durability_boost's docstring for derivation and validation."""


def apply_te_elite_usage_durability_boost(board: pd.DataFrame) -> pd.DataFrame:
    """ADD a games_est boost for TE with elite target share
    (wavg_target_share >= TE_ELITE_USAGE_THRESHOLD) AND a recent short
    season (prev_games_played < 14) - a real, validated gap the GBM
    durability model's own usage-aware feature set (see DURABILITY_USAGE_
    FEATURE) only partially closes.

    Found 2026-08-29 investigating Brock Bowers, user-flagged as ranked
    "several rounds past when he's going" in real fantasy markets. Adding
    wavg_target_share to the GBM's own feature set (see DURABILITY_USAGE_
    POSITIONS) was a real, validated improvement, but checking the SAME
    elite-usage-plus-recent-injury cohort afterward found it only narrowed
    the systematic under-prediction (TE resid +1.79 -> +1.66 games), not
    closed it - the GBM, even with the richer feature set, isn't fully
    learning this specific interaction, plausibly because the cohort is
    small (n=72 pooled TE-seasons across 11 seasons, 2015-2025) relative to
    what a tree ensemble needs to isolate a clean interaction reliably.

    Tested as a LAYERED, board-time correction instead (the same pattern
    already established for role-transition fixes like apply_role_upgrade_
    durability_boost, applied on top of the GBM base prediction rather than
    folded into its training) - walk-forward calibrated (2015-2020) and
    validated (2021-2025) on the residual AFTER the usage-aware GBM's own
    prediction, to avoid double-counting: validation-period uncorrected
    mean residual +1.104 games (p=0.11, real but not yet significant alone)
    -> CORRECTED mean residual +0.091 games (p=0.89) after applying the
    calibration-period boost - lands almost exactly on zero out of sample,
    a clean validation.

    Tested the SAME cohort definition for RB too (paired with the same
    DURABILITY_USAGE_POSITIONS gate) and explicitly REJECTED it there:
    the calibration-period boost (-0.497, not even significant, p=0.38)
    doesn't match the sign validation actually needs, and applying it makes
    the validation-period residual WORSE, not better (+1.405 -> +1.902) -
    matches this session's established "don't blanket, check by position"
    rule. TE-only.

    Directly answers the user's standing worry about durability being
    over-punished: this is a narrow, evidenced correction to one specific,
    validated gap - NOT a broad "durability is too hard to predict, assume
    everyone plays" argument, which was tested and explicitly rejected
    earlier in this project (assuming every starter plays a full season is
    measurably worse than the model's own estimate, MAE 3.74 vs 2.94).

    Verified on Brock Bowers specifically: real 2025 PCL sprain + bone
    bruise (Week 1, missed ~5-6 games), reported "100 percent" recovered
    for 2026 training camp per multiple sources - exactly the "elite
    player, real injury, clean recovery" profile this correction targets.
    His wavg_target_share (0.244, 98.6th percentile among 2026 TEs) clears
    the elite-usage bar comfortably.
    """
    board = board.copy()
    gate = (
        (board["position"] == "TE")
        & (board["wavg_target_share"] >= TE_ELITE_USAGE_THRESHOLD)
        & (board["prev_games_played"] < 14)
    )
    board.loc[gate, "games_est"] = (board.loc[gate, "games_est"] + TE_ELITE_USAGE_RECENT_INJURY_GAMES_BOOST).clip(upper=17)
    board["total_points_pred"] = board["ppg_pred"] * board["games_est"]
    return board


RB_TEAM_CHANGE_STARTER_GAMES_BOOST = 1.22
"""Additive games_est boost for RB only - see apply_rb_team_change_starter_
durability_boost's docstring for derivation and validation."""


def apply_rb_team_change_starter_durability_boost(board: pd.DataFrame) -> pd.DataFrame:
    """ADD a games_est boost for RB who both changed teams AND are the
    CURRENT depth_chart_rank==1 starter at their new team, with a NORMAL
    (not thin) trailing games-played history (prev_games_played >=
    ROLE_UPGRADE_MIN_GAMES - the thin-history case is already handled by
    apply_role_upgrade_durability_boost, and this gate deliberately
    excludes it to avoid double-counting).

    Found 2026-08-31 investigating user-flagged real market gaps: Kenneth
    Walker III (RB, signed a record-setting free-agent deal to be KC's lead
    back after a weak incumbent backfield) and Jaylen Waddle (WR, stepping
    into a clearly larger role after Miami's offseason changes) both showed
    a large gap between this project's own rank and every external
    consensus source (Dataroma/Barrett/Hansen/CSI) - user's hypothesis:
    games_est has low confidence for a player with a fresh, real
    opportunity change a backward-looking trailing-stats model can't fully
    see. `team_changed` is already a durability feature (see
    DURABILITY_FEATURES), but it's a flat 0/1 that doesn't distinguish a
    lateral/smaller move from a clearly bigger one.

    Tested walk-forward (2018-2025, using the same contemporaneous week-1/2
    historical depth-chart methodology already validated elsewhere in this
    pipeline) whether landing a CONFIRMED starter role at a NEW team
    predicts extra real games_played beyond what the GBM already predicts,
    for RB and WR separately (matching this project's "don't blanket, check
    by position" rule) - RESULT DIFFERS BY POSITION:

    - RB: real, validated effect. Comparing team-changed RB starters against
      RB starters with no team change (isolating the MARGINAL team-change
      effect, not just "starters are under-predicted" - a real, separate,
      already-known and NOT yet corrected baseline bias of its own):
      team-changed starters (excluding the thin-history overlap population,
      n=45) show mean games_resid=+1.816 vs. no-change starters (n=226)
      mean=+0.597 (diff p=0.055 - borderline on significance alone, but the
      DECISIVE test is a real, out-of-sample accuracy improvement, not just
      a p-value: calibrating the marginal effect on 2018-2021 (+1.802) and
      testing on 2022-2025 cut held-out MAE from 3.152 to 2.757 - a genuine,
      substantial reduction, and a sweep of correction magnitudes on the
      SAME held-out data independently found its own MAE-minimizing shift
      at 1.75-2.00, essentially confirming the calibration-fit constant
      rather than the fix being an overfit artifact. Also checked and ruled
      out a contract/job-security confound: team-changed RB starters
      actually have LOWER average cap_percent (0.0107) than non-team-
      changed starters (0.0151) - if anything working AGAINST the
      hypothesis, so this isn't just "well-paid players play more."

    - WR: tested with the identical methodology, NOT shipped - the
      corresponding diff (team-changed WR starters vs. non-team-changed WR
      starters) was not significant (p=0.34) and its own calibrate/validate
      split shrank toward zero (marginal 0.369 -> 0.196), the classic shape
      of a noise-driven effect this project has learned to distrust (see
      the reverted return-from-absence exclusion). Jaylen Waddle's own real
      market gap is therefore NOT attributed to this specific mechanism -
      left open, matching this project's discipline against shipping a fix
      for a position the data doesn't support just because a same-shaped
      fix worked for a different position.

    Final constant (RB_TEAM_CHANGE_STARTER_GAMES_BOOST=1.22) is the full
    2018-2025 pooled marginal mean (team-changed starter mean minus
    no-change starter mean), matching this project's standard convention
    for a validated, out-of-sample-confirmed additive correction.

    Layered the same way as apply_te_elite_usage_durability_boost - on top
    of the GBM base prediction, using live-updatable depth_chart_rank/
    team_changed signals, so an in-season trade/depth-chart change updates
    this automatically on the next data pull.
    """
    board = board.copy()
    gate = (
        (board["position"] == "RB")
        & (board["team_changed"] == 1)
        & (board["depth_chart_rank"] == 1)
        & (board["prev_games_played"] >= ROLE_UPGRADE_MIN_GAMES)
    ).fillna(False)
    board.loc[gate, "games_est"] = (board.loc[gate, "games_est"] + RB_TEAM_CHANGE_STARTER_GAMES_BOOST).clip(upper=17)
    board["total_points_pred"] = board["ppg_pred"] * board["games_est"]
    return board


def apply_role_upgrade_durability_boost(board: pd.DataFrame, max_games: int = 17) -> pd.DataFrame:
    """REPLACE games_est for a CURRENT starter (depth_chart_rank == 1) with a
    thin trailing games-played history (prev_games_played <
    ROLE_UPGRADE_MIN_GAMES) with the empirical outcome for players in
    exactly this situation historically - the durability counterpart to
    apply_qb_role_upgrade_boost's rate fix, general across all four
    positions, not QB-only. Requires `had_real_injury` (see
    add_recent_injury_history_flag) already merged onto the board.

    Found 2026-08-27 investigating user feedback that games_est is being
    over-weighted for this kind of player: Malik Willis, MIA's current
    nominal starter, has a games_played history of 2/7/6/4 across 2022-2025
    - a thin backup-era usage pattern that isn't really an "injury" signal
    at all, it just reflects that he wasn't the guy before. `wavg_games_
    played` treats a backup's own history the same way it treats an
    injury-prone starter's, which is a real category error: a backup's low
    games_played mostly reflects ROLE (didn't get the chance to play), not
    AVAILABILITY (couldn't play) - and once a player is actually the
    CURRENT starter, their own pre-promotion history says very little about
    how many games they'll get.

    ADDITIVE-BOOST VERSION REPLACED WITH DIRECT REPLACEMENT (2026-08-27,
    same day - the first version of this fix, an additive +N games boost
    on top of the player's own wavg_games_played, wasn't good enough and
    the user correctly kept pushing). The real problem with an additive
    patch: it assumes every player in this cohort needs the SAME fixed
    delta added to THEIR OWN starting point, but their own starting point
    (wavg_games_played, built from backup-era usage) turns out to carry
    essentially ZERO predictive signal for this cohort at all - tested
    directly: correlation(prev_games_played, actual future games_played)
    within the role-upgrade cohort is r=0.057, p=0.67, statistically
    indistinguishable from zero. A player who played 1 game last season and
    a player who played 7 end up with statistically the same real outcome
    once they're both the CURRENT starter. That means anchoring the
    estimate on the player's own history at all - even patched with a
    boost - is the wrong shape of fix, not just a miscalibrated one:
    confirmed directly by comparing prediction error on a held-out
    validation set (2023-2025) - a FLAT REPLACEMENT using the calibration-
    set (2018-2022) empirical mean games_played for this cohort has MAE
    3.906, vs MAE 6.979 using each player's own wavg_games_played - the
    flat replacement is nearly TWICE as accurate. This mirrors exactly why
    rookies get a completely separate curve (fit_rookie_curve) instead of a
    patched version of the veteran wavg_-based approach: when a player's
    own trailing history isn't a real signal for the question being asked,
    patching it is structurally wrong regardless of the patch size.

    IMPORTANT, checked before generalizing this insight: this does NOT mean
    games_est is broadly over-discounting durability for the whole player
    population - the opposite framing was tested directly and rejected.
    For CURRENT STARTERS as a whole (not just the narrow role-upgrade
    cohort), the existing shipped model is already close to unbiased (mean
    resid -0.24 games, MAE 2.94) and clearly beats a naive "assume every
    starter plays a full season" baseline (mean resid -3.74, MAE 3.74 -
    real starters really do miss real games on average, even before
    considering any specific injury risk). Broadly shrinking or removing
    the durability discount for all players would make the model WORSE,
    not better - this fix is deliberately scoped to the one specific,
    validated population (role-upgrade, thin-history-is-uninformative
    starters) where the population-level logic breaks down, not applied
    globally.

    Split by injury history (added after Willis's case still looked wrong
    even with the pooled additive boost): user asked specifically whether
    the model was dinging Willis for injury risk he doesn't actually have -
    checked his real injury report (`data/raw/injuries.parquet`) directly:
    essentially clean, one minor late-2025 "Questionable - Shoulder" tag,
    nothing serious ever. Built `had_real_injury` (a serious Out/Doubtful/
    IR tag - not the routine Questionable tag) and computed the direct
    empirical replacement mean separately for "healthy scratch" vs "had a
    real injury" within the role-upgrade cohort (2018-2025, all seasons,
    since a direct empirical mean - unlike a fitted regression coefficient
    - doesn't need a separate calibrate/validate split to be trustworthy;
    checked anyway and both cuts were stable across a 2018-2022/2023-2025
    split, before the starter-season exclusion below was added). Real,
    position-specific differences: RB and TE show a meaningful healthy-vs-
    injury gap, QB and WR show little to none - kept the split anyway since
    it's real where it matters and harmless where it's small. See
    ROLE_UPGRADE_GAMES_EST_HEALTHY/INJURY_HISTORY for the final constants,
    refit after the exclusion described next.

    EXCLUDES players with a real recent starter season (`had_real_starter_
    season`, see add_prior_starter_season_flag) - caught as a real
    regression while verifying this fix on the board: Kyler Murray (prev_
    games_played=5, from a 2025 injury) ALSO satisfies "thin last season,
    current starter," but he is nothing like Willis - Murray had a full,
    healthy 17-game starter season as recently as 2024 (games history 11/8/
    17/5). Lumping him into the same "own history is uninformative"
    treatment as a true never-started backup would have thrown away real,
    relevant signal about him specifically - and it's exactly the
    population the base durability model (at the time, the QB-specific
    bounce-back correction inside estimate_games_played; since 2026-08-28,
    the GBM durability model - see fit_durability_models_by_position)
    exists to handle correctly. Verified directly: for players excluded
    this way (a real starter season somewhere in the 3-year lookback,
    thin most-recent one), their OWN wavg_games_played DOES correlate with
    their real outcome (r=0.198, p=0.059 - much stronger than the true
    role-upgrade cohort's r=0.057, p=0.67), and their mean actual games
    (12.14) tracks reasonably close to their own wavg_games_played (9.08,
    still somewhat underestimated at the time by the old linear formula).
    These players fall through to the standard base durability model
    unchanged, not this function.
    Constants refit on the correctly-narrowed cohort after adding this
    exclusion (values differ slightly from the pre-exclusion version).

    Concretely, for Malik Willis (clean injury history, QB, never had a
    real starter season): games_est is now set directly to 11.00 (the real
    empirical outcome for a healthy QB in his exact situation), not his own
    wavg_games_played (~4.2) plus a patch - a materially different, better-
    supported number, and one any player matching his same profile gets
    automatically, not a name-driven special case. Kyler Murray correctly
    falls through to the standard bounce-back-corrected path instead.

    Uses the same live-updatable depth_chart_rank/injury-report signals as
    every other role-transition function in this pipeline - an in-season
    promotion, or a new injury, will correctly change which constant
    applies the next time data is re-pulled.
    """
    board = board.copy()
    upgraded = (
        (board["depth_chart_rank"] == 1)
        & (board["prev_games_played"] < ROLE_UPGRADE_MIN_GAMES)
        & (~board["had_real_starter_season"])
    ).fillna(False)
    healthy_est = board["position"].map(ROLE_UPGRADE_GAMES_EST_HEALTHY)
    injury_est = board["position"].map(ROLE_UPGRADE_GAMES_EST_INJURY_HISTORY)
    replacement_est = healthy_est.where(~board["had_real_injury"], injury_est)

    board.loc[upgraded, "games_est"] = replacement_est[upgraded].clip(upper=max_games)
    board["total_points_pred"] = board["ppg_pred"] * board["games_est"]
    return board


def apply_team_opportunity_cap(board: pd.DataFrame, team_ceiling: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rescale a team's players at a position so their combined
    `total_points_pred` never exceeds a real ceiling: `team_ceiling` (one
    row per team/position, see compute_team_position_ceiling) if given,
    falling back to the flat historical-max TEAM_POSITION_CEILING for any
    team/position missing from it.

    Every player's projection (veteran or rookie) is fit independently, so
    nothing stops two players on the same team from each getting a real,
    plausible-looking projection that together add up to something no real
    team has ever produced - a team's offensive touches/targets are a
    shared, roughly fixed pie, not an unlimited resource each player draws
    from independently. Found via the 2026 board: Arizona's projected RB
    corps (Jeremiyah Love + James Conner + Tyler Allgeier + depth) summed to
    617 points - MORE than any team's RB group has ever scored in 15 years
    of data (previous record: 570, 2024 Lions). Root cause was the rookie
    curve (fit_rookie_curve) and the veteran model each producing a
    standalone "if this player gets a normal share of playing time" number
    with no awareness that a real, established teammate (freshly re-signed
    Allgeier, incumbent starter Conner) was also projected for real
    production on the very same roster.

    Fix is a proportional scale-down, not a judgment call about WHICH player
    is wrong: if a team/position group's summed total_points_pred exceeds
    the ceiling, every player in that group is scaled down by the same
    ratio, preserving each player's relative share of the (corrected) pie.
    `games_est` (durability) is left untouched - the correction is about
    diluted PER-GAME usage from real shared competition, not about how many
    games anyone plays - so `ppg_pred` absorbs the whole adjustment and
    `total_points_pred` is recomputed from the scaled `ppg_pred` * the
    original `games_est`.

    Real bug found and fixed here (2026-08-27): `groupby(["team",
    "position"])` drops rows with a NaN `team` by default (pandas' own
    groupby behavior), so `.transform("sum")` returned NaN - not a real
    total - for every player with no resolved team (real players neither
    nflverse nor Sleeper currently roster to a team, e.g. Tyreek Hill, Nick
    Chubb, Austin Ekeler as of this pull - a known, already-documented gap,
    see apply_current_team_from_sleeper). That NaN then multiplied straight
    through `ppg_pred`/`total_points_pred`, silently deleting a valid
    prediction that had already been computed - 66 players (27 WR, 22 RB,
    12 TE, 5 QB) were wiped to NaN and sorted dead last on the board. This
    was the actual root cause of an apparent "the model wildly underrates
    established veterans" pattern found via the FantasyPros comparison -
    not a modeling opinion at all, just this mechanical NaN propagation.
    Fixed by treating "no team to check a ceiling against" as "no cap
    applies" (scale 1.0) rather than an undefined ratio.
    """
    board = board.copy()
    ceiling = board["position"].map(TEAM_POSITION_CEILING)
    if team_ceiling is not None:
        specific = board.merge(team_ceiling, on=["team", "position"], how="left")["ceiling"]
        specific.index = board.index
        ceiling = specific.fillna(ceiling)
    team_totals = board.groupby(["team", "position"])["total_points_pred"].transform("sum")
    scale = (ceiling / team_totals).clip(upper=1.0).fillna(1.0)
    board["ppg_pred"] = board["ppg_pred"] * scale
    board["total_points_pred"] = board["ppg_pred"] * board["games_est"]
    return board


MAN_GAMES_DEPTH_MULTIPLIER = {"QB": 1.06, "RB": 1.11, "TE": 1.10, "WR": 1.08}

TE_MARKET_REPLACEMENT_RANK = 10
"""0-indexed replacement rank for TE only (position 10 = the 11th-best TE by
total_points_pred, i.e. "TE11") - overrides the man-games/flex formula for
TE specifically. See compute_vbd's docstring for the full derivation; the
short version is that TE11 is where FantasyPros' real overall ECR rank
(113) lines up with RB's own already-validated replacement-level bar (111),
which is a much shallower/shorter bench than the man-games formula alone
implies (~TE14, 0-indexed 13).
"""

FLEX_ALLOCATION = {"RB": 0.16, "WR": 0.79, "TE": 0.05}
"""How much of each flex slot's replacement-depth credit goes to RB/WR/TE.

Previously a flat 45/45/10 rule of thumb. Measured empirically instead:
for every REG-season week 2010-2025, locked in the top teams*slots players
at each of RB/WR/TE by that week's realized fantasy points as dedicated
starters, then looked at the next teams*flex_slots best remaining RB/WR/TE
players (who'd actually fill the flex spot that week) and tallied their
position. Over the last 10 seasons (2016+): WR takes ~79% of flex value,
RB ~16%, TE ~4% (rounded up slightly here since TE has grown post-2023) -
WR dominates because the position stays productive much deeper down the
list (WR40 can still have a real week), while usable RB and TE production
falls off a cliff right after the dedicated starter slots. This actually
reverses the naive 45/45/10 assumption for RB specifically: it shrinks
RB's flex credit rather than granting it a near-equal share, which lowers
RB's replacement rank (fewer effective bodies count) and evenly increases
every RB's VBD - consistent with RB being the scarcer, more front-loaded
position in redraft value, and with real ADP behavior (RBs go early
precisely because so few remain useful past the top of the position).
"""


MANUAL_STATUS_OVERRIDES: dict[str, dict] = {
    # Josh Jacobs (GB RB) - placed on the NFL Commissioner's Exempt List
    # 8/30/26 (pending misdemeanor battery/criminal-damage charges), missed
    # the Packers' first 6 games. UPDATE 2026-10-20: multi-source reporting
    # (Yahoo Sports, ESPN, FOX Sports, CBS Sports) confirms he was removed
    # from the exempt list 10/19/26 and is eligible to play Week 7 at
    # Detroit (10/25) - CBS Sports explicitly: "cleared to play, workload
    # uncertain." The league's personal-conduct review remains open
    # separately and could still add discipline later, but the thing this
    # override exists to capture (a hard, dateless bar on returning at all)
    # has resolved. games_est raised from the original 2.0 placeholder to a
    # still-conservative 9.0 (of ~11 team games remaining from Week 7
    # through Week 18, GB's bye already passed in Week 11) - deliberately
    # below the max, since his exact role after a 6-game layoff and the
    # team's own "haven't determined this week" framing are both genuinely
    # uncertain, and this project has no comparable precedent to calibrate
    # a tighter number against. His own ppg_pred already reflects a
    # depressed current depth-chart rank from the layoff, left alone here
    # (a separate, real signal, not something this override should also
    # try to correct). Remove this entry once a real data source
    # (roster/depth-chart status) catches up and reflects his reinstatement
    # structurally instead.
    "00-0035700": {
        "games_est": 9.0,
        "note": "Removed from the NFL Commissioner's Exempt List 10/19/26, eligible to play Week 7 "
        "at Detroit 10/25 (Yahoo/ESPN/FOX/CBS Sports) - CBS: \"cleared to play, workload uncertain.\" "
        "Conduct review still open separately. Manual override, games_est conservative, not "
        "calibrated to precedent.",
    },
    # Ricky Pearsall (SF WR) and Jayden Higgins (HOU WR) - both confirmed,
    # unambiguous SEASON-ENDING injuries (Pearsall: PCL surgery, placed on
    # IR 8/1/26, 6-12 month recovery pointing to spring 2027; Higgins: torn
    # ACL in an 8/26 joint practice, per ESPN/NFL Network same-week
    # reporting) - real, current, verified 2026-09-11. Both already show
    # `status == "RES"` on the board (that part of the pipeline correctly
    # caught the roster designation), but the GBM durability model was
    # still predicting a normal games_est (12-14 games) for both, since
    # nothing in its feature set knows "this specific player is confirmed
    # out for the entire remaining season" - a real gap distinct from every
    # other durability correction in this pipeline, all of which predict
    # from PATTERNS, not a single confirmed real-world fact. games_est set
    # to 0 (not a placeholder like Jacobs' - there is no realistic in-season
    # return here, unlike a legal case that could resolve).
    "00-0039916": {
        "games_est": 0.0,
        "note": "Season-ending PCL surgery, placed on IR 8/1/26 - 6-12 month recovery (spring 2027). "
        "Manual override: real, confirmed absence for the entire 2026 season.",
    },
    "00-0040130": {
        "games_est": 0.0,
        "note": "Torn ACL in 8/26/26 joint practice, out for the 2026 season (ESPN/NFL Network). "
        "Manual override: real, confirmed absence for the entire 2026 season.",
    },
    # De'Von Achane (MIA RB) - torn ACL suffered in Week 3 (9/27/26 loss to
    # KC), placed on IR 9/29/26, confirmed out for the rest of the 2026
    # season per ESPN (Adam Schefter), NFL Network (Ian Rapoport), CBS
    # Sports, and NFL.com - unambiguous, multi-source, verified 2026-09-29.
    # Board still showed a normal games_est (12.79) and `status == "ACT"`
    # since the roster/injury-report pulls hadn't yet caught up to a move
    # that happened the same day this routine ran.
    "00-0039040": {
        "games_est": 0.0,
        "note": "Torn ACL in Week 3 (9/27/26 vs KC), placed on IR 9/29/26 - out for the 2026 season "
        "(ESPN/NFL Network/CBS/NFL.com). Manual override: real, confirmed absence for the entire 2026 season.",
    },
    # Josh Oliver (MIN TE) - torn biceps, confirmed by the Vikings following
    # their Week 3 (9/27/26) win over Tampa Bay, MRI-confirmed 9/28/26,
    # moving to IR - reported "likely done for season" by RotoWire/CBS
    # Sports/NBC Sports, with only an outside chance of a playoff-only
    # return the Vikings' regular season doesn't affect for this project's
    # (non-playoff-scoring) leagues. Verified 2026-09-29.
    "00-0035249": {
        "games_est": 0.0,
        "note": "Torn biceps, confirmed by team 9/28/26, moving to IR - likely done for the 2026 season "
        "(RotoWire/CBS/NBC Sports). Manual override: real, confirmed absence for the remainder of the season.",
    },
    # Jalen Hurts (PHI QB) - diagnosed with deep vein thrombosis and
    # bilateral pulmonary emboli (blood clots), out for the rest of the
    # 2026 season per the Eagles/ESPN (multi-source: Fox Sports via ESPN,
    # Sky Sports, Saturday Down South, CBS News), ~Week 5/October 2026.
    # Tanner McKee is PHI's starting QB for the rest of the season. Board
    # already shows `status == "RES"`, but `current_injury_status` is NaN
    # (stale Sleeper fallback data as of this 2026-11-10 run - the live
    # Sleeper API pull failed with a proxy 403 and fell back to the last
    # committed snapshot) and the GBM durability model still had him at a
    # nonzero games_est (5.0) with no awareness of the real, confirmed,
    # season-long absence. Verified 2026-11-10.
    "00-0036389": {
        "games_est": 0.0,
        "note": "Diagnosed with blood clots (DVT/pulmonary emboli), out for the rest of the 2026 season "
        "(ESPN/Fox Sports/Sky Sports) - Tanner McKee is PHI's starter. Manual override: real, "
        "confirmed absence for the remainder of the season.",
    },
    # Terry McLaurin (WAS WR) - torn left patellar tendon suffered in a
    # Week 9 (10/19/26 MNF) loss to SF, confirmed out for the rest of the
    # 2026 season by HC Dan Quinn 10/20/26 - multi-source (CBS News, WJLA,
    # TSN, 4for4, Newsweek, SI), will undergo surgery. Board already shows
    # `status == "RES"`, but `current_injury_status` is NaN (stale Sleeper
    # fallback - see the Hurts entry above for why) and games_est was still
    # a normal 13.04 with no awareness of the confirmed season-ending
    # injury. Verified 2026-11-10.
    "00-0035659": {
        "games_est": 0.0,
        "note": "Torn left patellar tendon (Week 9, 10/19/26), out for the rest of the 2026 season - "
        "confirmed by HC Dan Quinn 10/20/26 (CBS News/WJLA/TSN), will have surgery. Manual override: "
        "real, confirmed absence for the remainder of the season.",
    },
    # Puka Nacua (LA WR) - hurt his knee on the Rams' final offensive snap
    # of a Week 9 (11/8/26) win over Washington, placed on IR, underwent
    # MCL surgery (HC Sean McVay) - ESPN's Adam Schefter reported a 4-5
    # month recovery timeline, pointing to 2027, not a 2026 return;
    # multi-source (ESPN, TSN, ClutchPoints, 4for4, SI.com) agree he is out
    # for the rest of the 2026 season, including any playoffs. Board
    # already shows `status == "RES"`, but games_est was still a normal
    # 14.2 with no awareness of the confirmed season-ending surgery.
    # Verified 2026-12-15.
    "00-0039075": {
        "games_est": 0.0,
        "note": "MCL surgery after a Week 9 (11/8/26) knee injury, placed on IR - 4-5 month recovery "
        "(ESPN/Schefter), out for the rest of the 2026 season. Manual override: real, confirmed "
        "absence for the remainder of the season.",
    },
}
"""Hand-maintained, dated overrides for real-world events that broke too
recently for any of this project's periodic data pulls to reflect yet
(legal/suspension news, a sudden retirement mid-week, etc.) - the same
"informational, transparently flagged, not silently absorbed into the
statistical model" treatment already used for the OC-lineage CSV, just for
single-event news instead of season-long context. Keyed by player_id (not
name, to avoid any collision risk). Weekly projections go to 0 only when
games_est is 0. For someone out now but expected back, set games_est to the
games he has left AND add a MANUAL_WEEKLY_OUT entry in
scripts/build_weekly_projections.py for each week he misses. Each entry should be removed once a real
structured source (roster status, injury report) catches up - this is a
stopgap, not a permanent feature of the pipeline.
"""


def apply_manual_status_overrides(board: pd.DataFrame) -> pd.DataFrame:
    """Force games_est (and the total_points_pred that depends on it) for
    any player in MANUAL_STATUS_OVERRIDES, and add a visible
    `manual_override_note` column so the reason is transparent on the board
    rather than a silent number change. Must run BEFORE compute_vbd so the
    override propagates into VBD/rank/replacement level, and before the
    Monte Carlo simulation so its residual draws are centered on the
    corrected baseline.
    """
    board = board.copy()
    board["manual_override_note"] = pd.NA
    for player_id, override in MANUAL_STATUS_OVERRIDES.items():
        mask = board["player_id"] == player_id
        if not mask.any():
            continue
        board.loc[mask, "games_est"] = override["games_est"]
        board.loc[mask, "total_points_pred"] = board.loc[mask, "ppg_pred"] * override["games_est"]
        board.loc[mask, "manual_override_note"] = override["note"]
    return board


def compute_vbd(
    board: pd.DataFrame,
    teams: int = 12,
    qb_slots: int = 1,
    rb_slots: int = 2,
    wr_slots: int = 2,
    te_slots: int = 1,
    flex_slots: int = 1,
) -> pd.DataFrame:
    """Value Based Drafting: rank each player within their position by
    projected total points, then subtract the projection of the "replacement
    level" player at that position - the best player who'd likely still be on
    the wire given your league's roster requirements. This is what actually
    drives draft order: the RB12 in a shallow class is worth more than a
    similarly-projected WR12 in a deep one, and raw points alone can't tell
    you that.

    Flex slots are split across RB/WR/TE using FLEX_ALLOCATION, an empirical
    split rather than a rule-of-thumb guess (see its own docstring below) -
    override the defaults if your league's roster requirements differ.

    Note on QB: a naive teams*qb_slots replacement rank (QB12 in a standard
    12-team league) already produces top-5 QB VBD in the 40-80 range cited by
    public VORP methodology (sticktothemodel.com/FantasyPros) - verified
    against this project's own 2026 predictions (Josh Allen 66.5, down to
    Drake Maye 45.5). A "deepen the replacement rank to QB17" adjustment was
    tried and reverted: it's mathematically backwards - a DEEPER replacement
    rank means a LOWER-scoring replacement player, which makes the subtracted
    baseline smaller and VBD LARGER, the opposite of the intended effect.
    Deliberately not "fixed" further since the naive formula already matches
    the reference range without adjustment.

    Man-games replacement depth (MAN_GAMES_DEPTH_MULTIPLIER): the static
    teams*slots rank assumes exactly that many players are needed all
    season, but real rosters churn through more bodies than that because
    even the best players at a position miss games (byes, injuries) - so the
    TRUE freely-available replacement level sits a bit deeper than the
    static count. Measured directly from this project's own season_stats
    (2010-2025): for each season, took the top teams*slots players at each
    position by realized total points, and averaged what fraction of a
    17-game season they actually played. RB players who make the cut still
    only average ~90% game availability (2016+: 89.9%), WR ~92%, TE ~91%,
    QB ~95% (QBs are hurt less and rarely committee'd) - i.e. even "the
    guys good enough to matter" miss real time, so a full season of
    starter-quality man-games requires roughly 1/availability as many
    rostered bodies as the naive slot count. Multipliers are that ratio
    (1/availability, 2016+ seasons): QB 1.06, RB 1.11, TE 1.10, WR 1.08 -
    RB deepens the most, matching RB's well-known injury volatility.
    Deliberately NOT the much larger (3-5x) ratio you'd get from counting
    every player who ever had one boom week in the starter tier - that
    conflates real rostered depth with one-off waiver-wire flukes and
    would blow the replacement bar out to an implausible depth. This
    correctly compounds with (not fights) the QB note above: QB's own
    multiplier is the smallest of the four, so QB's already-validated
    replacement level barely moves.

    TE market-depth override (TE_MARKET_REPLACEMENT_RANK): unlike QB, this
    one IS a real, evidenced gap, found via the 2026-08-27 FantasyPros
    top-250 comparison. The man-games formula above already lines up with
    FantasyPros' own points-based VORP methodology for TE (~TE16 - see
    fantasypros.com/nfl/rankings/ppr-vorp-te.php) - so "how many TEs get
    rostered" isn't the problem. The problem is that FantasyPros' actual
    aggregated expert DRAFT ORDER (redraft-overall ECR, a different FP
    product measuring real market behavior, not their own points formula)
    craters non-elite TE value far more steeply: Pat Freiermuth, this
    project's own TE15/replacement-level player (VBD=0, our overall rank
    93 - a plausible low-end starter), sits at FantasyPros' TE28, overall
    rank 241 - outside the top 240 fantasy-relevant players entirely. Their
    own writeup gives the mechanism: TE needs only one roster slot and is
    genuinely streamable off waivers week to week in a way RB/WR aren't (a
    mediocre bench RB/WR still holds flex/injury-fill value; a mediocre
    bench TE largely doesn't) - a real roster-construction effect a static
    points-above-replacement formula can't reproduce by itself, no matter
    how MAN_GAMES_DEPTH_MULTIPLIER/FLEX_ALLOCATION are tuned.

    Checked this wasn't a general "our replacement ranks are all wrong"
    problem first: found each position's own replacement-level player and
    compared OUR overall rank for them against FantasyPros' real overall
    rank for that same player. RB (rank 96 vs 111) and QB (94 vs 139) line
    up reasonably; only TE is wildly off (93 vs 241) - confirms this is
    TE-specific, not a formula-wide issue.

    TE_MARKET_REPLACEMENT_RANK is set to 11, not derived from a sharp
    "cliff" (there isn't one - FantasyPros' TE overall-rank-per-position-
    rank slope is a fairly steady ~7.8 ranks/position throughout, roughly
    3-4x steeper than RB's ~2.8 and WR's ~2.1, and even steeper than QB's
    ~6.4 - TE just declines faster throughout its whole range, not
    flat-then-cliff). Instead calibrated against RB's own replacement level
    as an anchor, since RB (unlike the TE formula) was already confirmed to
    track FantasyPros' real market well: RB's replacement-level player sits
    at FantasyPros overall rank 111; TE11 (FantasyPros overall rank 113,
    Dalton Kincaid at the time of this check) is the closest TE position-
    rank match to that same real-market bar. This directly overrides the
    man-games-formula rank for TE only (RB/WR/QB keep the man-games/flex
    formula, which the same evidence shows already works for them) - unlike
    the QB attempt (see above), this shallows the rank, which correctly
    LOWERS every TE's VBD (a shallower rank means a higher-scoring
    replacement baseline, matching the intended direction this time).
    """
    board = board.copy()
    board["position_rank"] = board.groupby("position")["total_points_pred"].rank(
        ascending=False, method="first"
    )

    replacement_rank = {
        "QB": teams * qb_slots * MAN_GAMES_DEPTH_MULTIPLIER["QB"],
        "RB": teams * (rb_slots + flex_slots * FLEX_ALLOCATION["RB"]) * MAN_GAMES_DEPTH_MULTIPLIER["RB"],
        "WR": teams * (wr_slots + flex_slots * FLEX_ALLOCATION["WR"]) * MAN_GAMES_DEPTH_MULTIPLIER["WR"],
        "TE": TE_MARKET_REPLACEMENT_RANK,
    }

    replacement_points = {}
    for position, rank in replacement_rank.items():
        pos_board = board[board["position"] == position].sort_values("total_points_pred", ascending=False)
        if pos_board.empty:
            replacement_points[position] = 0.0
            continue
        idx = min(int(round(rank)), len(pos_board) - 1)
        replacement_points[position] = pos_board["total_points_pred"].iloc[idx]

    board["replacement_points"] = board["position"].map(replacement_points)
    board["vbd"] = board["total_points_pred"] - board["replacement_points"]
    return board


QB_STARTER_FLOOR_PPG = 11.90
"""10th-percentile PPG among real historical QB seasons with 12+ games
started (2010-2025, n=416) - see apply_qb_starter_floor's docstring.
"""


def apply_qb_starter_floor(board: pd.DataFrame) -> pd.DataFrame:
    """Give any CURRENT QB1 (depth_chart_rank == 1) a minimum VBD, so a real,
    rostered starting quarterback can never rank below players at other
    positions who will genuinely never see the field - a mechanical flaw in
    plain cross-position VBD comparison, not a rate/durability estimation
    problem.

    Found 2026-08-27, user pushback on Malik Willis's ranking (~600th
    overall) even after both role-upgrade fixes above. Checked the actual
    absolute numbers first, since a rate/durability tweak had already been
    tried twice: Willis's total_points_pred (~107) is NOT unrealistic on
    its own - real historical QB seasons with 12+ games started have a 10th-
    percentile total of 168.8 points, and the worst ones on record (Jimmy
    Clausen 2010, Derek Anderson 2010) still cleared 58-90. The problem is
    entirely in the SUBTRACTION: QB's replacement level sits around ~254
    points (naive QB13, already separately validated for the TOP of the
    position against real VORP reference ranges - see compute_vbd's QB
    note) - so any below-replacement-but-real starter gets an enormous
    negative VBD (-147 for Willis), which lands him in the same overall-
    rank neighborhood as a WR11 who will never play a snap and has ~5-10
    total points - a 10x+ gap in ABSOLUTE production that VBD's linear,
    same-bar-for-everyone subtraction can't see once both players are
    "very below replacement."

    This is specific to QB, not a general VBD flaw, for a real structural
    reason: a real starting QB plays essentially 100% of offensive snaps
    whenever active (unlike RB/WR/TE, where even a nominal "starter" is
    often a committee/timeshare) - depth_chart_rank==1 at QB is a much
    stronger, more literal guarantee of a real, full role than the same
    rank at any other position.

    TESTED for RB/WR/TE (2026-08-28) and found NOT to generalize - a real,
    evidenced null result, not an unexamined gap. Two checks: (1) do real
    RB/WR/TE starters actually get crushed near the truly-worthless tier
    the way pre-fix QB Willis was? No - RB/WR/TE replacement level (144-151
    points) is far lower than QB's (~252), so even a real starter well
    below replacement lands nowhere near the ~600+ overall-rank tier where
    production goes to ~0; the worst case checked (J.K. Dobbins) still sat
    at overall rank 162. (2) is the underlying ppg_pred itself too low for
    real high-snap-share players? Built an empirical p10-PPG-by-snap-share-
    decile floor the same way QB_STARTER_FLOOR_PPG was derived and checked
    every RB/WR/TE starter with negative VBD against it (via
    prev_snap_share_level) - ppg_pred already met or exceeded the floor in
    33 of 37 cases; the 4 exceptions were small (<3.5 ppg) and inconsistent.
    Also: depth_chart_rank==1 is a much weaker/noisier role signal at
    RB/WR/TE than at QB (the flagged players' own prev_snap_share_level
    ranged 0.22-0.96) - gating a floor on it alone would risk boosting real
    committee backups, the opposite of what apply_role_security_discount is
    for. See CLAUDE.md 2026-08-28 for full methodology. No RB/WR/TE
    equivalent shipped.

    Floor is expressed as a PER-GAME rate (QB_STARTER_FLOOR_PPG, the 10th-
    percentile PPG among real 12+ game QB seasons, 2010-2025) multiplied by
    the player's OWN games_est, not a flat season-total floor - this
    deliberately composes with whatever games_est the model has already
    (validly) settled on, rather than assuming a player will necessarily
    play a full season. A QB with a genuinely low games_est (real injury/
    competition uncertainty) still gets a proportionally smaller floor, not
    the full-season amount.

    Does NOT touch total_points_pred/ppg_pred/games_est themselves - this
    is a ranking/comparison-mechanism fix, not a claim that the underlying
    point estimate was wrong. Applied after compute_vbd (needs
    replacement_points, which compute_vbd attaches to the board).
    """
    board = board.copy()
    is_current_starter = (board["position"] == "QB") & (board["depth_chart_rank"] == 1)
    floor_vbd = QB_STARTER_FLOOR_PPG * board["games_est"] - board["replacement_points"]
    board.loc[is_current_starter, "vbd"] = np.maximum(
        board.loc[is_current_starter, "vbd"], floor_vbd[is_current_starter]
    )
    return board


def build_team_offense_summary(board: pd.DataFrame, games: int = 17) -> pd.DataFrame:
    """Roll the final per-player draft board up to a team-level 2026 offense
    projection: total projected fantasy points across every rostered
    QB/RB/WR/TE, and the same total expressed as points-per-game.

    This is a straight aggregation of the SAME per-player predictions
    already on the board (each player's own total_points_pred already
    reflects our estimate of their realistic role/games, so a low-usage
    backup contributes little and doesn't need to be filtered out by hand)
    - not a separately trained model. Meant as a "which offenses project
    best/worst in fantasy-point terms for 2026" summary, not a play-calling
    or real-world scoring projection.
    """
    skill = board[board["position"].isin(["QB", "RB", "WR", "TE"])]
    summary = skill.groupby("team")["total_points_pred"].sum().reset_index(name="team_total_points_pred")
    summary["team_ppg_pred"] = summary["team_total_points_pred"] / games
    return summary.sort_values("team_ppg_pred", ascending=False).reset_index(drop=True)
