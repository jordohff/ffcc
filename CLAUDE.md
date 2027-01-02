# Fantasy Football Model

A fantasy football projection model. Started 2026-08-09. Two separate pipelines now (see Modeling
approach below): a weekly in-season projection model, and a pre-draft season-long ranking model.

## Who's working on this

The user is new to Python. Walk through each step, explain what code does and why (not just what),
and ask before installing anything or making structural/architectural decisions. Prefer straightforward,
readable code over clever abstractions — this project intentionally starts simple ("nothing fancy yet")
and should stay that way unless the user asks to go further.

## Environment

- Package/environment manager: **uv** (not pip/venv directly, not conda/poetry).
- Python: **3.12**, managed by uv (uv downloaded its own copy; does not use system Python 3.14 or
  the Anaconda 3.9 install already on this machine — both were left untouched).
- Setup layout: `uv init --lib`, so the project is an installable local package (`ffmodel`) under `src/`.
- To run anything: `uv run <script or command>` (this handles activating the right environment automatically).
- To add a new dependency: `uv add <package>` (ask before adding new deps — see below).
- Git was installed via winget alongside uv (neither was present on this machine before this project).

## Data sources

- **nflreadpy** — primary source for historical stats: weekly player stats, schedules, snap counts,
  next-gen stats, etc. Pulled from the nflverse project. Returns **Polars** DataFrames by default
  (convert with `.to_pandas()` when we want pandas). This is the successor to `nfl_data_py`, which is
  no longer maintained — do not suggest `nfl_data_py`.
- **Sleeper API** — used for player ID/metadata mapping only (`GET /v1/players/nfl`), via the
  officially documented endpoints at `https://api.sleeper.app/v1`. Deliberately NOT using Sleeper's
  stats/projections endpoints (`api.sleeper.app/stats/...`) — those are undocumented, unofficial, and
  could break without notice. If historical stats are ever needed from Sleeper specifically, ask the
  user first since this is a deviation from the current plan. No API key/auth needed for Sleeper.
  Note: Sleeper's `injury_status` field is a **live/current snapshot only**, not a historical time
  series — it can't inform past weeks in a backtest. Historical injury status instead comes from
  `nflreadpy`'s `load_injuries()` (weekly injury reports since 2009) — see the 2026-08-09 accuracy
  iteration entry below. Sleeper's live status would still be the right source if/when we build a
  forward-looking (next-week) projection tool.
- If/when the user wants projections tailored to their own Sleeper league (roster settings, scoring
  format), we'll pull their league data too — not done yet as of project start.

## Project structure

```
fantasy-football-model/
  src/ffmodel/
    data.py            # all raw data pulls (nflreadpy + Sleeper)
    features.py         # weekly-model feature engineering (trailing rolling averages)
    model.py             # weekly-model training/evaluation
    season.py           # draft-rankings pipeline: season aggregation, age/team-change,
                         #   veteran model, rookie draft-capital model, VBD
    games/              # GAME predictions (separate from fantasy). NFL + college football: data, ratings,
                         #   simulate, weather. Basketball: cbb. Hockey: nhl. Shared: espn (prices), picks (log)
  scripts/
    predict_games.py            # NFL/college football: projected scores + picks; logs to data/bet_log/
    predict_cbb.py              # college basketball, same idea; today's games by default
    predict_nhl.py              # NHL, same idea; needs MoneyPuck files saved by hand first
    grade_picks.py              # grades every logged pick -> data/bet_log/graded.csv + printed record
    pull_data.py                # caches all raw data to data/raw/*.parquet
    build_projections.py        # weekly in-season backtest -> output/projections/
    build_draft_rankings.py     # pre-draft season-long rankings -> output/draft_rankings/
    chart_style.py              # @Jordodata house style for shareable charts
    analysis/                   # one-off studies behind shared charts (O-line rankings, QB sacks);
                                 #   data cached in data/raw/analysis/, charts -> output/charts/
  artifact/draft_board_template.html  # published draft board page WITHOUT its data (see below)
  data/raw/                # cached raw pulls (gitignored, regenerate via scripts)
  data/processed/          # engineered feature tables (gitignored, regenerate via scripts)
  output/projections/      # weekly-model CSVs (gitignored, regenerate via scripts)
  output/draft_rankings/   # draft-rankings CSVs (gitignored, regenerate via scripts)
```

The template holds the page's layout and code only. Its data blends licensed rankings and this repo is
public, so never commit a filled-in copy. To rebuild the page, replace the JSON in its `board-data` script
with `output/draft_rankings/board_data.json`. If you change the published page's layout or code, update the
template too.

Raw data, processed data, and outputs are all gitignored — they're regenerated by scripts, not
hand-edited or committed. Only code is committed.

## Modeling approach

- **Weekly model** (`features.py`/`model.py`/`build_projections.py`): predicts a single week's points
  from THIS season's trailing rolling averages (recent performance, target share, matchup strength).
  Only meaningful in-season, once trailing data exists - can't produce preseason rankings. Evaluated by
  MAE/R² since a specific point total is the point.
- **Draft-rankings model** (`season.py`/`build_draft_rankings.py`): predicts a full season's per-game
  rate from the PRIOR season's stats + age + team-change (Ridge, per position), and SEPARATELY
  estimates games played (durability) via a GBM model per position (see fit_durability_models_by_
  position - replaced a linear recency-weighted-average + hand-patched-corrections formula on
  2026-08-28, see that day's CLAUDE.md entries), and projects rookies from draft capital instead (no
  prior NFL stats to anchor on). Meant for pre-draft use, before any current-season games exist.
  Evaluated by rank correlation (Spearman) and top-N hit rate against actual season-end finish, since
  draft value is about getting the ORDER right, not point-level precision. See the 2026-08-09 entry
  below for full detail, results, and known limitations.
- Add complexity only when asked — this file should be updated if/when the modeling approach evolves
  (e.g. moving beyond linear/ridge regression, adding more feature sources).

## Chart branding (applies to every shareable chart)

- Brand every chart, graphic, or image made to share as **@Jordodata**, using the house style in
  `scripts/chart_style.py` ("Twilight Fairway": deep pine background, cream slab headline, and a footer
  with the J logo beside the handle on a gold band). Logo files are in `assets/logo/`, drawn by `scripts/build_logo.py`. Don't fall back to a plain default look.
- Color roles: SUNSET orange = the player the chart is about, SKY blue = the comparison, GOLD = trend lines
  and averages, CREAM = other labeled players, MUTED = everyone else.
- Keep headlines short (about 45 characters) and state the finding. Credit the data source in the footer.
- matplotlib is not a project dependency: run with `uv run --with matplotlib python <script>`.
- Not yet applied to the published draft-board Artifact, which keeps its own theme unless the user asks.

## Preferences log

<!-- Append dated entries below as new preferences/decisions come up during the project. -->

### 2026-08-09 — initial build

- Scoring: model defaults to **half-PPR** (`--scoring half_ppr`). User has many leagues in both
  half-PPR and full PPR, never standard/non-PPR — so only those two are supported
  (`--scoring ppr` for full PPR). Half-PPR is derived as the average of nflreadpy's
  `fantasy_points` and `fantasy_points_ppr` columns rather than recomputed from scratch.
- v1 projections are a **backtest**, not forward-looking: train on earlier seasons, evaluate/predict
  on a recent holdout season (defaults to the most recent season pulled), output predicted vs. actual
  side by side. This was chosen over forward (next-week) projections to avoid needing schedule data
  and offseason team-change handling for v1. Forward-looking weekly projections (pulling
  `nfl.load_schedules()` for upcoming matchups) is a natural next step if wanted.
- Model: scikit-learn `Pipeline(SimpleImputer(median) -> Ridge regression)`. First run (train on
  2021-2024, test on 2025, half-PPR): MAE ≈ 4.2 fantasy points, R² ≈ 0.38. Sanity-checked — top
  week-1 2025 projections were recognizable stars (Gibbs, Taylor, Henry, Barkley, Mahomes), driven by
  strong trailing performance from the end of the prior season (rolling averages intentionally span
  the season boundary).
- Features are per-player trailing rolling averages only (`shift(1)` before every `rolling()`) to
  avoid leaking the target week's own stats into its own prediction. A player's first few tracked
  games (or a rookie's debut season) will have NaN features and get dropped — expected, not a bug.
- Data pulls are cached to `data/raw/*.parquet` and skipped on reruns unless `--force` is passed
  (`uv run scripts/pull_data.py --force`), per Sleeper's own guidance not to hit their player-list
  endpoint often.

### 2026-08-09 — accuracy iteration

Tried three improvements, evaluated each on the same 2025 half-PPR holdout (baseline: single shared
Ridge model, MAE 4.23, R² 0.378):

1. **Position-specific models** (separate Ridge model per QB/RB/WR/TE instead of one shared model) —
   helped: MAE 4.23 → 4.08, R² 0.378 → 0.404. Kept as the default (`fit_and_evaluate_by_position` in
   `model.py`). QB is consistently the hardest position to project (MAE ~6.8) — high scoring variance
   (big passing games, rushing upside) that trailing averages alone don't capture well.
2. **Gradient-boosted trees** (`HistGradientBoostingRegressor` via `--model gbm`) — did NOT help,
   made things worse (MAE 4.21 vs Ridge's 4.08). Likely too few features (9) and too little data per
   position for trees to find real interactions instead of overfitting noise. **Ridge stays the
   default model.** Revisit GBM if the feature set grows substantially or more seasons of data are
   added.
3. **Home/away + rest days** (from `nfl.load_schedules()`, merged in as `is_home`/`rest_days`) —
   effectively no change (MAE/R² identical to 2 decimal places, for both Ridge and GBM). Kept in the
   codebase since it's cheap and harmless, but it isn't pulling weight - matches the broader finding
   in fantasy analytics that home/away effects are small relative to usage/opportunity.

Net result of this session: MAE 4.23 → 4.08, R² 0.378 → 0.404. Biggest lever tried so far was
position-specific models; the two other changes were legitimate misses, not just left out of the
writeup.

Ideas not yet tried, in rough order of expected value: better matchup signal (pass-rate/game-script
proxies, not just raw points allowed), injury status merged in from Sleeper, more seasons of history,
QB-specific features (rushing floor, deep-ball rate) given QB is the weakest position currently.

### 2026-08-09 — accuracy iteration, round 2

Baseline going in: MAE 4.08, R² 0.404 (position-specific Ridge, 2021-2024 train / 2025 test). Did the
four items listed above, in order, testing after each:

1. **QB-specific features** (`avg_attempts`, `avg_passing_yards`, `avg_passing_tds`, `avg_passing_epa`
   trailing averages; `POSITION_FEATURE_COLUMNS` in `features.py` now gives QB its own feature set
   instead of reusing the RB/WR/TE receiving-volume features it never used). Small help: QB MAE
   6.79 → 6.72, overall MAE 4.08 → 4.07, R² 0.404 → 0.407. Side benefit: switching to per-position
   `dropna` (instead of dropping any row missing ANY position's features) recovered ~1,000 rows that
   were being discarded for no good reason.
2. **Implied team total as matchup signal** (`implied_team_total`, derived from schedules'
   `spread_line`/`total_line`: `total/2 ± spread/2`). Verified the spread sign convention empirically
   first (positive `spread_line` = home team favored — confirmed via
   `corr(spread_line, home_score - away_score) = 0.45` before trusting it). Small help, mostly at
   RB/TE: R² 0.407 → 0.409, TE R² 0.270 → 0.279, RB R² 0.401 → 0.404. Barely moved QB (makes sense —
   team scoring total doesn't distinguish pass-heavy vs. run-heavy game script).
3. **Historical injury status** (`injury_severity`, 0-3 ordinal, from `nflreadpy load_injuries()` —
   NOT Sleeper, see note in Data Sources above — using the final pre-game report per player per week).
   Verified the merge actually populated data (210/6,172 test rows flagged, all "Questionable" — Out/
   Doubtful players mostly don't have a stat line to predict in the first place, since they didn't
   play). Genuine null result: no measurable accuracy change. Plausible reason: a nagging injury's
   effect on usage is likely already captured by the trailing performance averages. Kept in the
   pipeline (free, might matter more in other seasons) but isn't pulling weight.
4. **More historical seasons** (2021-2025 → 2010-2025, 24K → 86K training rows). Also essentially flat
   for Ridge (R² 0.409 → 0.410) — a simple linear model with ~10-15 features per position was already
   saturated at 5 seasons of data; more history didn't add signal it could use (and may include
   offset from older-era rule/scheme differences the model has no way to account for). BUT this
   changed the GBM comparison: with more data, `HistGradientBoostingRegressor` closed the gap with
   Ridge (overall R² 0.411, essentially tied) and pulled ahead specifically at QB (MAE 6.57 vs Ridge's
   6.70) and TE, while Ridge stayed slightly better at WR. GBM is now a legitimate option, particularly
   if QB accuracy matters most, but the margin is small — **Ridge stays the default** for simplicity
   and interpretability. A natural next step if pursued further: use GBM for QB only, Ridge elsewhere.

Net result of this round: MAE 4.08 → 4.08 (flat), R² 0.404 → 0.410-0.411 depending on model. Real but
modest gains, concentrated in QB features and the matchup signal; two of the four tried ideas
(injury status, more seasons for Ridge) were legitimate misses. This suggests we're approaching the
practical ceiling for this feature set/model family — weekly fantasy football has a lot of true
in-game randomness (garbage time, injuries during the game, game-flow swings) no pre-game feature set
captures. Bigger future gains likely need either materially different signal (e.g. snap counts/routes
run, Next Gen Stats separation/pressure metrics, defense-specific personnel tendencies) rather than
more of the same feature family.

### 2026-08-09 — routes run + Next Gen Stats (separation)

User specifically wanted true routes run (TPRR/YPRR) and NGS separation, since separation is
"sticky" (stable, talent-driven) in receiver analytics. Investigated data availability first rather
than guessing:

- **Next Gen Stats receiving** (`nfl.load_nextgen_stats(stat_type="receiving")`) has `avg_separation`,
  `avg_cushion`, `percent_share_of_intended_air_yards`, `avg_yac_above_expectation` per player per
  week, keyed by `player_gsis_id` (same ID system as everything else - clean join). Available 2016+.
  Watch out for `week == 0` rows - those are season-aggregate rows nflreadpy includes in the same
  table, not per-week data; filtered out in `load_nextgen_receiving`.
- **True routes run is NOT a field anywhere** in nflreadpy. Built it from `load_participation()`
  (raw play-by-play personnel, one row per play, `offense_players` as a `;`-delimited gsis_id list)
  joined against `load_pbp()` filtered to `qb_dropback == 1` (pass attempts + sacks + scrambles -
  everywhere a receiver would run a route). Counting each WR/RB/TE present on a dropback play as
  having run a route is the standard public-data proxy for this (slightly overcounts players who
  stayed in to block instead). Sanity-checked against Justin Jefferson's actual 2023 game log
  (38-53 routes/game, matching known public data, including his real hamstring-injury absence in
  weeks 6-13) before trusting it further.
- **Two real bugs found and fixed during implementation, not just modeling misses:**
  1. Used participation's own `offense_positions` column to filter to WR/RB/TE - but that column is
     **100% null for 2016-2022** and only populated from 2023 on (an nflverse charting field added
     later, never backfilled). This silently limited routes-run computation to 3 seasons and produced
     misleadingly low coverage (~27-30% instead of ~90-98%). Fixed by tagging each player's position
     from our own `weekly_stats` (their most common charted position across all weeks) instead of
     relying on participation's sparse field - removes the season restriction entirely. See the note
     in `data.load_participation`.
  2. `fit_and_evaluate_by_position` was doing `dropna(subset=feature_cols)` across a position's ENTIRE
     feature list. That was fine when every feature had near-complete coverage, but NGS separation
     coverage is inherently sparse even for legitimate players (WR ~41%, TE ~26%, **RB ~0.07%** - NGS's
     receiving tracking barely covers RBs at all) - so requiring it non-null wiped out nearly all RB
     rows and most TE rows (RB disappeared from results entirely; TE R² cratered to 0.070). Fixed by
     gating only on `avg_fantasy_pts_last3` (has-prior-history) and letting sparse features fall
     through to the pipeline's existing median imputer, which is what it was built for. **Lesson for
     future feature additions: check real coverage/null rates before wiring a new column into the
     required-features gate, not after seeing accuracy crater.**
- **After both fixes**, routes/NGS features gave a real, modest gain: Ridge R² 0.410 → 0.412 (MAE 4.08
  → 4.07), gains spread across QB/RB/TE; GBM edged slightly ahead of Ridge for the first time overall
  (R² 0.414 vs 0.412, MAE 4.06 vs 4.07) - QB especially (R² 0.228 vs 0.210) - while Ridge stayed
  better at WR. Close enough that **Ridge remains the default** for now; revisit if the feature set
  keeps growing.
- **Directly testing the user's stated hypothesis** (does separation correlate with future fantasy
  points): correlation of `avg_separation_last5` with that week's `fantasy_points_target`, WR only,
  2016+ = **0.001** - essentially zero. For comparison: `avg_targets_last5` = 0.537, `avg_tprr_last5`
  = 0.138, `avg_yprr_last5` = 0.148, `avg_cushion_last5` = -0.062, `avg_yac_above_exp_last5` = 0.058.
  Read: separation being "sticky" is a real, well-documented finding about receiver *talent*
  persistence and catch-quality/contested-catch ability - but it doesn't translate into predicting
  *weekly fantasy point totals*, which are dominated by target volume and TD variance, not by how open
  a receiver got on average. TPRR/YPRR (efficiency-per-route) carry real if modest signal; raw
  separation currently doesn't earn its keep in this model. Kept in the pipeline anyway (free, doesn't
  hurt), but don't expect it to be doing much - and don't be surprised if a future feature-importance
  check confirms it's near-zero weight.

### 2026-08-09 — pre-draft season-long rankings (new pipeline)

User's goal shifted from weekly in-season projections to **2026 draft rankings** ("worry about
week-to-week after drafts are complete"). This needed a genuinely different pipeline, not just more
features on the weekly model - see the Modeling Approach section above for why. Built `season.py` +
`scripts/build_draft_rankings.py`, full scope (season-total model, age/durability, current-2026
situation, rookies, rank-correlation evaluation, VBD).

**New data pulled**: `load_rosters()` (team/status/birth_date/years_exp - covers both historical
per-season team lookup AND current 2026 situation in one call), `load_draft_picks()` (round/pick/
position/gsis_id, both historically for training the rookie model and for 2026's actual completed
draft class), `load_depth_charts()` for the CURRENT season only (see gotcha below). Confirmed
`load_rosters`/`load_draft_picks` already had real 2026 data as of pull time (Aug 2026) - the 2026
NFL draft happens every April, well before fantasy drafts, so draft capital is already known.

**Design**: predict next season's PER-GAME rate (not season total) from a Ridge model per position,
trained on (season Y-1 stats + age-at-Y + team-changed-Y-1-to-Y) → season Y PPG. Games played is
handled SEPARATELY as a transparent heuristic (last season's games played, capped at 17) rather than
folded into the ML target - total_points_pred = ppg_pred × games_est. This was a deliberate choice:
durability is a genuinely different question than scoring rate, and keeping it as a visible,
second-guessable number is more useful at draft time than a black-box total. Rookies (zero NFL
history, so no `prev_` features exist) get a separate model: historical rookie-season PPG/games
averaged by (position, draft-round-bucket), applied to the actual 2026 class.

**Three real bugs found during implementation** (beyond the routes-run ones above, same lesson
repeating: verify real data shape before trusting a join or a filter):
1. `season_stats` and `draft_picks` both have a `position` column - merging without dropping one
   silently created `position_x`/`position_y` and broke every downstream groupby with `KeyError:
   'position'`. Fixed by explicitly dropping draft_picks' copy and using season_stats' own charted
   position as authoritative (see `build_rookie_training_table`).
2. `load_current_depth_chart` naively dropped nflverse's `dt` (snapshot timestamp) column, not
   realizing the live depth-chart feed contains MANY repeated snapshots over time - this silently
   produced ~1000 duplicate rows per player instead of one. Fixed by explicitly keeping only the
   latest `dt` per pull.
3. Misread the depth chart schema: `pos_slot` looks like it should mean "starter slot" but actually
   distinguishes different depth-chart *columns* (e.g. separate X/Z/slot-WR tracks); `pos_rank` is
   the one that's the actual team-wide depth order (1 = starter). Caught by checking a real team's
   depth chart by hand (Arizona's WRs) before trusting either column - **worth doing this kind of
   spot-check on any new categorical/ordinal field whose name is not 100% self-evident.**
4. Historical `load_depth_charts()` uses a COMPLETELY different schema than the current live pull
   (`week`/`depth_team`/`depth_position` vs. `dt`/`pos_slot`/`pos_rank`) - not a bug exactly, but a
   real gotcha that shaped the design: depth chart is used ONLY as current-2026 informational context
   on the final board, never as a trained historical feature, since there's no consistent historical
   version of it to train on.

**Backtest results** (trained on seasons < 2025, evaluated against actual 2025 season-end results -
this is real, since 2025 already happened): Spearman rank correlation 0.71 (QB) to 0.79 (TE), top-24
hit rate 54% (WR) to 79% (QB). Meaningfully stronger signal than the weekly model's R² 0.2-0.4 - season
aggregates are much less noisy than single-week performance, so this framing is fundamentally more
tractable, as expected going in.

**Validated the 2026 board two ways**: (1) known-move spot checks - Stefon Diggs' `team_changed` flag
correctly caught all three of his real team changes (MIN→BUF 2020, BUF→HOU 2024, HOU→NE 2025); George
Pickens correctly shows his actual 2026 team (DAL, traded from PIT) on the final board. (2) compared
top 15 by VBD against FantasyPros' public consensus PPR redraft rankings (`load_ff_rankings()`,
`ppr-cheatsheets.php` page) - **12 of 15 overlapped** (Nacua, McCaffrey, Bijan, JSN, Jonathan Taylor,
Gibbs, ARSB, Chase, Chase Brown, etc.), a strong sanity check for a from-scratch model against expert
opinion.

**Known limitation, found via the consensus comparison (not swept under the rug)**: the 5 names in
FantasyPros' top 15 that we miss (CeeDee Lamb, Justin Jefferson, Drake London, A.J. Brown, Nico
Collins) ALL had a measurably weaker 2025 than 2024 (e.g. Jefferson: 18.2 → 11.9 PPR ppg/game).
**The model only conditions on the single most recent season**, so it fully extrapolates from a down/
injury year with no memory that these are proven elite talents - exactly the "buy low on established
talent" judgment human experts apply that a single-prior-year model structurally can't. This is the
single highest-value next improvement if this pipeline gets revisited: blend a WEIGHTED multi-year
history (e.g. recency-weighted average of the last 2-3 seasons) instead of only `season - 1`.

**Other things not yet done, roughly in priority order**: multi-year weighted history (see above,
biggest lever); no explicit age-cliff modeling beyond whatever the linear age coefficient learns
(RBs in particular decline faster/more discontinuously than a straight line captures); durability
heuristic only looks at last season, not a multi-year injury-proneness pattern; rookie averages are
implicitly conditioned on "played at least 1 game" (injured-all-year rookies who never suited up
aren't represented, so the true expected value of a draft slot is a bit lower than shown);
VBD/replacement level defaults to a standard 12-team 1QB/2RB/2WR/1TE/1FLEX league via CLI flags
(`--teams`, `--qb-slots`, etc.) - adjust per actual league format.

**How to run**: `uv run scripts/build_draft_rankings.py` (defaults: half-PPR, 2026, backtest against
2025, standard 12-team league). Output: `output/draft_rankings/draft_rankings_2026_half_ppr.csv`,
one row per player with `ppg_pred`, `games_est`, `total_points_pred`, `position_rank`, `vbd`, plus
current team/age/depth-chart-rank/roster-status context.

### 2026-08-09 — draft-rankings round 2: freshness fix + all known limitations addressed

Worked through every item from the previous entry's "not yet done" list, plus two new asks: cross-
check team data against a live source, and use injury data to discount performance during injury-
affected stretches. Backtest baseline going in (train < 2025, eval on actual 2025): Spearman QB 0.71/
RB 0.75/TE 0.79/WR 0.79. Order below is the order implemented, driven by urgency (a live bug found
during scoping) then the priority list from before.

1. **Team freshness (Sleeper cross-check)** - found BEFORE fixing anything: nflverse's `rosters.parquet`
   pull had **no 2026 row at all** for Stefon Diggs, who the user confirmed was released by NE in
   March 2026 and signed with WAS in the week before this session (2026-08-09). This is a real,
   live-wrong-right-now bug, not a hypothetical - nflverse's roster snapshot is periodic and lags
   real transactions. Fix: `apply_current_team_from_sleeper` in `season.py` prefers Sleeper's `team`
   field (a live fantasy platform that has to stay current), falling back to nflverse when Sleeper has
   no data; keeps both plus a `team_mismatch` flag rather than silently overwriting. Verified Sleeper
   correctly showed Diggs on WAS. **Bug found while validating this fix**: Sleeper and nflverse use
   different abbreviations for two teams (`ARI` vs `AZ`, `LAR` vs `LA`) - without normalizing first,
   6 of 7 flagged "mismatches" were false positives from abbreviation differences, not real moves.
   Also surfaced (unused until now) that Sleeper's cached player data includes current
   `injury_status`/`injury_body_part`/`depth_chart_order` - now carried onto the board as informational
   columns.
2. **Multi-year weighted history** (biggest lever from before) - `add_weighted_history_features`
   blends the last 3 seasons of every rate stat with 50/30/20 recency weights (renormalized for
   players with less history), replacing the single-`prev_`-season features in `POSITION_VET_FEATURES`.
   Directly fixed the specific gap found last round: Jefferson's `ppg_pred` went 10.02 → 11.78 (now
   ranked WR5, was previously off the board's top tier entirely), Nico Collins/Lamb/A.J. Brown all
   improved similarly. **BUT surfaced a new, related problem**: consensus overlap actually dropped
   12/15 → 8/15, because blending in a stronger season from a few years back also inflates AGING
   players whose decline is real/structural (McCaffrey, Barkley, Henry all climbed higher). Weighted
   history can't distinguish "mean-reverting from bad luck" from "declining because old" - that's
   exactly why age-cliff modeling (next) was reprioritized to immediately follow this, not treated as
   independent.
3. **Age-cliff modeling** - added `age_squared` (lets Ridge fit a general parabola) and
   `years_past_decline_age`, a position-specific hinge feature (zero until a player passes
   `DECLINE_AGE` for their position - RB 27, WR/TE 30, QB 38 - then grows 1-for-1), specifically to
   give the model an explicit signal to counteract weighted history's aging-player blind spot. Confirmed
   directionally: McCaffrey's `ppg_pred` dropped 16.22 (original single-season baseline) → 14.70 after
   both changes. Aggregate backtest was flat (expected - this is a narrow, targeted fix, not a broad
   accuracy lever).
4. **Multi-year durability** - `SEASON_STAT_COLUMNS` already included `games_played`, so
   `add_weighted_history_features` was already computing `wavg_games_played` as a side effect; just
   switched `estimate_games_played`'s input from `prev_games_played` (last season only) to
   `wavg_games_played` (recency-weighted multi-season). Nearly free, and it was the single biggest
   backtest mover of this round: RB spearman 0.738 → 0.766, TE 0.807 → 0.813 (hit rate 0.750 → 0.792),
   WR 0.793 → 0.808.
5. **Rookie survivorship bias** - `build_rookie_training_table` previously inner-joined draft picks to
   `season_stats`, silently dropping any drafted player who never recorded a single game (hurt all
   year, never made the 53-man roster, etc.) - meaning the historical round-by-position averages were
   quietly conditioned on "drafted AND played at least once." Fixed by anti-joining to find picks with
   no matching season, adding them back as explicit zero-production rows. Confirmed working: 248 of
   1,263 rookie-season rows (20%) are now zero-production, concentrated exactly where expected - late
   rounds (round 5-7 QB average dropped 5.59 → 2.15 ppg; round 1 barely moved, 13.73 → 13.20, since
   early picks rarely bust to zero games).
6. **Injury-aware week detection** - user specifically asked to use injury data to discount
   performance during injury-affected stretches, and to verify/enhance with web data on top of
   nflreadpy. Built `flag_injury_affected_weeks`: flags a player-week as injury-affected only when
   Questionable/Doubtful for the SAME body part in 2+ CONSECUTIVE weeks (deliberately not a single
   Friday game-status tag, which is normal/common and shouldn't suppress a whole season).
   `aggregate_healthy_season_stats` excludes those weeks from the RATE stats only (not games played/
   durability, which must reflect real games played) - wired into `add_weighted_history_features` via
   a new `healthy_season_stats` parameter that sources rate stats separately from durability.
   **Verification against real data found a genuine, honestly-reported gap, not a false confirmation**:
   searched for CeeDee Lamb's well-documented 2024 shoulder injury (per CBS Sports, played through an
   AC joint sprain from Week 9 to Week 16, ~7-8 weeks, before being shut down for the final two games).
   nflreadpy's OFFICIAL injury report only shows a designation in Week 11 ("Back," a different body
   part) and Week 17 ("Shoulder," Out) - weeks 12-16, where he was reportedly playing hurt, have NO
   report_status at all. Teams apparently don't keep re-listing an established, non-doubtful injury
   every week, so the official report captures acute "will they play" moments, not full "are they
   compromised" windows. Checked an alternative structured source (sicscore.com's per-player injury
   history) as a possible scraping target - it's unstructured narrative text, inconsistently formatted,
   partly paywalled - **not viable for reliable bulk scraping across hundreds of players/seasons**.
   **Decision: shipped the nflreadpy-based flag as-is, since it's real and catches SOME genuine
   multi-week injury stretches, but it's a conservative lower bound, not comprehensive - it will miss
   cases like Lamb's where a team doesn't keep re-tagging a known issue.** Didn't build a bespoke
   scraper given no viable bulk-structured source was found; revisit only if a better source turns up.

Net result of this round: RB/TE/WR backtest correlations improved meaningfully (driven mostly by
multi-year durability), a real live data-freshness bug got fixed, and every previously-known gap got
either fixed (survivorship, durability) or given an honest, evidence-based treatment (weighted history
+ age-cliff together, injury detection's real but partial coverage) rather than a superficial pass.

### 2026-08-09 — playoff-games bug fix

User asked why Kyren Williams ranked so high. Investigation found a real, confirmed bug (not just "he's
good"): `aggregate_season_stats` was counting BOTH regular season AND NFL playoff games (season_type
REG and POST) toward `games_played` and the per-game rate stats, without separating them. Kyren's team
(Rams) made deep playoff runs - his "2025 season" showed **20 games** (17 REG + 3 POST) instead of 17,
with playoff performance blended into his per-game averages. Confirmed this isn't a one-off: **2,281
player-seasons** in the full dataset have playoff games mixed in - any player whose team makes the
playoffs is affected, for any season in the dataset.

User's guidance on the fix: none of their leagues score fantasy through the NFL playoffs, so playoff
games should NOT be counted the same way as regular season games in the rate/durability stats - but
playoff participation is still informative (a team trusting a player with real January snaps says
something about role security/health/team quality) and shouldn't be discarded either.

Fix: `aggregate_season_stats` now filters to `season_type == "REG"` for `games_played` and all rate
stats (the numbers that feed `wavg_` blending and durability). Playoff performance is captured
SEPARATELY, not blended in: `made_playoffs` (0/1), `playoff_games`, `playoff_ppg` - added as
`prev_made_playoffs` alongside `prev_games_played` in `COMMON_VET_FEATURES` (single most-recent-season,
same treatment as games played, not part of the recency-weighted multi-year blend). `playoff_ppg` isn't
used as a direct model feature yet (NaN for the ~half of players whose team didn't make the playoffs) -
just exposed in `season_stats` if useful later.

Verified: Kyren's 2025 `games_played` now correctly reads 17 (was 20); his `playoff_ppg` trended up
year over year (7.5 → 12.85 → 17.77), an interesting real signal now preserved separately instead of
contaminating his regular-season rate. His board ranking dropped from VBD 94.44 (#6 overall) to 83.40
(#9 overall, RB5) - directionally correct: still a legitimately highly-ranked workhorse RB, just no
longer inflated by extra playoff games. Backtest correlations were roughly flat (QB 0.741→0.742, RB
0.766→0.765, TE 0.813→0.805, WR 0.809→0.804) - expected, since this is a correctness fix affecting a
specific subset of players (those on playoff teams), not a broad accuracy lever.

**Separately raised: why QB rankings look high (e.g. Josh Allen top-10 overall).** Diagnosed as a real
modeling-philosophy question, not a bug: top-12 QB median projection is ~289 points vs. RB ~220/WR
~187 (raw scoring volume from passing + rushing, especially for mobile QBs - `wavg_passing_tds_pg` and
`wavg_carries_pg` both carry real positive weight in the QB Ridge model). VBD does apply a much higher
replacement bar for QB (258 points, the projected QB12) than RB (144)/WR (135)/TE (115), but real-world
redraft ADP typically treats QB replacement level as even MORE generous than "12th best" (streaming/
matchup-based QB strategies are a viable, common strategy), which our fixed-roster-slot VBD formula
doesn't capture. **User wants to research/discuss actual draft strategy theory before deciding how (or
whether) to adjust QB VBD treatment - explicitly did not want a "blind conservative" fix applied without
that grounding first. No QB-related code changes made yet; this is the open thread for next steps.**

### 2026-08-09 — QB VBD: researched theory, tried a fix, caught and reverted a math error

Researched real draft-strategy theory before touching anything (per user's explicit instruction not to
apply a blind fix). Findings, with sources:
- [FantasyPros' VBD guide](https://www.fantasypros.com/2026/06/fantasy-football-draft-strategy-value-based-drafting-2026/):
  top-5 QB VORP typically runs **40-80 points** - even elite QBs create little surplus over replacement,
  because the position is deep/streamable.
- [sticktothemodel.com](https://sticktothemodel.com/blog/fantasy-football-vorp-explained-2025): explicitly
  anchors QB replacement level at **QB17** in a standard league, not the naive QB12 - reflecting that
  backup/streamed QB play is close enough in quality to a rostered starter that real managers stream
  matchups rather than roster a fixed QB1.
- [FantasyLife](https://www.fantasylife.com/articles/fantasy/elite-qb-fantasy-football-draft-strategy-josh-allen-is-the-one)/
  [Footballguys](https://www.footballguys.com/article/2026-fantasy-draft-strategy-guide-quarterbacks):
  rushing-upside QBs (Allen, Lamar, user separately cited Jayden Daniels 2024) form a real, legitimate
  separate tier - "QB is deep" doesn't mean "all QBs are equal," it means the DROP-OFF after the
  rushing-upside tier is shallow.

User confirmed this matched their read and said proceed. **First attempt was wrong, caught before
shipping as correct**: tried adding a `QB_STREAMING_DEPTH_MULTIPLIER = 1.4` to make QB's VBD
replacement rank deeper (12 → ~17, matching the QB17 anchor above) - shipped it, then verified against
the actual board and found QB VBD went UP (Allen 82 → 94), the opposite of the intended effect. Root
cause: this is a basic sign error, not a subtle modeling issue - `VBD = points(player) - points(replacement
rank)`, and since points strictly decrease as rank gets worse, a DEEPER replacement rank always means a
LOWER-scoring baseline, which makes the subtracted number smaller and VBD LARGER for every player above
that rank, regardless of curve shape. Deepening the rank cannot shrink VBD; only a SHALLOWER rank can.
**Lesson: when a formula has more than one plausible "more accurate" parameter change, walk through the
actual arithmetic sign/direction before shipping, not just the qualitative direction of the input.**

Reverted the multiplier entirely (not just set to 1.0 - removed the parameter, since it doesn't do
anything useful and would be a confusing no-op landmine for later). Checked what the naive, un-adjusted
QB12 formula actually produces on this project's own 2026 predictions: **top-5 QB VBD of 45.5-66.5**,
already squarely inside the 40-80 reference range cited above, with ZERO adjustment needed. The
underlying "QB is overvalued" concern from earlier in this session had already been substantially
resolved as a side effect of the playoff-games fix (which changed RB/WR total_points_pred, shifting
QB's RELATIVE position in the board even without touching QB directly) - by the time the math was
worked through, there wasn't actually a QB miscalibration left to fix. Final board: Josh Allen (first
QB off the board) sits at #13 overall, VBD 77.11 - a QB1-in-a-tier-of-his-own outcome consistent with
the rushing-QB-premium theory above, with no QB inflated into the top tier.

`compute_vbd`'s docstring now records this (both the reference numbers AND the reverted/wrong approach)
so a future session doesn't re-attempt the same backwards fix.

### 2026-08-09 — playoff bug follow-up: touches, vacated opportunity, age-cliff recalibration

User flagged the playoff-games fix wasn't the whole story on McCaffrey, plus wanted empirical research
on RB workload ("300+ touch curse" theory) and offseason team-context signals (coaching changes,
vacated targets - specifically cited the Packers losing Dontayvion Wicks (traded) and Romeo Doubs
(signed with NE) as a concrete example). Investigated before building anything, per established pattern.

**Diagnostic: why McCaffrey specifically looked wrong.** His `wavg_ppg` was being dragged down by
blending in his 2024 injury-wrecked season (4 games, 10.1 ppg) at 30% weight, even though his very next
season (2025: 17 games, 21.5 ppg, 413 touches) already demonstrated full recovery - the weighted-history
scheme has no way to know a bad year was a KNOWN, EXPLAINED, already-resolved injury rather than a
normal decline. Compounding this, the (now-reverted, see below) age/age² terms were cutting another
~3+ points/game. Both mechanisms were working against him simultaneously.

**Empirical research: RB touch volume ("300+ touch curse").** Built from this project's own 2010-2024
training data (not folklore): RB PPG decline the following season is fairly stable (-12% to -14%) from
150 up through 349 touches, but ACCELERATES sharply past 350 touches (-21.9%) - a real cliff, not a
smooth trend, and it holds even controlling for age (24-28 prime-years-only subset shows the same
acceleration, so it's not just an age proxy). Caveat: some of this is plausibly regression-to-the-mean
(a 300+ touch season is often a career year), but that doesn't matter for prediction purposes - the
pattern is real and useful either way. **McCaffrey himself is actually an outlier/exception to this
pattern**: went UP after 326 touches (2018→2019: 20.75→25.8 ppg) and UP again after 329 touches
(2022→2023: 18.5→22.4 ppg) - his one real decline (2023→2024) tracks to specific documented injuries
(Achilles, PCL), not a generic touches effect.

**Built `touches_over_150`/`touches_over_350` hinge features** (RB-only - `RB_VET_FEATURES`, not
WR/TE, which never approach these touch totals) from `prev_touches` (single most-recent season, NOT
blended across years - matches the single-season-lookback shape of the research). Verified the fitted
coefficient: `touches_over_350` came back negative (-0.03) as expected, `touches_over_150` slightly
positive (+0.01) - matches the research shape (flat-to-positive 150-350, genuinely negative only past
350). RB backtest improved (Spearman 0.766 → 0.771).

**Built `compute_vacated_opportunity`**: for every team/season, sums the PRIOR season's per-game usage
(targets/carries/routes run) of players who were on that team last season but aren't this season -
departed via free agency/trade/retirement/release. A team-level "how much opportunity is up for grabs"
signal, not a prediction of who specifically absorbs it. Fully systematic - built from `rosters` +
`season_stats`, which the project already had, no new data collection needed. **Verified against the
Packers case exactly as described**: Doubs (5.3 targets/game) and Wicks (3.5 targets/game) both
correctly captured as departed, totaling 11.2 vacated targets/game for GB in 2026. Small backtest
improvement (RB/TE/WR all up slightly; doesn't apply to QB).

**Age-cliff recalibration - found and reverted a second thing along the way.** Diagnosed via an
isolated-curve check: the fitted age-term contribution swung ~28-30 points across the RB age range
(22→32), while the ACTUAL empirical ppg-by-age in this project's training data is close to FLAT (age
22 avg 7.8 ppg vs. age 33 avg 6.5 ppg - no clean monotonic decline in the raw data at all). Root cause:
`age`, `age_squared`, and `years_past_decline_age` are three highly correlated features, which let
Ridge produce large, unstable coefficients that partially canceled out in-sample but distorted
predictions at the sparse age-30+ tail (46 training rows at 31, 15 at 33). **Fix: removed `age` and
`age_squared` entirely, kept only `years_past_decline_age`** (the single well-motivated, position-
calibrated hinge). User then asked to also account for "elite players decline at a lesser cliff" (a
real, documented pattern) - tried an interaction term `years_past_decline_age * wavg_ppg` to let the
penalty scale down for high-quality players. **This came back with the WRONG sign** (penalized
elite-and-aging players MORE, not less) and made McCaffrey rank WORSE (VBD 55.95 → 40.58), not better -
reverted immediately rather than shipped on a result moving the wrong direction. Likely cause: the
"old AND elite" cell of the training data is tiny (very few RB-seasons combine age 30+ with elite
production), so the interaction coefficient was probably fitting noise in that sparse corner. Full
detail preserved in `add_age_curve_features`'s docstring for anyone revisiting this - it needs either
much more data at that intersection or a model family that handles sparse interactions better than
Ridge, not another attempt at the same linear interaction.

**Net effect on the aging-elite-RB problem**: even without the interaction term, just removing the
unstable age/age² polynomial fixed most of it. Final state: McCaffrey RB13 (VBD 54.24), Henry RB7
(VBD 87.11, at age 32.7!), Barkley RB9 (VBD 80.15) - all landing in sensible ranges instead of being
crushed. Small aggregate backtest cost (RB Spearman 0.771 → 0.764 after removing age/age² - the more
complex version fit the bulk of in-sample data slightly better even though it behaved implausibly at
the tail) - a deliberate robustness-over-marginal-fit tradeoff, judged worth it given the tail behavior
was the actual problem being reported.

**Coaching data - scoped, not yet built.** User wants a maintained dataset covering: HC/OC lineage
(what offenses new coaches previously ran), a quality ranking for those offenses, and run-scheme
classification (zone vs. man/gap) with RB scheme-fit. Investigated feasibility before committing:
- **HC lineage is buildable now** - `load_schedules()` has `home_coach`/`away_coach` for every game,
  already cached historically + 2026. No new data collection needed.
- **OC lineage has NO structured source anywhere** - schedules only tracks head coaches. Confirmed
  needs manual research/curation, matching the user's own conclusion.
- **Scheme classification (zone vs. man/gap) has NO free structured source.** Checked play-by-play
  directly: `run_location`/`run_gap` exist but are DIRECTIONAL charting (left/middle/right,
  end/guard/tackle - where the run went), not BLOCKING-SCHEME classification (how the line blocked).
  True scheme data is the kind of thing PFF/Sports Info Solutions charts and sells; not public.
  **User decided: skip scheme for now, build coaching lineage + quality first.**
- User wants the coaching dataset built as a maintained data file (not a live-queryable source),
  updated each offseason. Not yet built - next task.


### 2026-08-09 â€” coaching dataset built (HC automated, OC hand-researched)

**Head coach lineage: fully automated, no manual work needed.** `build_head_coach_history` reshapes
`schedules`' `home_coach`/`away_coach` (one row per game, already cached 2010-2026) into one row per
team per season. Confirmed nflreadpy's 2026 schedule data ALREADY has accurate current coaching info
baked in (Minter at Baltimore, Monken at Cleveland, McCarthy at Pittsburgh - all matched independent
web research) - no manual verification needed for this piece at all. Gotcha found along the way: the
cached `schedules.parquet` only covered 2010-2025 (pulled with the historical `--seasons` range, not
the current draft season) - fixed `pull_data.py` to include `--current-season` in the schedules pull
too, same pattern already used for rosters/draft_picks.

`add_head_coach_features` adds `new_head_coach` (1/0) and `new_hc_prior_team_ppg` (the incoming
coach's own team's offensive output the season before, via the new `compute_team_offensive_output` -
average combined PPG across all of that team's QB/RB/WR/TE, an objective proxy computed from data
already in the pipeline, not a subjective rating). Verified `new_head_coach` against every confirmed
2026 change: Baltimore (Henry), Cleveland (Fannin), Las Vegas (Jeanty), Pittsburgh (Metcalf), Tennessee
(Pollard) all correctly flagged 1; Denver (Bo Nix) correctly flagged 0 since only their OC changed, not
HC - the feature correctly distinguishes the two. Added to `COMMON_VET_FEATURES` (real historical
coverage back to 2010, so genuinely trainable, unlike OC below). Small backtest improvement (QB 0.729
-> 0.731, WR 0.795 -> 0.797).

`new_hc_prior_team_ppg` came back 0.0 for every 2026 example checked - investigated and confirmed this
is CORRECT, not a bug, for two different reasons: (1) Mike McCarthy's last HC job on record was Dallas
in 2024, not 2025 - he had a year out of the league before Pittsburgh hired him for 2026, so the
immediate-prior-season lookup correctly finds nothing (a real, narrow limitation: this only catches
back-to-back HC transitions, not "returned after a year away"). (2) Klint Kubiak (new Raiders HC) was
never a head coach anywhere before 2026 - his whole career was as an OC/assistant (Minnesota, New
Orleans, Seattle), so there's genuinely no HC-level history to find, which is exactly the coverage gap
that motivated building the separate OC dataset below. Also found a spelling error in nflreadpy's own
schedule data ("Klint Kubliak") - an upstream data quality quirk, not something to fix on our end.

**OC lineage: no structured source exists anywhere (confirmed again), built as a hand-researched,
maintained CSV instead** (`data/coaching/offensive_coordinators_2026.csv`, 32 rows). Sourced from
Wikipedia's "List of current NFL offensive coordinators" page (fetched 2026-08-09) - cross-checked
against independent research and it agreed exactly on the one case with strong independent
confirmation (Las Vegas: Andrew Janocko is the actual OC, not Klint Kubiak, who's HC - matches earlier
finding). Columns: team, offensive_coordinator, previous_team, previous_role, is_internal_promotion,
source_note. `add_offensive_coordinator_context` merges this onto the board as INFORMATIONAL columns
only, NOT a trained model feature - this file only has one season of coverage (OC history can't be
reconstructed retroactively without redoing this research for 15 years of staffs, which wasn't
attempted), so there's nothing to train on yet. `oc_prev_team_ppg` is computed (via the same
`compute_team_offensive_output` used for HCs) only for the 5 cases where `previous_role` was explicitly
"offensive coordinator" of another identifiable NFL team (Baltimore/Doyle, NYG/Nagy, Detroit/Petzing,
Atlanta/Rees, Tampa Bay/Robinson) - verified Detroit's Drew Petzing (from Arizona's OC job) correctly
shows 5.02, while Las Vegas's Janocko (a QB coach, not an OC, in his prior job) correctly shows NaN.
Two rows flagged in the CSV's own source_note as worth double-checking (Green Bay's Stenavich may have
already been OC the prior season internally; Arizona's Hackett's listed prior role, "defensive
analyst," is an unusual path into an OC job and is worth verifying) - flagged rather than silently
trusted, since this whole file rests on a single AI-summarized web source.

**Maintenance note for future seasons**: `offensive_coordinators_<season>.csv` needs a fresh version
researched each offseason (the loader in `build_draft_rankings.py` looks for
`data/coaching/offensive_coordinators_{draft_season}.csv` and skips this step entirely if missing, so
forgetting to update it fails soft, not hard). As more seasons accumulate, this could eventually become
a real trained feature the way `new_head_coach` already is - not there yet with just one year of data.



### 2026-08-09 â€” snap-share trend and contract/investment signal

User asked to dig into in-season snap-share trajectory (not just season totals), using Kyren
Williams/Blake Corum's 2025 LA Rams backfield as an explicit test case, plus a "pay signal" for
role security (Courtland Sutton as the example), and to verify two specific offseason moves
(Montgomery traded to Houston/replaced by Pacheco; Gibbs' new contract).

**Verified all cited facts before building anything**: confirmed via web search that Detroit traded
David Montgomery to Houston (for OL Juice Scruggs + 2026 4th/2027 7th) and signed Isiah Pacheco to a
modest 1-year, $1.81M "prove it" deal as the replacement - exactly as described, and a great combined
test case since it pairs a real snap-competition scenario with a real contract-investment disparity.

**New data pulled**: `load_snap_share` (weekly offensive snap %, 2012+) - required a crosswalk since
`load_snap_counts()` only has PFR-style IDs, not gsis_id; verified a 99.8% match rate via
`load_players()`'s pfr_id<->gsis_id mapping before relying on it. `load_contract_history` - explodes
`load_contracts()`'s nested `season_history` field into one row per player per year with `cap_percent`
(that year's actual cap hit as a share of the total cap - already comparable across seasons, and
reflects real contract structuring like backloaded cap hits, not just the announced deal terms).

**Snap-share trend** (`compute_snap_share_trend`): first-half (weeks 1-9) vs second-half (weeks 10-18)
average offense_pct, REG season only. Validated directly against the user's test case before wiring
into the model: Kyren Williams 74.6% -> 63.9% (trend -10.5pp), Blake Corum 24.3% -> 33.4% (trend
+9.2pp) - confirms the user's observation was real, not just a vibe. Added `prev_snap_share_trend` and
`prev_snap_share_level` (single most-recent-season lookback, not blended - in-season momentum is
inherently a recent-trajectory signal) to `SKILL_VET_FEATURES` (RB/WR/TE). RB backtest improved
(Spearman 0.768 -> 0.772). Final 2026 board correctly shows Kyren at -0.105 trend / Corum at +0.092 -
Kyren still comfortably RB6 (VBD 88.68) since his snap floor is still clearly majority-share even
after the decline, Corum still well below replacement (VBD -39.96) since even a growing role tops out
around 33% - the model captures the DIRECTION correctly without overreacting to a committee back who's
still clearly the backup.

**Contract/investment signal** (`add_contract_signal_features`): `cap_percent` for the season being
predicted. **Found and fixed a real design error before it shipped wrong**: initially built this the
same lagged way as touches/games_played (`prev_` style, season-1 lookback) - but caught it immediately
when Jahmyr Gibbs' newly-signed record RB contract showed only 0.02 (his OLD rookie-scale cap hit),
since the lookup was grabbing 2025's contract to predict 2026, one year stale. Contracts are
fundamentally different from performance stats: a contract is signed BEFORE the season and is fully
known at prediction time (same as current team or a new head coach), not something that only exists
after the season is played - lagging it was backwards. Fixed to look up the CONTEMPORANEOUS season
(target season itself, not target season - 1). Verified: Courtland Sutton correctly shows 0.05 (his
real 2025 cap_percent from `load_contracts`), Gibbs correctly shows 0.018 for 2026 - still modest
DESPITE the record contract, because big NFL deals are typically back-loaded for cap management (his
own contract's `season_history` shows 2026 at 0.018 ramping to 0.044 by 2027) - a real, honest
structural fact, not a bug. Pacheco and Montgomery (post-trade, contract unchanged) both correctly show
~0.01, consistent with their low-investment/replaceable framing. Added as `cap_percent` in
`COMMON_VET_FEATURES` (applies to all positions, matching the Sutton/WR framing). QB backtest improved
most (Spearman 0.731 -> 0.736) - plausibly because QB1 job security/investment is an especially clean,
strong signal (backup QBs rarely get real snaps regardless of recent form, so "is this guy actually the
guy" matters a lot).

**Lesson worth keeping in mind for future single-season-lookback features**: not everything that looks
like a "prev_" feature actually IS one - the test is whether the underlying fact only becomes knowable
AFTER the season (performance stats: lag it) or is already decided BEFORE the season starts (contracts,
coaching, current roster: don't lag it, use the target season itself).



### 2026-08-09 â€” snap-share trend: progressive weighting instead of a hard cutoff

User feedback on the snap-share trend feature: don't use a blunt first-half/second-half split -
weight weeks progressively, with games closer to the end of the season counting more.

Replaced `compute_snap_share_trend`'s two-bucket design (mean of weeks 1-9 vs mean of weeks 10-18)
with a continuous recency-weighted average: each week's `offense_pct` is weighted by its own week
number (week 17 counts ~17x as much as week 1), computed as `sum(week * offense_pct) / sum(week)`.
`snap_share_trend` is now the weighted average minus the plain (unweighted) season average - positive
means the recency-weighted view sits above the flat average (role grew), negative means below (role
shrank) - same interpretation as before, no longer dependent on an arbitrary cutoff week.

Re-validated against the same Kyren Williams/Blake Corum 2025 test case: weighted average 65.5% vs
plain average 68.3% for Kyren (below flat average, correctly negative trend, -0.028); weighted 31.4%
vs plain 29.1% for Corum (above flat average, correctly positive trend, +0.023). Same direction as the
two-bucket version, smaller magnitude (expected - measuring a different quantity, weighted-vs-flat
rather than second-half-vs-first-half), smoother/more principled without a cutoff-week decision to
defend. Backtest was flat to a hair lower (RB 0.772 -> 0.772, TE/WR/QB within noise) - a genuine
"equally accurate, more defensible methodology" outcome, not a clear accuracy win, reported honestly
rather than oversold. 2026 board: Kyren stays RB6 (VBD 88.92, was 88.68), Corum stays deep on the
board (VBD -41.37, was -39.96) - materially unchanged, as expected for a refinement to how an existing
signal is computed rather than a new signal entirely.



### 2026-08-09 â€” Strength of schedule as a trained feature, plus a team-code bug it surfaced

Added `sos_pts_allowed_pg` to COMMON_VET_FEATURES (all positions): for each team/season/position, the
average fantasy points that season's ACTUAL opponents allowed to that position in the PRIOR season,
weighted naturally by how many times each opponent is actually played (a division rival faced twice
contributes two rows to the average, not one). Built from three new functions in season.py:
`compute_defense_strength` (team's own points allowed per game by position, regular season only),
`compute_strength_of_schedule` (each team's real schedule joined to opponents' prior-season defense
strength), `add_strength_of_schedule_features` (merge onto a training/prediction table by
team+season+position). User explicitly chose "trained feature" over "display-only" and "natural
frequency weighting" over an artificial division-game multiplier.

Unlike snap-share-trend/contract signal (which need the player's own prior-season history), SOS only
needs team+season+position, so it applies to rookies too - `project_rookies` output already carries
team/position/season, so rookie_board gets a real SOS merge rather than a hardcoded placeholder.

**Bug found while wiring this up: team codes are NOT consistent across nflreadpy's own tables.**
`load_schedules`/`load_weekly_stats`/`load_players`(Sleeper) all use the standard modern codes (ARI,
LA, LAC, LV, ...), but `load_rosters`'s 2026 snapshot specifically returns "AZ" for Arizona (every
past season still says "ARI"), and `load_draft_picks` uses an entirely different 3-letter scheme
(GNB, KAN, LVR, LAR, NOR, NWE, SDG/SD, SFO, STL, TAM) plus stale pre-relocation codes (OAK, STL) for
historical picks. A prior fix (`SLEEPER_TEAM_CODE_FIXES = {"ARI": "AZ", "LAR": "LA"}`) had patched
this exactly backwards - remapping Sleeper's already-correct "ARI" to match rosters' outlier "AZ",
rather than fixing rosters to match everyone else. First real-world symptom: every 2026 Arizona
Cardinals skill player (McBride, Harrison Jr., Wilson, Allgeier) silently got a null SOS, and every
2026 rookie got a null SOS (their team came from draft_picks' 3-letter codes, which matched nothing).

Fixed at the source in `data.py`: a `TEAM_CODE_FIXES` map normalizes `load_roster_info` and
`load_draft_pick_capital` output to the standard codes right after pulling, so every downstream
consumer sees one consistent set. `SLEEPER_TEAM_CODE_FIXES` in season.py corrected to `{"LAR": "LA",
"OAK": "LV"}` (Sleeper's raw feed already uses "ARI" correctly - no fix needed there). Re-pulled
rosters.parquet/draft_picks.parquet after the fix. This also means `team_changed`/`new_head_coach`/
depth-chart merges for Arizona and for any rookie were silently degraded before this fix, not just
SOS - worth keeping in mind if past Arizona/rookie-specific output ever looked off.

Also moved the SOS merge in build_draft_rankings.py to AFTER `apply_current_team_from_sleeper`
(rather than relying on the copy computed inside `build_prediction_features`, which necessarily runs
on the pre-Sleeper-correction team) - a player whose nflverse roster snapshot is stale (e.g. still
shows an old team after a free-agent signing) now gets SOS for their real, Sleeper-corrected team
instead of a stale or missing one. Confirmed against the Stefon Diggs case already documented in
`apply_current_team_from_sleeper`'s docstring (nflverse still shows him on NE, Sleeper correctly has
WAS) - he now gets WAS's SOS, not NE's or none at all.

Validated with a concrete real example: Las Vegas plays AFC West rivals Denver, Kansas City, and the
Chargers twice each in 2026, and those three teams were the #1, #5, and #7 toughest run defenses
(fewest fantasy points allowed to RBs) in 2025 - accordingly LV comes out with the single toughest
2026 RB strength-of-schedule of any team (19.02 pts allowed/game, next-toughest CAR at 19.20).
Directionally correct and traceable back to real per-team defensive performance, not an artifact.

Backtest effect was flat: QB 0.735 -> 0.737, RB 0.772 -> 0.772, TE 0.807 -> 0.807, WR 0.796 -> 0.796
(Spearman rank correlation, 2025 holdout) - reported honestly rather than oversold. SOS is a small,
second-order signal relative to a player's own opportunity/talent, which is expected; it's kept as a
trained feature (per the user's choice) on the theory that it should help more in tighter individual
rankings than it moves aggregate rank-correlation metrics, and because a genuinely bad remaining
matchup slate (as with LV skill players in 2026) is a real, checkable signal a human drafter would
also want visible.

Noted but NOT fixed (out of scope for this round, doesn't affect any real draftable player): ~70
veteran free agents (Tyreek Hill, Nick Chubb, DeAndre Hopkins, etc.) have no current team in EITHER
nflverse rosters or Sleeper as of 2026-08-09, so they correctly get a null SOS (nothing to compute it
from) - expected, not a bug. Separately, a handful of very-late-round/UDFA 2026 rookies with no
gsis_id (Carson Beck, Colbie Young, De'Zhaun Stribling, Deion Burks, Joe Royer, Nicholas Singleton,
Oscar Delp) appear as 12 duplicate rows each in the board, all with deeply negative VBD (-50 to -224,
irrelevant for drafting) - pre-existing, unrelated to this round's changes, worth a real fix later but
not touched here.



### 2026-08-09 â€” Team offense projection summary, and a real duplicate-row bug it caught

Added `build_team_offense_summary` (season.py): rolls the final per-player board up to one row per
team - total projected fantasy points across every rostered QB/RB/WR/TE, plus the same total as
points-per-game (total / 17). A straight aggregation of predictions already on the board (each
player's own total_points_pred already reflects their realistic role, so low-usage backups
contribute little without needing to be filtered out by hand), not a separately trained model.
Written to `output/draft_rankings/team_offense_projection_{season}_{scoring}.csv` alongside the
existing player board. 2026 top offenses in half-PPR fantasy-point terms: LA (92.2 ppg), BUF (89.0),
DEN (88.7), SEA (83.1), PHI (82.8); bottom: MIA (45.7, well below #31 IND at 62.9), GB (58.5), IND.

While building this, found and fixed the exact cause of the 12x-duplicate-row bug flagged as
unresolved in the previous entry (Carson Beck, Colbie Young, etc.): `current_depth_chart.parquet` has
12 rows with a null `gsis_id` (players nflverse's live depth-chart feed couldn't crosswalk to a real
ID), and `board.merge(depth, on="player_id", how="left")` was matching every board row with a null
`player_id` (the UDFA rookies with no draft-pick gsis_id) against ALL 12 of those null rows - pandas
merge treats NaN as matching NaN, so a left-side null key fans out across every null key on the right
rather than failing to match. Fixed by `.dropna(subset=["gsis_id"])` on `depth` before the merge, same
pattern already used for the Sleeper players merge. Board size dropped from 762 to 685 rows (removed
exactly 77 = 7 affected players x 11 extra copies each), confirming the fix. Worth remembering
generally: any `how="left"` merge on this project's `player_id`/`gsis_id` columns needs the
right-hand table's null-id rows dropped first, since several source tables (depth chart, contract
history before its own explicit dropna, snap share before its crosswalk) carry a handful of
unmatched-ID rows and a left key of NaN will silently multiply against all of them.



### 2026-08-09 â€” VBD accuracy research (item #3: risk weighting) - null result on discounting, real fix on durability bias

User asked for research on how VBD should be weighted more accurately, in three prioritized parts:
#3 risk/variance adjustment, #2 man-games replacement depth, #1 empirical flex-slot allocation.
Started with #3. This became a long, honest investigation that ended up rejecting the original idea
(discount VBD for volatile players) and shipping a different, better-supported fix instead.

**Tested whether scoring-rate volatility predicts a shortfall vs. our own point estimate** (i.e. is a
"risk-adjusted VBD" discount actually justified, or would it just punish boom players). Computed a
combined coefficient-of-variation score (games played + ppg, trailing up to 4 seasons) and correlated
it against 2025 backtest residuals (actual ppg - predicted ppg): essentially zero (Pearson -0.03,
Spearman -0.01), no clean pattern by quintile either. Christian McCaffrey was the concrete
counterexample: one of the highest volatility scores in the whole 2025 test set, yet beat his
projection by +8.3 ppg. **Conclusion: a blanket volatility discount is not empirically supported and
would misprice exactly the boom-or-bust players a risk-seeking drafter wants** - this directly matches
the user's explicit "we don't draft scared, we draft for upside" framing, now with data behind it, not
just philosophy. No VBD discount was shipped.

**User specifically flagged Christian McCaffrey dropping out of the 2026 top 12 and asked for
walk-forward backtesting (not a single holdout) to confirm whether this is right.** Built a proper
walk-forward backtest (train on everything before season T, predict T, for every T from 2018-2025) -
first time this project has validated across many seasons instead of one. Aggregate model stability
looked fine (RB Spearman 0.704 +/- 0.048 across 8 seasons). But pulling McCaffrey's predicted-vs-actual
RB rank in every testable season surfaced a real, repeated pattern:

| test season | predicted RB rank | actual RB rank | context |
|---|---|---|---|
| 2018 | 11 | 2 | underrated |
| 2019 | 3 | 1 | close |
| 2020 | 1 | 44 | overrated (unforeseeable injury) |
| 2021 | 11 | 34 | mild overrate |
| **2022** | **30** | **2** | **massively underrated, coming off a down year** |
| 2023 | 8 | 1 | underrated |
| 2024 | 1 | 63 | overrated (unforeseeable Achilles/PCL) |
| **2025** | **27** | **1** | **massively underrated, coming off the 2024 injury year** |

Two of eight testable seasons show the model burying him at RB27-30 right after a down/injury year,
both times followed by a #1-2 overall finish. Not noise - a repeatable pattern in exactly the scenario
the user asked about.

**User's follow-up (mid-investigation): explicitly asked to also test the injury-risk hypothesis
itself, warning against "drafting scared."** Ran the actual test rather than assuming either direction:
pooled `games_resid = actual_games_played - games_est` across all 8 walk-forward seasons (leak-safe -
games_est built only from data before the target season) and checked whether players coming off a
short season (`prev_games_played < 10`) are UNDER- or OVER-estimated by the current heuristic:

- Recent-injury cohort (n=1,271 pooled player-seasons): mean games_resid = **+1.37** (underestimated -
  they play MORE than the model expects)
- Rest of the population (n=2,242): mean games_resid = -1.50 (mildly overestimated, normal unpredictable
  in-season risk that hits everyone)
- Split further: chronic (bad season AND the one before it) = **+1.32** underestimate; one-off (bad
  season only) = -0.13 (already fine). Severity: near-wipeout (0-4 games) = **+2.60** underestimate;
  moderate (5-9 games) = +0.51.

Every cut of this pointed the same direction: **the model currently discounts recent-injury players
MORE than the data supports, and the miscalculation gets WORSE (not better) the more severe/chronic the
injury history looks** - the opposite of what "draft scared" intuition would predict. This is now data,
not just philosophy, backing the user's stated draft strategy.

**Shipped fix**: `estimate_games_played` (season.py) now adds a bounded bounce-back correction when
`prev_games_played < RECENT_INJURY_THRESHOLD` (10), sized by how many games were missed:
`correction = max(0, BOUNCE_BACK_INTERCEPT + BOUNCE_BACK_SLOPE * games_missed)`, clipped so it only ever
adds durability credit, never subtracts. Calibrated on 2018-2022 walk-forward data, validated
out-of-sample on 2023-2025 (never seen during calibration) before shipping - same discipline as the
touch-volume-cliff research: recent-injury cohort mean games_resid went from +1.28 (biased) to -0.13
(well-centered) on validation data, and the downstream backtest was flat-to-positive across every
position/season tested, no regressions. Final constants refit on the full 2018-2025 pooled dataset
after validation confirmed the approach generalizes. 2025 holdout backtest (the one used for the
board's headline numbers): QB 0.737->0.722 (small give-back), RB 0.772->0.779, TE 0.807->0.806 (flat),
WR 0.796->0.803 - net positive.

Concrete 2026 board effect: real, traceable, sensible beneficiaries - Tyreek Hill (2025 ACL tear),
Malik Nabers, Jayden Daniels, Joe Burrow (2025 calf), Garrett Wilson, Anthony Richardson, Austin Ekeler,
James Conner, Najee Harris all get bounded durability credit for a real 2025 injury-shortened season.
**Christian McCaffrey's own 2026 number was deliberately left unchanged** - his 2025 was a full healthy
17-game season, so `prev_games_played = 17` and the correction correctly does not fire for him at all;
his games_est (12.9) is still being pulled down by 2024's 4-game Achilles/PCL season sitting at 30%
recency weight, two seasons back rather than immediately prior.

**Explicitly tested and rejected fixing THAT pattern too** (old injury 2 seasons back + healthy season
immediately before - McCaffrey's exact current setup), rather than inventing a fix just to move one
named player. Same calibrate/validate methodology: full pooled cohort n=153, calibration-set mean
games_resid = -0.24 (t-test p=0.58), validation-set mean = -0.36 (p=0.57) - both statistically
indistinguishable from zero, with huge variance (std ~4.2-4.9 games) either way. **No correction shipped
for this pattern** - the data doesn't support one, and building one anyway would repeat the exact
mistake already made and reverted earlier in this project (the age x elite-interaction term, fit on too
sparse a data intersection to trust - see the 2026-08-09 age-cliff entry). McCaffrey stays at RB10 /
#15 overall (VBD 74.38) on the current board; this is a live, second-guessable modeling limitation, not
a bug, and is honestly not improvable with the data currently available.

**Net conclusion on item #3**: the "risk-adjusted VBD" idea as originally scoped was rejected by
evidence (twice - both for scoring-rate volatility and for the McCaffrey-specific old-injury pattern),
which is itself the correct, honest outcome of "let's check before we ship." The one real, generalizable
bias that DID survive out-of-sample validation (recent-injury durability underestimation) was fixed at
its actual mechanical source (`estimate_games_played`), not bolted on as a VBD-level discount - a
narrower, more defensible, better-tested change than what was originally proposed. Next: #2 (man-games
replacement depth) and #1 (empirical flex-slot allocation), per the user's stated priority order.



### 2026-08-13 â€” VBD refinement (man-games depth, empirical flex split), injury-ding investigation (null result), rookie curve fix

User's stated priority order from the prior session's VBD research ("#3 then #2 then #1") continued: #3 (risk weighting)
was already shipped previously; this session did #2 (man-games replacement depth) and #1 (empirical flex-slot
allocation), plus two new asks: stop over-penalizing previously-injured players, and fix rookie touch projections
(specifically flagged: Jeremiyah Love and Jadarian Price "should not be going next to each other").

**#2 - man-games replacement depth.** The static `teams*slots` replacement rank assumed exactly that many players
are needed all season. Measured directly from `season_stats` (2010-2025): for each season, took the top
`teams*slots` players at each position by realized total points and averaged what fraction of a 17-game season
they actually played. Even "good enough to matter" players miss real time - RB availability ~90% (2016+: 89.9%),
WR ~92%, TE ~91%, QB ~95%. `MAN_GAMES_DEPTH_MULTIPLIER` in `compute_vbd` (season.py) is `1/availability` per
position: QB 1.06, RB 1.11, TE 1.10, WR 1.08 - RB deepens the most, matching its well-known injury volatility.
Deliberately NOT the much larger (3-5x) ratio you'd get by counting every player who ever had one boom week in
the starter tier across a season (tested and rejected first - that conflates real rostered depth with one-off
waiver flukes and would blow the replacement bar out to an implausible depth).

**#1 - empirical flex-slot allocation.** Previously a flat 45/45/10 RB/WR/TE rule of thumb. Measured empirically
instead: for every REG-season week 2010-2025, locked in the top `teams*slots` players at each of RB/WR/TE by that
week's realized points as dedicated starters, then tallied the position of the next `teams*flex_slots` best
remaining players (who'd actually fill the flex spot that week). Real result diverges sharply from the old
assumption: WR takes ~79% of flex value (2016+), RB ~16%, TE ~4-5% - WR stays productive much deeper into the
player pool (a WR40 can still post a real week) while usable RB/TE production falls off a cliff right after the
dedicated starter slots. `FLEX_ALLOCATION` in season.py now uses `{"RB": 0.16, "WR": 0.79, "TE": 0.05}`. Net
effect: this SHRINKS RB's flex credit (fewer effective bodies count toward RB's replacement rank, which lowers
the rank and evenly raises every RB's VBD) rather than granting it a near-equal share - consistent with RB being
the scarcer, more front-loaded redraft position, and with why RBs go early in real drafts (so few remain useful
past the position's top).

**Injury-ding investigation: honest null result, no new correction shipped.** User's concern: "the model is
slightly hallucinating and really dinging guys too much that have been hurt." Tested this properly rather than
assuming either direction, extending the walk-forward methodology from the prior session's durability work:
- Re-tested the ALREADY-SHIPPED bounce-back correction (from last session) for a "durable-before" subgroup
  (healthy >=14 games in BOTH of the two seasons before a recent injury - i.e. a clean one-off injury, not a
  chronic pattern): n=85, mean games_resid = -1.035 (p=0.059) - if anything the CURRENT correction trends
  slightly GENEROUS for this subgroup already, not stingy. Not significant enough to adjust either direction.
- New test: walk-forward re-trained the actual Ridge PPG models for every test season 2018-2025 and checked
  whether the RATE prediction itself (not just durability) is biased for players coming off a short season
  (`games_t1 < 10`). Aggregate recent-injury cohort (n=1,271): mean ppg_resid = **-0.303** (p=0.0015) - the
  model actually OVER-predicts this cohort's scoring rate on average, the opposite of "dinging too much."
- Specifically isolated whether ESTABLISHED/elite talent (best healthy-season ppg in the 3 seasons before the
  injury, among seasons with >=10 games played) shows the pattern the user suspected: with n=79 in the elite
  (14+ ppg) tier, mean ppg_resid = +0.091 (p=0.880) - statistically indistinguishable from zero. An earlier,
  smaller cut (n=36) had hinted at a positive bias here, but washed out to noise with a properly-powered sample.
- **Conclusion: walk-forward testing does not support a broad "recently-injured players get under-projected"
  bias, for durability OR for scoring rate, at any talent tier tested.** No correction shipped - matches this
  project's established discipline (see the reverted age x elite interaction, and the McCaffrey-old-injury test
  from last session) of not shipping a fix the data doesn't support, even when the underlying concern is
  reasonable. The one real, previously-documented gap that remains (and IS a plausible source of the user's
  impression) is unchanged from before: `flag_injury_affected_weeks` only catches OFFICIALLY-reported
  Questionable/Doubtful stretches, and will still miss a player who's visibly playing hurt without being
  re-tagged on the injury report (the CeeDee Lamb 2024 case documented previously) - no viable bulk-structured
  data source for that was found then or now.

**Rookie projection fix: pick-based curve replaces round-bucket average, applies to the full class (and future
classes) automatically.** Root cause of the flagged bug: `project_rookies` grouped by `(position, round_bucket)`
and gave every rookie in the same bucket an IDENTICAL `ppg_pred`/`games_est`. Jeremiyah Love (RB, pick 3 overall)
and Jadarian Price (RB, pick 32 - the last pick of the SAME round-1 bucket) were getting literally the same
projection despite an enormous real gap in draft capital. Per the user's explicit ask, fixed generally rather
than patched for these two names: `fit_rookie_curve` (season.py, replaces `fit_rookie_averages`) fits
`ppg ~ a + b*log(pick)` and the same shape for `games_played`, per position, via simple linear regression
(`np.polyfit` on log(pick) - not a black-box model, log-linear because draft capital value is well-documented to
decay roughly log-linearly, not straight-linearly, across a draft). `project_rookies` now applies this curve to
each rookie's own overall pick number. This is a function of pick number, not a lookup table, so it generalizes
to every future draft class without any additional work.

Fit quality (2010-2025 classes, RÂ² of ppg ~ log(pick)): QB 0.45, RB 0.35, TE 0.32, WR 0.30 - real signal (a flat
bucket mean has an effective within-bucket RÂ² of 0). Removed the now-dead `_round_bucket` helper and
`round_bucket` column entirely (nothing consumed them anymore) rather than leaving unused code around.

Verified against real historical comps before trusting the extrapolation at the very top of the draft (where
training examples are sparse - very few RBs are ever drafted picks 1-5): the closest historical picks-2-4 RB
comps are Saquon Barkley (pick 2: 21.27 ppg, 16 games as a rookie), Ezekiel Elliott (pick 4: 20.63 ppg, 15
games), Leonard Fournette (pick 4: 16.32 ppg, 13 games), Trent Richardson (pick 3: 15.28 ppg, 15 games) - their
average total production (~273 pts) brackets the model's prediction for Love (pick 3: 18.02 ppg x 17 games =
306 pts) rather than the fit being an ungrounded extrapolation artifact. Confirmed Love/Price are now clearly
differentiated: Love projects RB1 overall on the 2026 board (VBD 173.74, ahead of every returning veteran
including Gibbs), Price projects RB35 (VBD -14.32, below replacement) - matching the real gap between a top-3
overall selection and the last pick of the round. Known soft spot, noted rather than hidden: the `games_played`
half of the curve has no ceiling built into the regression itself (only the final `clip(upper=17)` catches it),
so at the very top of the draft the raw fitted value exceeds 17 and gets silently capped rather than curving
smoothly toward it - fine in practice (games_est correctly reads 17.0 for Love) but worth knowing if a future
session revisits the curve shape.

Regenerated `output/draft_rankings/draft_rankings_2026_half_ppr.csv` (685 rows) and
`output/draft_rankings/team_offense_projection_2026_half_ppr.csv` with all four changes. 2025 holdout backtest
after the injury-cohort/VBD work (VBD changes don't affect the ppg/games backtest, which is unaffected by
replacement-level math): QB 0.722, RB 0.779, TE 0.806, WR 0.803 - consistent with the prior session's numbers
(VBD-only and rookie-curve-only changes don't touch the vet model's own accuracy).



### 2026-08-13 â€” Jeremiyah Love overrate diagnosis, team opportunity cap, and the start of a plays-per-game architecture

User flagged Jeremiyah Love (RB, ARI) ranking #1 overall on the 2026 board despite going round 3 in real
fantasy drafts, citing Arizona's crowded backfield (Tyler Allgeier signed in FA, James Conner still on roster)
and the team's overall quality. Asked to diagnose, then look for similar scenarios league-wide.

**Real bug found and fixed first: every 2026 rookie's `gsis_id` in `load_draft_picks()` is a placeholder, not
a real gsis_id** (confirmed 257/257 2026 picks fail to match the standard "00-XXXXXXX" format) - nflreadpy
hasn't back-filled the league's official ID system for a draft class this recent. This silently broke EVERY
merge keyed on player_id for a true rookie (depth chart, Sleeper, SOS) - `depth_chart_rank` was NaN for every
2026 rookie, hiding exactly the situational context needed to diagnose this. Fixed in
`load_draft_pick_capital` (data.py): crosswalks through `pfr_player_id` (a real, correct PFR ID even for
brand-new rookies) against `load_players()`'s own pfr_id<->gsis_id mapping - same crosswalk pattern already
used in `load_snap_share`. Recovers a real gsis_id for 231/257 (90%) of the 2026 class; the rest are almost
entirely non-fantasy positions (OL/DL/LB/DB).

**Tested three statistical hypotheses for a "crowded landing spot" correction on the rookie curve - all came
back null.** Using the same walk-forward-style rigor as the durability work: (1) binary "was there an
established veteran teammate" flag, (2) continuous "returning teammate carries_pg", (3) team offensive quality
(prior-season team PPG). None reached significance (p=0.18-0.88) against 15 years of rookie RB residuals, even
restricted to early (top-100) picks. Conclusion: not a fittable statistical correction with the data available
- this is a small-n power problem (very few early-round RBs land in truly crowded situations historically), not
proof no effect exists. No numeric correction shipped on this basis, consistent with the project's standing
discipline against unjustified fixes.

**The real, provable root cause: no shared "team opportunity" constraint across teammates.** Every player -
veteran or rookie - is fit completely independently, so nothing stops two players on the same roster from each
getting a plausible-looking standalone projection that together sum to something no real team has ever
produced. Systematically scanned all 128 team/position units on the 2026 board against 15 years of historical
team-position-season totals: only 2 exceeded the historical range meaningfully, but one of them was
**Arizona's projected RB corps at 617 combined points - more than any team's RB group has EVER scored** (prior
record: 570, 2024 Lions) - a literal statistical impossibility, not just an aggressive number. Same root cause,
second case: Las Vegas's Fernando Mendoza (QB) projected for 277 points despite sitting BEHIND Kirk Cousins on
the actual depth chart, pushing LV's total QB output to 442.9 - effectively tied for the all-time record
(444.6, 2024 MIN). Every other team/position unit was within its historical range (a handful of legitimately
deep units - TEN/NYG/DEN WR rooms - flagged above the 95th percentile but nowhere near the all-time max, i.e.
plausible, not broken).

**Shipped an interim fix: `apply_team_opportunity_cap`** (season.py) - `TEAM_POSITION_CEILING` holds the
empirical all-time-max total for each position (QB 444.6, RB 570.3, WR 782.2, TE 460.9, all 2010-2025). If a
team's summed `total_points_pred` at a position exceeds the ceiling, every player in that group is scaled down
proportionally (via `ppg_pred`, `games_est` left untouched) until the group fits. Wired into
`build_draft_rankings.py` right before `compute_vbd`. Verified: Arizona's RB total now caps exactly at 570.3
(was 617.4), Love's own total drops 306 -> 283. **Important, honestly-reported limitation: Love still ranks #1
overall afterward** - the cap is a seatbelt, not a real fix. Proportional scaling doesn't know Conner/Allgeier
should eat MORE of the correction than Love; it just trims the whole group evenly. Real resolution needs to
actually model how touches get allocated within a crowded backfield, not just cap the sum after the fact.

**User's response: this should go further than a cap - compute projected plays per game by offense and weight
player shares from that, and this should extend to weekly, opponent-matchup-aware projections summing to a
season total** (a standing want since project start - see the 2026-08-09 initial-build entry's "Forward-looking
weekly projections... is a natural next step" note, now being acted on). Explained the architecture: team plays
per game (pace) x pass/rush split x player's share of that volume x per-play efficiency, built so shares sum to
~1 by construction - this makes an Arizona-RB-style impossibility structurally unreachable rather than
something to catch after the fact, and the SAME infrastructure (plus opponent-adjusted efficiency per week,
reusing the existing SOS/defense-strength work) extends naturally into the forward-looking weekly model this
project has wanted since day one. User confirmed sequencing: (1) team plays-per-game model, (2) player
share-of-volume model, (3) weekly/matchup-aware projections summing to a season total.

**Step 1 (team plays-per-game model): built and validated, not yet wired into any prediction.**
`load_team_play_volume` (data.py) pulls full nflreadpy play-by-play (not the existing `pbp_dropbacks.parquet`,
which only has pass plays), filters to REG season offensive snaps (`rush_attempt==1 or pass_attempt==1`),
aggregates immediately to team/game play counts rather than caching full play-level detail. Cached to
`data/raw/team_play_volume.parquet` (8,350 rows, 2010-2025), added to `pull_data.py`.
`compute_team_season_pace` (season.py) rolls this to team/season plays-per-game and pass-rate.
`project_team_pace` forecasts a target season via the same 50/30/20 HISTORY_WEIGHTS recency-weighting used
throughout this pipeline (renormalized for teams with less history, e.g. relocated franchises). **Validated
against real, checkable football knowledge before trusting it**: Baltimore projects as the league's most
run-heavy team for 2026 (48% pass rate) - matches the Ravens' real, well-known Lamar-Jackson-era identity;
Cincinnati/Arizona most pass-heavy (64%/61%); Dallas fastest pace (65.8 plays/game). League averages (62.1
plays/game, 56.6% pass rate) land right in the normal real-NFL range. This is pure infrastructure so far - it
doesn't change any board output yet; step 2 (player share-of-volume) is what will actually consume it.

**Next**: step 2 (player share-of-volume model - the harder piece, especially for rookies with no usage
history of their own), then step 3 (extend to weekly, schedule/opponent-aware projections summing to a season
total, reusing steps 1+2 plus the existing SOS/defense-strength infrastructure).



### 2026-08-13 â€” plays-per-game model refined: coaching-scheme transfer (real signal), offensive quality (tested, rejected)

User asked to enrich the new team plays-per-game model (step 1 of the opportunity-share architecture) with two
considerations before moving to step 2: head coaching changes affecting run/pass splits, and whether better
offenses run more plays.

**Head coach scheme transfer: real, tested, shipped.** Hypothesis: a team's OWN trailing pass_rate reflects the
OLD coach's scheme in the season a new HC arrives, so continuity alone is the wrong anchor for a real coaching
change. Tested against every real HC change 2011-2025 (n=8 - genuinely rare events) where the incoming coach
was already a head coach elsewhere the prior season: guessing that coach's own PRIOR team's pass_rate cut mean
absolute error nearly in half vs. team continuity (0.040 vs 0.077, paired t-test p=0.029), and error dropped
monotonically as more weight shifted toward the "import" guess, all the way to 100%. Shipped as
`HC_SCHEME_IMPORT_WEIGHT = 0.7` in `project_team_pace` (season.py) - chose 70%, not the in-sample-best 100%,
since n=8 is too small to trust the exact optimum (hedges against personnel constraints capping how much of an
old scheme actually transfers). New helper `_incoming_coach_pass_rate` finds, for each team with a real
back-to-back-HC change, that coach's own prior team's pass_rate to blend in. Deliberately does NOT extend to
plays_per_game (raw tempo) - the same test showed the import guess was WORSE than continuity there and not
significant (p=0.83) - tempo is much less cleanly a "coach's scheme" trait than pass/run identity is.

Validated against the real, confirmed 2026 coaching class (7 new HCs: BAL/Minter, CLE/Monken, LV/Kubliak,
MIA/Hafley, NYG/Harbaugh, PIT/McCarthy, TEN/Saleh): only ONE actually triggers the blend - John Harbaugh,
Baltimore's HC through 2025 now at NYG - since it requires the incoming coach to have been a real HC elsewhere
the immediately prior season (same documented limitation as `new_hc_prior_team_ppg` - McCarthy/Saleh both had a
year out of a HC chair before their new job, so there's no "elsewhere last season" to import from). Correctly
pulls NYG's projected pass_rate DOWN from continuity's 0.56 to 0.504 - matches Harbaugh's well-known, real
run-heavy Baltimore/Lamar-Jackson-era offensive identity, a real, checkable, well-documented storyline (Harbaugh
bringing his run-committed philosophy to a new team), not a coincidence.

**Offensive quality -> plays per game: tested directly, genuinely rejected, nothing shipped.** User's intuition
("better offenses likely on the field more") IS true in a raw sense - same-season team_offensive_ppg correlates
with plays_per_game at r=0.40 (p<0.0001, n=482), and even holds lagged a season (r=0.22, p<0.0001) which is the
form usable for projection (knowable in advance, not circular). But testing whether this adds anything BEYOND
what a team's own pace continuity already captures showed it doesn't: the residual correlation (offensive
quality vs. plays_per_game after removing what continuity alone predicts) is small, significant, and actually
NEGATIVE (r=-0.135, p=0.004) - once you already know a team's own recent pace, being a good offense doesn't
predict MORE plays on top of that, if anything trends slightly the other way (plausibly because efficient
offenses can also score quickly and end drives early, offsetting the "more first downs" effect). Adding a
positive offensive-quality scaling factor on top of continuity, as originally proposed, would have been both
redundant and directionally wrong. No feature shipped for this - reported as a genuine, tested null result
rather than forced in because the initial intuition sounded reasonable, matching this project's standing
discipline (see the earlier VBD risk-adjustment and rookie-crowding null results this same day).

Next: step 2, the player share-of-volume model (how a team's projected plays/pass-rate get allocated across
individual players - the harder, more novel piece of this architecture, especially for rookies with no usage
history of their own).



### 2026-08-13 â€” rookie share-of-volume model: real signal found, but too small to close the market-ADP gap alone

Continuation of the plays-per-game architecture (step 2: player share-of-volume). Computed real historical
`carry_share` (player carries_pg / team rush_plays_pg, using the new team_play_volume data) and re-tested the
"crowded landing" hypothesis directly on SHARE (opportunity) instead of ppg (points, which mixes in touch
efficiency noise and had washed the signal out in the earlier ppg-based test).

**Iteration 1 (single prior season "established" definition)**: real, significant effect (r=-0.179, p=0.003,
n=270) - more established competition predicts a smaller rookie carry_share. But measurement-limited: excluded
James Conner from Arizona's 2026 competition count entirely, because his 2025 was injury-shortened (3 games,
fails a games>=8 filter) even though he's clearly a real, established veteran.

**Iteration 2 (naive multi-year fix, summed)**: attempted to fix the Conner exclusion by looking back 3 seasons
per teammate for their most recent qualifying (games>=8) season, regardless of team, and SUMMING across all
roster teammates. This backfired badly: signal vanished entirely (r=0.006, p=0.92), and produced an implausible
37.6 combined-carries-per-game figure for Arizona - caused by counting EVERY marginal depth player's stale,
sometimes years-old, sometimes different-team qualifying season and piling them all up. Real lesson: a real
backfield only has 1-2 genuine threats to a rookie's role; summing across an entire 7-deep roster snapshot
(including practice-squad-tier players) drowns the real signal in noise from players who don't actually matter.

**Iteration 3 (recency-weighted MAX instead of sum)**: fixed by using only the SINGLE strongest teammate's
value (not a sum), decayed by recency (weights 1.0/0.6/0.3 for 1/2/3 seasons back, matching the spirit of
HISTORY_WEIGHTS elsewhere). This restored a real, significant signal: r=-0.155, p=0.011, and a two-variable
model (`carry_share ~ log(pick) + comp_max`) improves RÂ² from 0.318 (pick-only) to 0.325 - modest but genuine.

**Honest bottom line, not yet shipped**: even this correctly-measured, statistically real signal barely moves
Jeremiyah Love's actual predicted carry_share (0.726 vs. 0.716 pick-only) - the coefficient is real but small.
This means the ~2-round gap between our model (currently RB1 overall) and real fantasy-market ADP (round 3) is
NOT primarily explained by roster-competition crowding, even measured correctly. The remaining gap more likely
reflects something this kind of average-historical-outcome model structurally can't capture: real fantasy
markets apply a general uncertainty/risk discount to ALL unproven rookies (our model gives a point estimate -
the historical AVERAGE outcome for that draft slot - not a risk-adjusted one), and/or qualitative situational
read (offensive line quality, expected game script, beat-reporter camp-battle intel) that isn't in any of this
project's data sources. Not yet decided whether/how to pursue a rookie-specific uncertainty discount (distinct
from the veteran boom/bust volatility discount already tested and REJECTED earlier this project - unproven
rookies are a different population with a much more defensible case for it, but this hasn't been tested yet).

Next: user checkpoint on how to proceed - ship the modest, validated comp_max signal as a real (if incomplete)
improvement, dig into a rookie uncertainty discount specifically, or move on to veteran share-of-volume /
team-level normalization (the other pending pieces of step 2) and revisit rookies later.



### 2026-08-13 â€” rookie uncertainty discount: tested and rejected (twice more), outcome-range shipped instead

Continuation of the Love diagnosis. User asked to investigate whether unproven rookies specifically (distinct
from the veteran boom/bust volatility question already tested and rejected earlier this project) warrant an
uncertainty discount on the point estimate.

**Test 1: is the point estimate inflated by a skewed distribution (a few boom seasons dragging up the mean)?**
Checked the real shape of the outcome distribution for RB picks 1-15 (2010-2025, n=12): mean 13.54 ppg, median
13.60 ppg - essentially identical, skew -0.20 (slightly LEFT-skewed, not right). The premise behind "the average
is misleading" doesn't hold - the point estimate is already a fair summary of the typical outcome, not one a
couple of stars (Barkley, Elliott) are inflating.

**Test 2: does comp_max (the validated established-competition signal from the share-of-volume work) matter
enough to discount ppg specifically?** Real on pure opportunity/carry_share (r=-0.155, p=0.011, RÂ² 0.318->0.325)
but tested directly on ppg (the actual predicted quantity, which mixes share with touch efficiency) it adds
essentially nothing once draft pick is already known: two-var RÂ² 0.392 vs pick-only 0.392-0.393, noise-level.
Pick number already implicitly captures most of what roster crowding would tell you (teams don't usually spend
premium capital at RB into an already-blocked backfield in the first place). **Not shipped as a ppg_pred
adjustment** - real on one metric, doesn't clear the bar on the one that matters.

This is the third and fourth time this project has gone looking for a reason to discount a projection below its
point estimate (veteran boom/bust volatility, McCaffrey's old-injury pattern, rookie distribution skew, rookie
competition-on-ppg) and found the data doesn't support it. Consistent with the user's stated "draft for upside,
not scared" philosophy, now validated on four separate fronts rather than just asserted.

**Shipped instead: `compute_rookie_outcome_range`/`add_rookie_outcome_range` (season.py)** - real historical
10th/90th percentile rookie-season ppg by position and draft round (round bucketed 1/2/3/4/5-7, reviving a
narrower version of the old `_round_bucket` helper - needed here because a PERCENTILE wants a real grouped
sample, unlike the point-estimate curve which benefits from smooth log(pick) fitting). Added `ppg_outcome_low`/
`ppg_outcome_high` columns to the rookie board. This doesn't touch VBD/rankings at all - it's pure display
context, letting a human weigh real spread/risk against their own tolerance rather than the model silently
shrinking (or not shrinking) the number for everyone.

**User's important framing, worth remembering going forward**: the real, still-open gap between this model's
rookie projections and true market ADP most likely comes from genuinely real signal this project's data sources
simply don't cover - offensive line quality, expected game script, and (a new one) beat-reporter camp/practice
intel. User has this last one already, informally, spread across 32 team-specific Discord channels, and plans
to compile it into a single txt file for a future session to pull from as a real, situational, per-player
override/context source - not built yet, no file exists yet, flagged here so a future session knows this is
coming rather than needing to be asked again. Offensive line quality and game-script projections remain
genuinely unscoped - no identified nflreadpy source yet, would need real investigation before committing to
either (matching this project's established practice of checking data availability before promising a feature).

Next: continue step 2 (veteran share-of-volume + team-level normalization) or move to step 3 (weekly
matchup-aware projections), per the user's next call.



### 2026-08-13 â€” step 1 wired into predictions: team-specific, pace-aware opportunity ceiling replaces the flat cap

User asked to actually wire the (previously built but unused) plays-per-game infrastructure into predictions,
and keep pushing on the recommended path. Replaced the flat `TEAM_POSITION_CEILING` (same historical all-time
max applied to every team regardless of their own tendencies) with a team-specific ceiling built from step 1's
own pace/pass-rate projections.

**`compute_efficiency_ceiling`** (season.py): 95th-percentile historical points-per-team-attempt at each
position (2010-2025) - QB 0.64, RB 1.00, WR 1.00, TE 0.45 points per attempt - a generous but real, bounded
efficiency rate (not an unbounded best-case).

**`compute_team_position_ceiling`**: multiplies a team's own PROJECTED 2026 attempt volume (from
`project_team_pace` - plays_per_game_pred x pass_rate_pred x 17, split into rush/pass attempts) by the
efficiency ceiling, giving each team/position its own ceiling instead of one global number. This is the actual
"wiring in" of step 1 - it was validated infrastructure sitting unused until now.

**Concretely fixes the flat cap's blind spot**: Arizona is a pass-heavy team (~65% pass rate, established in the
earlier pace validation) with comparatively little rushing volume, so its real RB ceiling comes out to ~420
points - well BELOW the flat all-time-max of 570 that applied equally to every team regardless of tendency.
Run-heavy teams (Baltimore, and the Giants under incoming run-heavy-scheme coach John Harbaugh) correctly get a
HIGHER ceiling than the flat constant, since they have the actual volume to support it. Sorted by 2026 team-RB
ceiling: NYG/BAL/PHI/BUF lead (528-534), LV/CIN trail (382-383) - directly consistent with the pace/pass-rate
findings from earlier this session, not a new, disconnected number.

**Real effect on the board**: Arizona's RB corps total correctly caps at 419.8 now (was 570.3 under the flat
cap, 617.4 uncapped). Jeremiyah Love drops from #1 overall to **#15 overall** (VBD 75.7, right around
McCaffrey's range) - a legitimate, well-motivated outcome from real infrastructure (Arizona's own pass-heavy
scheme genuinely limits their rushing pie), not an arbitrary discount. Systematic league-wide check: no
team/position sum now exceeds the OLD flat historical-max reference at all (fully subsumed), and the league-wide
distribution of team RB totals (mean 330.8) now closely matches the real historical league average (325.7,
established earlier this session) - a strong, honest validation signal that the new mechanism produces
realistic totals across the whole board, not just for the one case that prompted it.

`TEAM_POSITION_CEILING` (the flat constant) is kept only as a fallback for a team/position with no pace
projection available (e.g. a hypothetical relocated/expansion franchise with no play-volume history).

This substantially completes the "team-level normalization" half of step 2's original scope (share-of-volume +
normalization). Individual veteran share-of-volume modeling (replacing the trained Ridge model's implicit use of
wavg_target_share/wavg_carries_pg with an explicit, separately-normalized share model) was considered but not
pursued further given the rookie share testing this session found modest/inconsistent marginal value once
draft-pick/history was already accounted for - the Ridge model already captures a meaningful amount of this
implicitly through its existing usage features, unlike rookies who started with zero opportunity-awareness at
all. Next: step 3, forward-looking weekly/opponent-matchup-aware projections summing to a season total - the
standing ask from this project's very first session, and the natural extension of steps 1+2.



### 2026-08-13 â€” step 3 shipped: weekly opponent-matchup projections, plus two real bugs caught before trusting it

Built the forward-looking weekly projection this project has wanted since its very first session (see the
2026-08-09 initial-build entry: "Forward-looking weekly projections... is a natural next step"). Deliberately
does NOT re-predict each week from scratch - that would be a separate, separately-validated model. Instead it
REDISTRIBUTES the already-validated season total across the real 2026 schedule:

`build_weekly_matchups` (season.py): one row per team per REG-season week, their actual opponent, from
`schedules`. `project_weekly_points`: for each player-week, `weekly_points = ppg_pred * matchup_factor *
(games_est / 17)`, where `matchup_factor` is that week's specific opponent's points-allowed-per-game at the
player's position (from the most recent completed season, same leak-safe convention as
compute_strength_of_schedule) divided by the league average for that position/season - >1 means an
easier-than-average matchup, <1 tougher. Bye weeks get an explicit 0.

**Two real bugs caught in validation before shipping, not just an initial working version:**
1. **NaN player_id fan-out** (the same class of bug already fixed once for the depth-chart merge earlier this
   session): 7 rookies with no resolvable gsis_id share `player_id = NaN`, and a merge keyed on player_id
   treats every null as matching every other null - inflated row counts up to 126 per player (7 x 18) and
   scrambled weekly values across unrelated players before the fix. Fixed by dropping null-player_id rows
   before any merge in `project_weekly_points`, plus the same fix in the display-name merge in
   build_draft_rankings.py.
2. **Missing games_est scaling** (more significant): the first working version applied a player's full
   `ppg_pred` to EVERY non-bye week, silently assuming everyone plays all 17 games. Caught via systematic
   reconciliation checking (weekly sum vs. the existing season total_points_pred) - a deep-bench rookie QB's
   weekly sum came out 10x his real season total (games_est ~2, but rate applied across all 17 weeks). Fixed by
   scaling every week's projection by `games_est / 17` - there's no signal for WHICH specific weeks a player
   sits, so the durability discount is spread evenly across the schedule instead of guessed at.

**Validated end to end**: after both fixes, weekly-sum-vs-season-total drift across all 608 matched players is
mean -5.4%, std 3.0%, range -13.5% to +2.7% - small, non-systematic, and consistent with what's expected from a
real, unbalanced schedule (deliberately NOT renormalized to force an exact match - a team's specific bye and 17
real opponents aren't perfectly average by construction, so residual drift is correct behavior, not a bug to
paper over). Spot-checked Buffalo's Josh Allen and Detroit's Jahmyr Gibbs: correct bye weeks (0 points), matchup
factors ranging sensibly (0.68-1.32 for Allen, tracking real opponent defensive strength), values that look like
real weekly fantasy projections.

Output: `output/draft_rankings/weekly_projections_{season}_{scoring}.csv` (one row per rostered player per week,
~12,200 rows for 2026) - player_id, week, opponent, is_bye, matchup_factor, weekly_points_pred, plus
display_name/position/team for readability, sorted by season VBD then week.

This completes the three-step plays-per-game architecture from earlier this session: (1) team pace/pass-rate
projection, (2) team-level opportunity normalization (the pace-aware ceiling that replaced the flat historical
cap and fixed the Jeremiyah Love overrate), (3) weekly opponent-adjusted distribution of the season total. All
three reuse the same underlying infrastructure (project_team_pace, defense_strength/SOS) rather than being three
disconnected features.



### 2026-08-13 â€” FantasyPros re-validation (post-session-fixes) + a real, 22%-of-players Sleeper data bug found and fixed

Closed the loop on this session's changes (man-games/flex VBD, rookie curve, pace-aware opportunity ceiling,
weekly projections) by re-comparing the board against FantasyPros' live PPR consensus (`load_ff_rankings()`,
`ppr-cheatsheets.php`), regenerated in matching full-PPR scoring for a clean apples-to-apples check (the
earlier comparisons this project used were half-PPR vs. a PPR source). User asked to widen the window from the
original top-15 spot check to the full top 250.

**Result: top-250 overlap 203/250 (81%), Spearman rank correlation 0.815** (n=405 matched players, after
position-filtering FP's list to QB/RB/WR/TE - it also covers K/DST, which this project doesn't model - and
name-normalizing Jr./Sr./III suffixes, both of which were inflating the raw mismatch count with false
positives). Solid overall alignment, and directionally consistent with the earlier top-15-only check from
before this session's work (12/15).

**Two systematic patterns surfaced, not yet investigated further:**
1. We meaningfully OVER-rate backup-tier tight ends relative to consensus - 11 of the top 15 "we rank much
   higher than FP" outliers are TE2/TE3-caliber players (Cole Kmet, Tommy Tremble, Dawson Knox, Josh Oliver,
   Adam Trautman, Noah Fant, Austin Hooper, and others), all landing 150-240 ranks above where FP has them.
2. We meaningfully UNDER-rate a set of aging/injury-history veterans relative to consensus - Najee Harris,
   Tyreek Hill, Keenan Allen, Nick Chubb, Darren Waller, Kareem Hunt, and others rank 250-400+ spots below FP.

Neither pattern has been root-caused yet - flagged as open follow-up items, not yet diagnosed the way the Love
case was.

**Real bug found and fixed while investigating a specific outlier (Kyler Murray, QB32/-130 VBD despite being a
real, current starting QB per the user)**: Sleeper's own `gsis_id` field has stray leading/trailing whitespace
on a real chunk of rows - confirmed 866 of 3,893 non-null values (22%) affected, via Murray's own row coming
back as `" 00-0035228"` instead of `"00-0035228"`. This silently broke `apply_current_team_from_sleeper`'s merge
for roughly a fifth of all players, with no visible error - a left-merge just finds no match and leaves every
Sleeper-sourced column (team override, current injury status, live depth-chart order) null, silently falling
back to nflverse's (potentially stale) data instead. Fixed at the source in `fetch_sleeper_players` (data.py):
strip `gsis_id` right after pulling, so every downstream consumer gets the clean value automatically. Re-pulled
`sleeper_players.parquet` and confirmed Murray's `sleeper_team` now correctly resolves and matches (both
sources agree: MIN).

**Murray's own low ranking, once the team bug was ruled out, turned out to be a real, mechanically-correct (if
harsh) reflection of genuine data, not a second bug**: his actual games-played history is 17 (2024) / 8 (2023,
not shown as adjacent) / 5 (2025) - a real, erratic multi-year pattern, not a single clean injury year. The
existing bounce-back correction (see estimate_games_played) DOES fire for him (prev_games_played=5 < 10), but
that correction was calibrated on "one bad recent season" patterns, not this specific zigzag shape (healthy,
then hurt, with a prior injury 2 seasons back too). This is a genuinely untested pattern, distinct from both the
"recent injury" cohort (fixed, validated) and the McCaffrey "old injury 2-back + healthy since" cohort
(explicitly tested and rejected for further correction) - flagged as an open research question, NOT hand-fixed
for one player, matching this project's hard-learned lesson from the reverted age x elite interaction term.

Next: continue into the offensive line model (rankings/continuity/strength + coaching) per the user's request,
and revisit the TE-overrating / veteran-underrating patterns above as time allows.



### 2026-08-13 â€” offensive line model: real public proxies exist, tested rigorously, genuine null result

User asked for a model incorporating offensive line rankings, continuity, strength, and coaching. Investigated
data availability first (matching this project's established practice - already rejected true scheme
classification for the same reason once before).

**Real, legitimate, public proxies DO exist** (found via nflreadpy, no scraping, not paywalled PFF grades):
- `load_pfr_advstats(stat_type="pass")`: `times_pressured`/`times_pressured_pct` per QB - a real, widely-used
  public stand-in for pass-block quality. Available 2018+.
- `load_pfr_advstats(stat_type="rush")`: `rushing_yards_before_contact` per rusher - room created before the
  runner is touched, distinct from the runner's own after-contact ability. Available 2018+.
- `load_snap_counts()` filtered to T/G/C/OL positions - lets you identify a team's top-5-snap offensive
  linemen each season and measure year-over-year continuity without needing an explicit starter flag.

Built team-season aggregates: `ol_pressure_rate_allowed` (sum of pressures across every QB who played for a
team, divided by the team's real pass-play volume from `load_team_play_volume` - not a naive average of each
QB's own rate, which would let a backup's small sample count as much as the starter's), `ol_yards_before_contact_pc`,
and `ol_continuity` (fraction of this season's top-5 O-line snap leaders who were also top-5 for the same team
last season).

**Tested rigorously before wiring anything in - genuine null result, not a proxy-construction problem.** Checked
both same-season (no leak-safety needed, tests whether the metric relates to fantasy output AT ALL) and lagged
(prior-season metric predicting next season, the leak-safe form actually usable for projection):
- Pass protection -> QB ppg: same-season r=-0.000 (p=0.999), lagged r=0.171 (p=0.011, but WRONG DIRECTION - more
  pressure allowed correlating with HIGHER QB fantasy output, more plausibly a confound with mobile/scrambling
  QBs than a real causal signal).
- Pass protection -> WR/TE ppg: no signal either season framing.
- Run blocking -> RB ppg: same-season r=0.089 (p=0.158, not significant), lagged r=0.034 (p=0.618).
- O-line continuity -> QB/RB ppg: no signal, same-season or lagged.

The metrics themselves check out as sane (not a construction bug): 2025 pressure rates ranged 11-35% (real NFL
range), best/worst teams matched real reputations (Pittsburgh/Tampa Bay best pass protection, Cleveland/
Chargers worst); yards-before-contact ranged 1.4-3.7/carry, also a plausible real range.

**Conclusion, and why**: O-line quality (as proxied by these real, public metrics) doesn't show a clean
statistical relationship with FANTASY point totals, even in the most favorable same-season framing. Plausible
reason: fantasy PPG is dominated by usage/opportunity/scoring-variance (already captured by this pipeline's
existing volume/share features) far more than by blocking efficiency - O-line quality may genuinely matter for
real football outcomes (game results, protecting a real investment) without cleanly moving fantasy point
totals at a team-season level of aggregation. User explicitly asked to test further angles (efficiency stats
instead of PPG, weekly-grain instead of season-grain) as possible next steps if this gets revisited, but chose
to accept the null result and stop here for now rather than keep chasing it without a new hypothesis.

**Not shipped, code removed rather than left as dead weight**: `compute_ol_pass_protection`,
`compute_ol_run_blocking`, `compute_ol_continuity` (season.py) and `load_ol_snap_counts`,
`load_pass_protection_stats`, `load_run_blocking_stats` (data.py) were built, validated, and then REMOVED after
the null result - not wired to anything, so left in place they'd be exactly the kind of confusing no-op landmine
already avoided once this project (see the reverted `QB_STREAMING_DEPTH_MULTIPLIER`). This entry is the
research record; the coaching-continuity extension to O-line (originally scoped as a follow-up) was not pursued
since it would have been built on top of a null-result foundation.



### 2026-08-27 â€” root-caused the two open FantasyPros comparison patterns: one real bug (fixed), one open question

Followed up on the two patterns flagged at the end of the previous session (backup-TE overrating, aging-veteran
underrating) with real root-cause investigation rather than guessing at fixes.

**Veteran-underrating pattern: NOT a modeling opinion - a real, confirmed NaN-propagation bug, now fixed.**
`apply_team_opportunity_cap`'s `board.groupby(["team", "position"])["total_points_pred"].transform("sum")`
silently returned NaN for every player with an unresolved `team` (pandas groupby drops NaN-key rows by
default, and `.transform()` gives those rows NaN back, not a real total). That NaN then multiplied straight
through `ppg_pred`/`total_points_pred`, wiping out an already-computed, perfectly good prediction. Confirmed
with a minimal pandas repro. 66 players (27 WR, 22 RB, 12 TE, 5 QB) were affected - every single name on the
"we underrate this veteran" list from the FantasyPros comparison (Tyreek Hill, Nick Chubb, Austin Ekeler,
Keenan Allen, Najee Harris, Kareem Hunt, DeAndre Hopkins, etc.) turned out to be exactly this list, not a real
disagreement with consensus. These are real, active players - Sleeper's own feed shows them "Active" (Tyreek
Hill even carries a live "Questionable" tag, which only exists for a rostered player) but with no team
resolved by either nflverse or Sleeper as of this pull - a known, previously-documented gap (see the
apply_current_team_from_sleeper docstring), but its downstream severity (total prediction deletion, not just
a missing SOS lookup) hadn't been diagnosed until now. Fix: `scale = (ceiling / team_totals).clip(upper=1.0).fillna(1.0)`
in `apply_team_opportunity_cap` - no team to check a ceiling against means no cap applies, not an undefined
ratio. Verified: all 66 players' `ppg_pred`/`total_points_pred` restored to real values; `team` is still
correctly NaN (informational - real data gap, not silently papered over). Regenerated both boards.

Still open, NOT fixed this session (a genuinely separate, harder problem): WHY these 66 real players have no
resolvable team in either source in the first place. Sleeper's live feed showing `team: null` while marking
them `"Active"` suggests their own data is stale/incomplete for these specific players, not that the players
are actually inactive - no alternative structured source was investigated this session. Worth a future look
if any of these 66 names are actually relevant to a real draft.

**Backup-TE-overrating pattern: tested the obvious hypothesis (depth-chart rank), rigorously, and REJECTED it -
a genuine null result, matching this project's established pattern of not shipping fixes the data doesn't
support.** Anecdotally, the flagged TEs (Kmet, Tremble, Knox, Oliver, Trautman, Fant, Hooper, Gray) are almost
all CURRENTLY the #2 TE on their own team's depth chart (`depth_chart_rank` on the board, informational-only -
not a trained feature, since the earlier finding was that historical depth-chart data uses an incompatible
schema and couldn't be trained on). That earlier finding was partially re-examined: `nfl.load_depth_charts()`
DOES have a clean, consistent, usable schema back to 2010 (`depth_team`/`depth_position`/`gsis_id`, 99.5%
gsis_id match rate) - the "incompatible schema" issue documented before was specifically about the CURRENT-
season live pull's different column names (`dt`/`pos_slot`/`pos_rank`), not about the historical loader being
unusable in general. So a `prev_season_depth_rank` feature IS buildable. Built it and walk-forward tested
whether last season's depth_team rank (1=starter) predicts next season's ppg residual (2018-2025, pooled,
retrained per test season) - the honest result: NOT significant. All positions pooled: r=-0.017, p=0.325.
Per position: TE showed the right DIRECTION (starters +0.056 mean resid vs backups -0.213, i.e. we do slightly
over-predict backups) but not significant (p=0.163, n=402 backups) and inconsistent across exact rank values
(rank-2 TEs -0.371, rank-3 TEs +0.016 - noisy, not a clean gradient). WR showed no signal at all (p=0.858). RB
trended the opposite direction. **Not shipped** - matches the standing discipline against fitting a plausible-
sounding feature to an underpowered/noisy slice (see the reverted age x elite interaction, the rejected rookie
comp_max-on-ppg adjustment).

**More likely real explanation, NOT yet tested - flagged as the concrete next step**: our TE replacement level
(TE15, ~109 total points/~6.4 ppg) treats a played bench TE as a real, rosterable asset - but FantasyPros'
actual redraft ECR dumps essentially every non-elite TE (their TE13 onward) down into the 300s-400s overall,
consistent with the well-known real-world "wait on TE" / stream-the-position redraft strategy, where the
consensus view isn't "TE13 will score fewer points than our model thinks" so much as "don't bother rostering
a non-elite TE at all, the streaming pool is good enough." This is the same shape of question already resolved
for QB (see the 2026-08-09 QB VBD entry: naive replacement rank already matched real VORP reference ranges) -
worth the same treatment: check real public VBD/VORP methodology for TE specifically (does it also anchor to a
much shallower TE replacement rank than the naive `teams * te_slots`?) before touching MAN_GAMES_DEPTH_MULTIPLIER
or FLEX_ALLOCATION for TE. Not investigated yet this session - the FantasyPros re-fetch needed to confirm the
TE12-20 ECR shape hit repeated transient connection resets and wasn't completed in time. Next session should
start here: pull FP's TE-only ECR list, compare its shape (not just overlap) against our TE VBD curve, and
research whether real VORP methodology treats TE replacement level differently before deciding whether/how to
adjust.



### 2026-08-27 â€” TE replacement-level research finished: a real, TE-specific structural gap, not a bug

Finished the TE replacement-level investigation queued at the end of the previous entry (the FantasyPros
re-fetch kept hitting transient connection resets via nflreadpy's downloader - worked around by pulling the
same underlying CSV directly with `curl`: `https://github.com/dynastyprocess/data/raw/master/files/db_fpecr_latest.csv`).

**Confirmed with a single concrete example.** Pat Freiermuth is literally the player OUR board uses to define
TE replacement level (TE15, VBD=0, our overall rank 93 - a reasonable low-end starter). FantasyPros' real
consensus ECR has him at TE28, **overall rank 241** - outside the top-240 fantasy-relevant players entirely.
Same player, same real-world production expectation, wildly different treatment.

**Checked whether this is a general "our replacement rank is systematically wrong" issue or TE-specific**, by
finding each position's own replacement-level player (closest-to-zero VBD) and comparing OUR overall rank for
that player against FP's real overall rank for the same player:

| position | our replacement player | our overall rank | FP overall rank | gap |
|---|---|---|---|---|
| QB | Sam Darnold | 94 | 139 | 45 (FP even more pessimistic - fine, same direction) |
| RB | Kyle Monangai | 96 | 111 | 15 (close - RB replacement level lines up well) |
| WR | Garrett Wilson | 95 | 30 | -65 (opposite direction - see below, a DIFFERENT bug) |
| TE | Pat Freiermuth | 93 | 241 | 148 (huge, TE-specific) |

RB and QB replacement levels are basically fine. TE is the outlier by a wide margin - confirms this is a
real, TE-specific phenomenon, not a general VBD-formula problem.

**Mechanism, grounded in real sourcing** (FantasyPros' own VBD writeup and VORP methodology page,
`fantasypros.com/2026/06/fantasy-football-draft-strategy-value-based-drafting-2026`,
`fantasypros.com/nfl/rankings/ppr-vorp-te.php`): FantasyPros' own points-based VORP model uses a TE
replacement rank of ~TE16 - almost identical to ours (~TE14-15) - and gives McBride a VORP of 101, roughly in
line with our own 93.49 for McBride. So the underlying POINTS projections and the formula-replacement RANK
both roughly agree with ours. The huge gap is specifically between FantasyPros' points-based VORP tool and
FantasyPros' actual aggregated expert-consensus DRAFT ORDER (ECR, redraft-overall) - real drafters devalue
non-elite TEs far more steeply than a points-above-replacement formula would, because (their own writeup
confirms this explicitly) only one roster slot is required, and the position is genuinely streamable
week-to-week off waivers in a way RB/WR aren't - a mediocre bench RB/WR still holds some flex/injury-fill
value, a mediocre bench TE realistically doesn't. This is a structural roster-construction effect a pure
"points above naive replacement" formula cannot capture no matter how the replacement RANK constant is tuned -
tuning the rank shallower would help the mid-tier gap somewhat but can't reproduce a real market behavior
(avoid the position outside the top ~10) that isn't really about points at all.

**Separately found, NOT the same issue**: the WR case (Garrett Wilson, our rank 95 vs FP's 30) is the OPPOSITE
direction and is a genuine, different problem worth a look later - Wilson's `ppg_pred` (12.2) is a perfectly
reasonable WR2 rate, but `games_est` (12.62/17) drags his total down enough to land him near our WR
replacement line, while FP's real market clearly isn't discounting him this hard for one injury-shortened
2025. This is NOT explained by the already-shipped bounce-back correction failing to fire (it did fire) - more
likely the correction just isn't fully closing the gap for his specific games-missed magnitude, or there's a
separate signal (his 2025 down year was Aaron Rodgers/poor-QB-situation-related, not purely durability) not
being captured. Flagged for a future session, not investigated further here - out of scope for this round's
"TE vs. veteran" question.

**Recommendation, not yet implemented - a genuine methodology choice, not a bug fix**: this project's own
precedent from the QB VBD research is directly relevant and points the other way this time. There, the naive
formula already matched real reference VORP ranges, so nothing was changed - deliberately not chasing ADP for
its own sake. Here, the naive formula does NOT match real market behavior for TE, and the gap is large,
structural, and now well-evidenced (not a guess). Two honest options: (1) shallow TE's effective replacement
rank in `compute_vbd` (e.g. toward TE9-10, roughly where FP's real cliff visibly begins - Kittle/Kelce sit at
FP overall rank ~94-101, still clearly rosterable, vs. the plunge that starts around TE16+) to better reflect
that real leagues functionally treat TE as a much shallower position than the man-games-availability math
alone implies; or (2) leave it as-is and document the divergence as a known, understood, principled limitation
of a points-based VBD model for a streamable position, the same way the QB entry documents its own reasoning.
Both are defensible - this needs the user's call before touching MAN_GAMES_DEPTH_MULTIPLIER/FLEX_ALLOCATION or
adding a new TE-specific constant, not a unilateral change.



### 2026-08-27 â€” TE VBD fix shipped, incoming-competition hypothesis tested and rejected

User chose to empirically derive the right TE replacement depth (rather than eyeball TE9-10 or leave it
undecided) and separately asked to test a new idea: does a team ADDING pass-catching competition (e.g.
Pittsburgh signing Michael Pittman and drafting WR Germie Bernard, on top of DK Metcalf) predict a worse
outlook for an existing player who now has to share the pie - Pat Freiermuth specifically cited as the
motivating case. Verified the underlying roster facts first (real in our data: PIT's 2026 WR room does show
Metcalf/Pittman/Bernard as described).

**Incoming-competition hypothesis: tested at two levels of granularity, rejected at both - a real, honest
null result.** Built `compute_incoming_competition` as the mirror image of the already-shipped, already-
validated `compute_vacated_opportunity`: for each team/season, sum the PRIOR season's targets/carries/routes
of every player who's NEW to that team this season (real trade/FA arrivals with a genuine prior-season stat
line - true rookies aren't covered by this version, no prior NFL data to sum). Walk-forward tested (2018-2025,
retrained per test season, same methodology as every other bias-check this project has run) whether this
predicts a residual (actual ppg - model's own prediction) for existing/incumbent players on that team:
- All positions pooled by combined incoming-targets: WR showed a borderline-only signal (r=-0.050, p=0.063);
  QB/RB/TE showed nothing (p > 0.35 all).
- Split by the ARRIVING player's own position (does incoming WR volume specifically predict a TE's shortfall,
  matching the exact PIT/Freiermuth hypothesis) - the signal doesn't just weaken, it disappears entirely: TE
  vs incoming_wr_targets_pg r=-0.024 (p=0.50); WR vs any incoming position also not significant once split
  (p=0.10-0.99 across incoming_qb/rb/te/wr); RB shows nothing either. Restricting to only "real role" TE
  incumbents (wavg_target_share above median, to rule out noise from irrelevant depth players) didn't help
  either (p=0.29-0.98).
Conclusion: a real, plausible-sounding idea, grounded in a real and correctly-identified example, that simply
doesn't hold up as a general, fittable signal in 8 seasons of walk-forward NFL data - consistent with this
project's repeated finding that team-composition-based crowding effects (see also the rookie comp_max
research and the O-line research) are usually too small/noisy relative to a player's own usage history to add
real predictive value on top of what's already captured. Not shipped. Freiermuth's specific case is better
explained by the TE replacement-level gap below, not by a missing "Pittsburgh got crowded" feature.

**TE replacement-level fix: shipped.** Derived a concrete number rather than eyeballing one. Re-pulled
FantasyPros' TE-only ECR (the nflreadpy downloader kept hitting transient connection resets on this
particular file this session - worked around by pulling the same underlying CSV directly via `curl
https://github.com/dynastyprocess/data/raw/master/files/db_fpecr_latest.csv`, same file nflreadpy's
`load_ff_rankings()` wraps). Computed the slope of FP's overall rank vs. TE position-rank across the top 30 at
each position: TE ~7.79 overall-ranks per position-rank, QB ~6.37, RB ~2.84, WR ~2.12 - TE (and QB, to a
lesser extent) decline much faster than RB/WR throughout their whole range. This ISN'T a sharp "cliff" (no
clean inflection point in the TE curve - it's a fairly steady, steep slope start to finish), so a
cliff-detection approach doesn't cleanly yield one number.

Instead calibrated against RB's own replacement level, since the earlier cross-position check (see the
previous entry's table: RB our-rank 96 vs FP-rank 111, QB 94 vs 139, TE 93 vs 241) already confirmed RB tracks
FantasyPros' real market well and TE badly - used RB's real-market bar (FP overall rank 111) as the anchor and
found the closest TE position-rank match: TE11 (FP overall rank 113, Dalton Kincaid). Added
`TE_MARKET_REPLACEMENT_RANK = 10` (0-indexed - "the 11th-best TE") in season.py, which OVERRIDES the man-games/
flex formula for TE only (RB/WR/QB keep it, since the same evidence shows it already works for them) in
`compute_vbd`. Checked the direction carefully before shipping, learning from the reverted QB streaming
attempt earlier this project: a SHALLOWER rank (11 vs the man-games formula's ~14) means a HIGHER-scoring
replacement baseline gets subtracted, which correctly LOWERS every TE's VBD (elite tier included, moderately)
rather than raising it - opposite mechanism from the QB case, verified this one goes the right direction
before shipping.

Verified effect on the board: Freiermuth's own overall rank moved 93 -> 107 (still not FP's 241 - this was
never meant to fully replicate FP's number, just correct the calibration using a principled, evidenced anchor
rather than the un-adjusted man-games formula). Whole TE tier compressed appropriately: McBride (elite TE1)
17 -> further down but still a clear top-20 overall pick (VBD 66.61, was 71.57) - consistent with the real
"elite TE premium, replaceable after that" theory this whole investigation was chasing. Full board re-check:
top-250 FantasyPros overlap 203 -> 205/250; Spearman (matched players) 0.782 -> 0.798 - both metrics computed
AFTER the earlier NaN-cap-bug fix in this same session, which is why they don't compare directly to the
very first pre-fix baseline (204/250, 0.815) from two entries back - that number included the 66 wrongly-NaN'd
veterans hidden at the bottom, which inflated it artificially. Net effect of ALL of this session's fixes
together (NaN cap bug + TE replacement level) is a real, evidenced, modest improvement, reported honestly
rather than cherry-picking the most flattering before/after pair.

Regenerated both boards (half-PPR and PPR) with all of this session's changes.



### 2026-08-27 Ã¢â‚¬â€ role-security discount shipped, after catching and correcting my own methodology mistake

User pushed back hard that the TE board still looked wrong ("I don't consider Freiermuth to be a TE10 level
player... it also does not match multiple rankings I've seen") and asked for web research plus a thesis before
touching code again, since the eventual fix needed to be schema-correct for in-season live updates, not a
one-off patch.

**Multi-source research**: pulled FantasyPros ECR, FantasyPros ADP, FantasyFootballCalculator (7,986 real mock
drafts, live Aug 20-27 2026, scraped via `curl` after nflreadpy's downloader kept hitting transient connection
resets on this file), and FantasyCalc's real trade-value market API
(`api.fantasycalc.com/values/current` - required `curl --ssl-no-revoke`, a schannel-specific TLS quirk on this
machine, not a real block). All four independently confirmed a real, large group of bench TE/RB/WR (Freiermuth,
Kmet, Tremble, Knox, Oliver, Trautman, Hooper, and more) are worth close to nothing in real drafts/trades -
FantasyCalc doesn't even list most of them (below their valued-player floor entirely), while our board still
gave them meaningful positive total_points_pred and mid-board overall ranks.

**First implementation attempt was methodologically wrong, caught and corrected before the user could rely on
it** - a genuinely important lesson, on the same level as the earlier reverted QB streaming multiplier and age
x elite interaction:
- Calibrated depth_chart_rank thresholds AND a 0.375 discount multiplier by confusion-matrix-matching
  FantasyCalc's real-market RANKING (100% precision at TE>=2/RB>=3/WR>=4). This LOOKED rigorous (real external
  data, precision/recall math) but was still fundamentally chasing MARKET OPINION, not validated against real,
  realized fantasy outcomes.
- User specifically pushed on this: "I don't need it against depth chart rank... we want to use that data to
  make nominal adjustments... when we know tprr/yprr can be important... the leader for tight ends in routes
  run for the year is typically in the top three at end of year." Tested this real, correctly-motivated claim:
  the TE season routes-run leader finished top-3 in PPG 6/10 years, top-5 7/10 (2016-2025) - a real pattern,
  not folklore. Then tested whether `routes_run_pg * yprr` (volume x efficiency) tracks FantasyCalc's real TE/WR
  ranking better than our own model's ranking - it does, dramatically (TE Spearman 0.75 vs our own 0.64, WR
  0.85 vs 0.69) - RB is the exception (0.54 vs our own 0.81, since RB value is rushing-dominated, not routes-
  dominated - correctly excluded).
- **Critical check that invalidated the whole first design**: added `routes_run_pg * yprr` as an explicit Ridge
  interaction feature and walk-forward tested it (2018-2025) against ACTUAL next-season ppg, not against
  FantasyCalc's opinion. Result: no real improvement (WR Spearman 0.7594->0.7596, TE 0.7334->0.7331 -
  rounding-error noise). Matching the market's opinion better does NOT mean predicting real outcomes better -
  a genuinely important, generalizable finding for this whole line of research. Not shipped.
- Applied the same real-outcomes standard back to the ORIGINAL depth-chart-rank design and found it also didn't
  fully hold up: the proposed TE-only secondary gate (nominal TE1 starters with low wavg_targets_pg, meant to
  catch Tremble/Freiermuth specifically) came back NULL against real outcomes (low-volume TE1 starters actually
  score 1.14x their own model's prediction on average - UNDER-predicted, not over - vs 1.08x for higher-volume
  TE1s, p=0.87, no real difference). The market's near-zero valuation of Tremble/Freiermuth specifically is NOT
  supported by how they actually perform - the market looks like it's overreacting here, not our model being
  wrong. Not shipped.

**What DID hold up under the real-outcomes standard, and is what shipped**: re-tested depth_chart_rank the
RIGHT way - not lagged (the earlier, already-null test from this same session used LAST season's depth chart
to predict a bias, p=0.16-0.86, which mostly just re-derives information the trailing-performance features
already have) but CONTEMPORANEOUS (the CURRENT/target season's own early depth chart, via
`nfl.load_depth_charts()`'s week-1/2 snapshot each season 2010-2025 - a real historical analog of "the
preseason depth chart for the season being predicted," the same treatment already given to contracts/coaching
elsewhere in this pipeline). This is a genuinely different, better-founded test: does a player's CURRENT role
(known at prediction time, not yet reflected in trailing stats) predict a real bias walk-forward? Yes, hugely
significant at every position (RB p=5e-6, WR p=2e-6, TE p=1e-7). Backup discount ratios (mean actual ppg / mean
model-predicted ppg for gated players, real historical data, n=123-412 per position): RB (depth_chart_rank>=3)
0.783, WR (>=3) 0.779, TE (>=2) 0.844. RB/WR rank>=2 alone wasn't a strong enough signal (RB ratio 0.937,
barely biased - committee-share RB2s/WR2s often keep real value); WR rank>=4 has too few real week-1/2
observations in 15 years of data to validate at all, so this pipeline doesn't try to gate that deep.

**Shipped**: `apply_role_security_discount` (season.py) - discounts `ppg_pred`/`total_points_pred` for players
at or above their position's `ROLE_SECURITY_DEPTH_THRESHOLD` (RB>=3, WR>=3, TE>=2; QB untouched - the earlier
FantasyPros comparison found zero QB mismatches in the top 200, nothing to fix) by
`ROLE_SECURITY_DISCOUNT` (RB 0.78, WR 0.78, TE 0.84) - both derived from real, walk-forward-validated
historical bias, not from matching any external market's opinion. Uses CURRENT `depth_chart_rank`, already a
live, re-pullable snapshot (`load_current_depth_chart`) - this is the "correct for live in-season updates"
property the user specifically asked for: re-run `pull_data.py` mid-season and a promoted/demoted player's
discount automatically updates with the real depth chart, no re-scraping of external markets needed. Wired
into `build_draft_rankings.py` right after the depth-chart merge, before `apply_team_opportunity_cap` (so a
discounted backup's lower points don't unnecessarily trigger the team-level cap).

**Verified mechanically on the regenerated board**: Kyren Williams/Jerry Jeudy/Freiermuth/Tremble (all
depth_chart_rank==1, real starters or the honest known Freiermuth/Tremble gap) correctly untouched; Cole Kmet/
Dawson Knox/Josh Oliver (TE, depth_chart_rank==2) correctly discounted exactly 0.84x
(118.70->99.70, 86.66->72.79, 59.82->50.25). FantasyPros top-250 overlap 205->202/250, Spearman (matched)
0.798->0.806 - roughly a wash on the aggregate metric, which is expected and correct: this fix targets
INDIVIDUAL players' role security using REAL-outcome-validated math, not FantasyPros' specific opinion, so
it was never going to move that one comparison metric cleanly in one direction - the previous (rejected)
market-opinion-chasing version would likely have scored better on THIS metric while being less honest about
what it actually validated against.

**Known, still-open gap, correctly NOT patched over**: Freiermuth and Tommy Tremble (both nominal TE1s with
genuinely low team-wide passing volume) remain on the board close to where they were before this fix - the
real, data-supported finding is that this is the MARKET overvaluing the "worthlessness" narrative around them,
not a real projection error on our side, given how they've actually performed. If the user's own read differs
from this project's own walk-forward evidence, that's worth an explicit, separate conversation (not a rule to
quietly override) - flagging rather than resolving unilaterally.



### 2026-08-27 Ã¢â‚¬â€ RB/WR overrating investigation: closed, no fix needed

Follow-up to the TE role-security-discount work: user asked to look at the same "we rank bench players way
above FantasyPros" pattern for RB/WR. Checked using the same real-outcomes standard (not market opinion) this
session already established.

**The already-shipped ROLE_SECURITY_DISCOUNT is well-calibrated exactly where real data exists.** Graded the
real, walk-forward actual/predicted ppg ratio by EXACT depth_chart_rank (not just the >=3 gate bucket):
RB rank1=1.11 (slightly under-predicted), rank2=1.01 (no real bias - committee RB2s keep real value, matches
why the gate starts at 3 not 2), rank3=0.78 (matches the shipped discount exactly). WR: rank1=1.05, rank2=0.90
(mild), rank3=0.78 (matches shipped discount). Clean, monotonic, consistent with what's already live.

**The remaining gap for very deep bench players (JuJu Smith-Schuster, Lil'Jordan Humphrey, Jaylin Lane - rank
5-7, still large FantasyPros rank gaps despite already being discounted) hits a genuine DATA WALL, not a
modeling gap**: zero historical week-1/2 depth-chart observations exist at rank>=4 for RB or WR anywhere in
2010-2025 (`nfl.load_depth_charts()`) - teams' official early-season depth charts don't reliably get listed
that deep. There is no ground truth to validate a steeper cut against, full stop.

Tried routing around that gap with `prev_snap_share_level` instead (continuous, doesn't have the same rank-
depth sparsity problem) - it does NOT support going any steeper either: even the bottom 0-10% snap-share
bucket only shows ratio 0.85 (RB) / 0.85 (WR), nowhere near the 0.3-0.5 range FantasyPros' ranking gap would
imply. The bias plateaus rather than continuing to crater - same lesson as the already-documented Freiermuth/
Tremble TE case: FantasyPros' consensus rank appears to overreact to obscure, deep-bench names beyond what
real production actually supports, not track something our model is missing.

**Rank-1/rank-2 gaps** (Jerry Jeudy, Tony Pollard, Zach Charbonnet, Tyrone Tracy Jr., Deebo Samuel, Darius
Slayton, Samaje Perine, Woody Marks, RJ Harvey) - all sit in the "no real bias" (ratio >=0.87) zone of the
graded table above, so there's no evidence-based case for discounting them. Checked whether this is a rookie-
specific pattern (given several sound like recent rookies) - it isn't: only Jordyn Tyson of this whole list is
actually a 2026 rookie, everyone else is an established veteran, ruling out a rookie-curve explanation.

**Conclusion: no RB/WR-equivalent fix to make.** The role-security discount mechanism already generalizes
correctly across positions and is calibrated at the real ceiling of available evidence. Remaining gaps are
either (a) the already-documented team=NaN data gap (unresolved current team in nflverse/Sleeper, a separate,
known issue - see the earlier NaN-cap-bug entry), or (b) defensible model-vs-market disagreement that the
data doesn't support chasing, matching this project's now-established discipline of using market gaps as a
diagnostic prompt, not a target to fit (per the user's own explicit framing this session). Closed - no code
changes from this investigation.



### 2026-08-27 Ã¢â‚¬â€ QB-specific durability fix shipped; QB's weak market alignment traced to 2 outliers, not a broad issue

User asked to look at QB specifically: is QB ranked correctly as its own position, and is it blended into the
overall board correctly relative to RB/WR/TE - explicitly framing real markets as a diagnostic for understanding
gaps, not a target to fit (confirming the standing rule from the TE/RB/WR work this session).

**Real, validated bug found and fixed: the shared BOUNCE_BACK_INTERCEPT/SLOPE correction was miscalibrated for
QB.** Noticed Jayden Daniels (our rank ~200-225) and Joe Burrow (our rank ~214-223) sitting far below where
FantasyCalc's real trade-value market places them (Daniels rank 52, Burrow rank 45 - both clearly regarded as
elite). Root-caused: the existing bounce-back correction (added in an earlier session, see the durability
bounce-back entry) was fit on data POOLED across all four positions, dominated by RB/WR/TE's much larger bias
(~1.7-2.0 games underestimated for a recent-injury cohort). QB's OWN true bias is much smaller (+0.38 games,
p=0.07 - barely significant on its own) and NOT uniform by severity: near-wipeout QB seasons (0-4 games played)
show a real +1.2 game underestimate, but MODERATE ones (5-9 games - exactly Daniels' 2025, 7 games) show NO
bias before correction (-0.74, i.e. the plain estimate was already fine). Applying the pooled formula to QB
was measurably wrong: on a 2023-2025 holdout, the PLAIN (uncorrected) estimate was already close to unbiased
(p=0.155), but the shipped POOLED correction introduced a real, significant bias (mean resid -0.930, p=0.040).

Fit a QB-specific correction (QB_BOUNCE_BACK_INTERCEPT=-2.434, QB_BOUNCE_BACK_SLOPE=0.466, same calibrate-on-
2018-2022/validate-on-2023-2025 split as the original) - requires far more severe games-missed (breakeven ~5.2
games vs the pooled formula's ~1.5) before any bounce-back credit is added. Validated: holdout mean resid
0.140 (p=0.756), fully unbiased. `estimate_games_played` now takes a `position` argument and applies the
QB-specific constants only for QB rows, keeping the original (already-validated-for-RB/WR/TE) pooled constants
everywhere else. Shipped. Real backtest improvement: QB Spearman 0.722 -> 0.732 (half-PPR backtest).

**Important, honest result: this fix does NOT rescue Daniels or Burrow specifically** - their games_est
actually moved slightly WORSE (Daniels 11.37->10.75, Burrow ~11.3->11.1), since the old pooled correction was
over-crediting them, not under-crediting. The real market gap for these two remains open.

**Tested and REJECTED a second hypothesis for the same gap**: an "oscillating health" pattern (last season AND
the season 2 years back both shortened, with a full healthy season between them - Burrow's actual 2023-short/
2024-full/2025-short history, a genuinely new pattern distinct from both the already-corrected single-recent-
injury case and the already-tested-and-rejected single-old-injury-with-clean-recovery case). This pattern IS a
real, significant bias for RB/WR/TE (mean resid 1.64-2.06 games, p<3e-6 each - a real, generalizable finding
worth remembering for future durability work at those positions) but for QB specifically it's small and NOT
significant (mean resid 0.384, p=0.12) - statistically indistinguishable from the general QB bias already
fixed above. Not shipped as a QB correction.

**Diagnosed the Burrow/Daniels gap as inherent Ridge-model shrinkage, not a fixable durability bug**: dumped
both players' full QB feature vectors - their wavg_ppg (Daniels: 19.06, an elite recency-weighted rate) doesn't
translate proportionally into ppg_pred (15.26) because Ridge spreads credit thinly across many correlated
features (wavg_ppg's own coefficient is only +0.32) and both players have unusual profiles (young/dynamic
rushing QBs with an injury-interrupted, still-partially-established track record) with few close training
comps. This matches the already-accepted McCaffrey precedent (a known, honest limitation of this project's
deliberately simple/interpretable linear model, not something to force-fix with an unsupported interaction
term).

**QB's overall weak alignment with real market value (Spearman 0.589 vs FantasyCalc, the worst of the four
positions - RB 0.815, WR 0.791, TE 0.632) is concentrated in just 2 players, not a broad problem**: excluding
Burrow and Daniels alone, QB Spearman jumps to 0.739 (n=30) - comparable to WR's 0.791 and RB's 0.815. This is
an important, clarifying answer to "how should QB blend into the overall board" - the QB model isn't
systematically miscalibrated, a couple of specific injury-interrupted-elite profiles are just hard cases for a
linear model with limited comps, the same way Freiermuth/Tremble are hard cases for TE and for the same root
reason (unusual profile, not enough similar training examples).

**Not yet investigated, flagged for a future look**: Kyler Murray (real market rank 129 vs our ~612), Kirk
Cousins (183 vs ~630), Malik Willis (146 vs ~648) - other large QB gaps spotted in the same cross-check,
time-boxed out of this session. Worth checking whether these are real modeling issues or (like several RB/WR/TE
cases already found) the known team=NaN data gap or a real-but-accepted backup-QB streaming discount.

No change made to QB's cross-position VBD/replacement level (naive QB12 formula) - already validated in an
earlier session against real reference VORP ranges and confirmed still reasonable here (Josh Allen VBD ~85-89,
in the previously-cited 40-80+ range for a QB1-in-a-tier-of-his-own outcome); nothing in this round's research
changed that conclusion.



### 2026-08-27 Ã¢â‚¬â€ QB role-upgrade boost shipped (Willis/Murray follow-up)

Follow-up to the QB durability fix: user asked to look specifically at Kyler Murray, Kirk Cousins, and Malik
Willis (three QBs flagged earlier as large gaps vs FantasyCalc's real market). None had the team=NaN issue -
all three resolve to a real team with depth_chart_rank=1 (nominal 2026 starter). Diagnosed each individually
rather than assuming one shared cause:

- **Kirk Cousins** (age 38.0): real, 2-season decline in both rate AND games played (17.15->12.59->10.35 ppg,
  2023-2025) - not primarily a durability-estimate issue, looks like genuine age-related decline the model is
  correctly picking up. No fix - board treatment (our rank ~630) may be more defensible than the market's
  (~183), similar to the TE/RB/WR "market overreacts to name recognition" pattern already documented, though
  both numbers represent "not real redraft value" territory in practical terms.
- **Kyler Murray**: a "moderate severity" recent-injury case (5 games played in 2025, games_missed=5) - already
  correctly calibrated per the QB-specific durability fix shipped this session (moderate severity showed no
  bias needing correction). Not a durability bug. Turned out to ALSO qualify for the role-upgrade fix below
  (see result).
- **Malik Willis**: a career backup (2/7/6/4 games played 2022-2025, mostly poor production) who is nflverse's
  CURRENT nominal MIA starter for 2026. Real, new finding here (see below).

**Real, validated, QB-specific finding: "role upgrade" underprediction.** A player who is the CURRENT starter
(depth_chart_rank==1) despite a thin trailing track record (prev_games_played<8, e.g. Willis, and Murray too -
his own 2025 was only 5 games) has no way for the trailing-stats-only wavg_ features to know their role/
opportunity just changed for the better. Walk-forward tested (2018-2025, same contemporaneous depth-chart
methodology as the earlier role-security-discount work): QB starters with prev_games_played<8 are
underpredicted by +3.57 ppg on average vs +0.76 ppg for starters with a normal track record (p=0.005, n=33 vs
176) - a real, large effect. Tested the SAME pattern for RB/WR/TE - not significant for any of them (p=0.24/
0.32/0.85), consistent with QB being uniquely binary (a backup who wins the starting job gets the whole
offense's volume; RB/WR/TE roles are far more graduated/continuous, so a "promotion" there doesn't create the
same all-or-nothing swing). QB-only fix.

Calibrated on 2018-2022 (mean resid +3.452), validated out-of-sample on 2023-2025: the same bias was still
present and significant BEFORE correction (mean resid +3.844, p=0.031), and applying the calibration-set boost
to the held-out set left it well-centered (mean +0.391, p=0.80) - holds up genuinely out-of-sample, not an
artifact of one game log. Checked whether the boost should scale with severity (games played) or with rushing
volume (user specifically flagged that rushing-QB archetypes like Willis deserve more confidence in a small
sample, since rushing production is more repeatable/skill-driven than passing efficiency) - neither showed
support (severity: r=-0.26, p=0.14; rushing volume: r=0.027, p=0.88, above/below-median rushing split p=0.66,
n=33 either way) - a flat, ungraded boost is what the data supports, not a rushing-weighted one. Willis's own
real rushing floor (wavg_carries_pg=4.29/game) is already captured by the existing QB model's own
wavg_carries_pg feature (positive Ridge coefficient) - the role-upgrade boost adds on top of an already-
rushing-aware rate prediction, it doesn't replace or ignore it.

Shipped `apply_qb_role_upgrade_boost` (season.py): QB_ROLE_UPGRADE_MIN_GAMES=8, QB_ROLE_UPGRADE_BOOST=+3.45 ppg,
added to ppg_pred for QB rows with depth_chart_rank==1 and prev_games_played<8. Applied at board-build time
using the same live-updatable depth_chart_rank data as apply_role_security_discount (right after it in the
pipeline) - explicitly designed to keep working correctly through the season: an in-season injury/benching
that hands a backup the job should trigger this automatically on the next data pull, without another manual
investigation. `prev_games_played` added to the retained board columns (both vet and rookie board schemas,
NaN for rookies so the boost correctly never fires for them - they're handled by the separate rookie curve).

**Verified on the board**: Kyler Murray's ppg_pred 11.24->14.69 (+3.45, exact), overall rank 612->348 - a real,
substantial, honestly-earned improvement (not chasing the market directly - the fix is validated against real
outcomes and Murray happened to independently qualify). Malik Willis's ppg_pred 8.30->11.75 (+3.45), but his
overall rank barely moved (648->639) since his games_est (4.56/17) - a separate, legitimately low-confidence
estimate given his genuinely thin/injury-marked durability history - remains the dominant constraint on his
total value; the fix corrects his RATE, not his durability, and his durability really is uncertain. Kirk
Cousins correctly untouched (prev_games_played=10 in 2025, doesn't meet the <8 threshold - matches the
diagnosis that his issue is real decline, not a role-upgrade case). QB Spearman vs FantasyCalc improved
0.589 -> 0.613; QB's own backtest (which doesn't include this board-build-time adjustment, same as the
existing role-security-discount/team-opportunity-cap) is unaffected, still 0.732.



### 2026-08-27 Ã¢â‚¬â€ role-upgrade durability boost shipped (all positions) - the biggest correction in this pipeline

User pushed on Malik Willis's games_est specifically (4.56/17 despite being MIA's real, contract-backed starter)
and made a broader point: games_est leans too hard on a player's own multi-year games-played history, which is
a genuinely hard, noisy signal to predict year over year and should probably be deweighted for players whose
SITUATION has changed. Tested this directly rather than taking the diagnosis on faith.

**Root cause, confirmed real and enormous**: a player's own historical games_played conflates two different
things - AVAILABILITY (would they have played if given the chance - the thing wavg_games_played is supposed to
measure) and OPPORTUNITY (were they actually given the chance) - and for a backup who's just become the
CURRENT starter, their own thin history reflects the latter (role), not the former (durability). The existing
bounce-back correction (and its QB-specific variant shipped earlier this session) treats ALL low-games players
the same way regardless of WHY their games were low, which is wrong for this specific, common case.

Walk-forward tested (2018-2025) the residual AFTER the already-shipped bounce-back correction (checked against
the corrected estimate specifically, to avoid double-counting with that fix, since a role-upgrade player's low
prev_games_played usually also triggers it) for the cohort: CURRENT depth_chart_rank==1 (contemporaneous week-
1/2 snapshot, same methodology as every other role-transition fix this session) with prev_games_played<8. The
remaining bias is real and huge at every position - by far the largest correction in this whole pipeline: QB
+4.51 games (p=7e-8, n=57), RB +4.11 (p=5e-5, n=29), WR +3.44 (p=3e-7, n=56), TE +2.16 games (p=0.003, n=46).
Pooled calibrate(2018-2022)/validate(2023-2025): calibration mean +3.41, validation mean +4.72 - GREW out-of-
sample rather than shrinking (real signal, not overfitting), validation p=0.0006.

Shipped `apply_role_upgrade_durability_boost` (season.py) - position-specific additive boost to games_est
(ROLE_UPGRADE_GAMES_BOOST: QB 4.51, RB 4.11, WR 3.44, TE 2.16) for the same cohort, capped at 17 games. Applied
right after the existing role-transition functions (role-security discount, QB rate boost), before the team
opportunity cap. Uses the same live depth_chart_rank + prev_games_played signals already on the board - stays
correct automatically as real in-season promotions happen, without another manual investigation, directly
addressing the "get this right for live updates" requirement from earlier this session.

**Verified on the board, both scoring formats**: Kyler Murray games_est 9.20 -> 13.71 (+4.51 exact),
total_points_pred 135->201, overall rank 348 -> 164/177 (PPR/half-PPR) - a real, substantial, honestly-earned
jump much closer to FantasyCalc's real market rank (129). Malik Willis games_est 4.56 -> 9.07 (+4.51),
total_points_pred 54 -> 107, rank 639 -> 605/629 - improved but stays modest, correctly reflecting that his
own track record really is thinner/more uncertain than Murray's established-then-injured career (this is the
right, non-uniform outcome - the boost is calibrated to the AVERAGE bias for this cohort, not to erase all
uncertainty for every individual case). Kirk Cousins correctly untouched (his 2025 had 10 games, doesn't meet
the <8 threshold - his issue, already diagnosed, is genuine age-related decline, a different pattern). QB
Spearman vs FantasyCalc improved further: 0.613 -> 0.672. WR also improved (0.791 -> 0.817, since this fix is
position-general and caught real WR role-upgrade cases too, not just the QB cases that prompted it). RB/TE
Spearman unchanged (no major role-upgrade mismatches in those positions' FantasyCalc-matched subset this
round).

**Verified Willis's real-world situation via web search** (addressing the user's ask to support depth-chart
data with news research, at least as a spot-check): confirmed via ESPN/ArenaBox news coverage that Willis
signed a real 3-year, $67.5M contract with Miami this offseason and is regarded as the starter "not in
danger" for 2026, even sitting only in the 24-28 range among the league's 32 starters per one outlet's
ranking - both facts consistent with what's now on the board (a real but modest starter, not previously
elite). Separately checked whether the contract signal itself had already picked up this deal (a prior session
found and fixed a similar lagged-vs-contemporaneous contract bug) - it had: `contract_history.parquet` shows
Willis's cap_percent jumping from 0.005 (2025) to 0.018 (2026), ramping to 0.079 by 2027 - a real, backloaded
"prove-it" structure, not a data-staleness bug. No additional contract fix needed.

**Not built this round, flagged for a future scoping conversation**: a systematic, automated news-scraping
pipeline to independently verify/supplement nflverse's live depth-chart pull. The one-off spot-check above
worked well and is worth repeating whenever a specific player's depth-chart status is in question, but a real
automated system (reliable source selection, parsing "who's the starter" out of prose, a review/override
mechanism for disagreements with nflverse) is a genuine infrastructure project, not a bolt-on - deserves its
own dedicated design discussion before building, not attempted here.



### 2026-08-27 Ã¢â‚¬â€ QB starter floor (structural VBD fix) + injury-history-aware role-upgrade split

Continuation of the Malik Willis investigation. User's pushback after the first two role-upgrade fixes: "it
still doesn't feel right" - correctly identified two more distinct problems, tested separately.

**Problem 1 (structural, real, fixed): a real starter can rank below players who will never play a snap.**
Checked Willis's ABSOLUTE total_points_pred (107) against real historical QB seasons with 12+ games started
(2010-2025) - it's not actually unrealistic (10th percentile of that real population is 168.8 points; even the
worst seasons on record, Jimmy Clausen 2010/Derek Anderson 2010, cleared 58-90). The bug is entirely in
cross-position VBD SUBTRACTION: QB's replacement level sits at ~254 points (naive QB13, separately validated
for the TOP of the position against real VORP ranges), so any below-replacement-but-real starter lands a huge
negative VBD that sorts into the same overall-rank neighborhood as a WR11 with ~5-10 total points - a 10x+
real production gap invisible to linear same-bar VBD subtraction. Real, structural, QB-specific: a real QB1
plays ~100% of snaps whenever active (unlike RB/WR/TE, where even a nominal "starter" is often a committee) -
depth_chart_rank==1 is a much stronger guarantee at QB than at any other position, which is why this fix does
NOT automatically generalize to RB/WR/TE (their own version, if warranted, would need deriving from THEIR real
snap share, not assumed to carry the same logic/magnitude - flagged as a distinct follow-up, not attempted).

Shipped `apply_qb_starter_floor` (season.py): any current depth_chart_rank==1 QB gets a minimum VBD, floor
expressed as QB_STARTER_FLOOR_PPG (11.90, the 10th-percentile PPG among real 12+-game QB seasons) times the
player's OWN games_est - deliberately a PER-GAME floor, not a flat season-total one, so it composes correctly
with whatever games_est the model has already (validly) settled on rather than assuming a full season for
everyone. Does not touch total_points_pred/ppg_pred/games_est directly - a ranking/comparison-mechanism fix,
not a claim the underlying estimate was wrong.

**Verified precisely, and this revealed WHY Willis specifically barely moved**: Kirk Cousins jumped hugely
(rank 631 -> 396) since his own rate (8.83 ppg) sits well below the 11.90 floor. Kyler Murray unaffected
(14.69 ppg already clears the floor, correctly a no-op). Willis's own rate (11.75) was already almost exactly
AT the floor rate (11.90) - floor_total (107.9) vs his actual (106.6) - so the floor only lifted him ~1 VBD
point. This precisely diagnosed that his REMAINING suppression was durability (games_est), not the VBD bug -
which the user then correctly kept pushing on.

**Problem 2 (real, refined): games_played history conflates bench time with injury, and this matters even
within the already-shipped role-upgrade fix.** User's sharper ask: assess Willis's actual injury history
before assuming his low games_played reflects durability risk at all - "not because he was riding pine on the
bench." Checked directly (`data/raw/injuries.parquet`): Willis has essentially NO real injury history - one
minor late-2025 "Questionable - Shoulder" tag (a routine game-status designation, not evidence of a real
injury), nothing serious/Out/Doubtful/IR ever. His entire limited career playing time is pure backup-era role,
never injury.

Tested whether this generalizes as a real, fittable signal within the already-shipped role-upgrade cohort
(current starter, thin trailing history): built `had_real_injury` (a serious Out/Doubtful/IR tag - NOT the
routine Questionable tag - in the player's own most recent season) and split the cohort. Real, significant
split at every position: "healthy scratch" players (no real injury history, matching Willis) are underpredicted
MORE than the pooled average already shipped (QB +5.07 vs the prior pooled +4.51, p=1e-5, n=35; RB +5.37,
p=0.0005, n=15; WR +3.50, p=6e-5, n=30; TE +3.00, p=0.0006, n=30), while players who DID have a real injury tag
in their thin recent season are underpredicted less (QB +3.62, p=0.002, n=22; RB +2.75, p=0.04, n=14; WR +3.36,
p=0.001, n=26; TE +0.57, NOT significant, p=0.67, n=16) - a real, generalizable distinction, strongest at
TE/RB, weakest (barely differentiated) at WR.

Replaced the single pooled `ROLE_UPGRADE_GAMES_BOOST` with `ROLE_UPGRADE_GAMES_BOOST_HEALTHY`/
`ROLE_UPGRADE_GAMES_BOOST_INJURY_HISTORY` (season.py), gated by the new `had_real_injury` flag
(`add_recent_injury_history_flag`, using the target season's own prior-season injury report - contemporaneous,
matching the rest of this session's role-transition-signal convention). Willis: games_est 9.07 -> 9.63
(+0.56, matches the delta between the healthy and pooled constants exactly).

**Honest final state, reported plainly rather than force-fit further**: after FOUR distinct, independently-
validated corrections (QB-specific bounce-back, QB role-upgrade rate boost, role-upgrade durability boost now
split by injury history, and the QB starter floor), Willis's board position improved meaningfully but remains
low (PPR: rank ~605 -> ~528; total_points_pred 107 -> 113). The remaining suppression is now genuinely a RATE
question, not durability or a VBD artifact - his own model-predicted ppg (11.75) sits almost exactly at the
QB_STARTER_FLOOR_PPG bar (11.90), i.e. "replacement-level bad-starter" territory, and no further evidence has
been found (cap_percent/job-security interaction: tested, null, p=0.59; rushing-volume interaction: tested,
null, p=0.88) to justify pushing his RATE higher without inventing an unsupported correction - which this
project has repeatedly caught and reverted before (age x elite interaction, TE low-volume gate, McCaffrey
old-injury pattern). This is now an honestly-reported, evidence-exhausted case, not an unexamined one - every
concrete hypothesis raised (durability vs role, injury history, contract/job security, rushing floor) was
tested on real data, not assumed.



### 2026-08-27 Ã¢â‚¬â€ games_est redesigned from additive patch to direct replacement; population-level "assume full season" hypothesis tested and rejected

User's response to the split-by-injury-history fix: "games_est just doesn't feel right... it is so hard to
project who will and won't miss games that we need to assume all players will play all games (or... make the
coefficient much smaller)." Two distinct claims - a broad, population-level one and a Willis-specific one -
tested separately rather than reacting to either without evidence.

**Broad claim tested and REJECTED**: is games_est over-discounting durability across the whole player
population, such that assuming ~everyone plays a full season would do better? Tested directly, restricted to
CURRENT STARTERS (the relevant comparison, not bench players): the existing shipped model is already close to
unbiased (mean resid -0.24 games, MAE 2.94) and clearly beats a naive "assume every starter plays all 17"
baseline (mean resid -3.74, MAE 3.74 - a real, ~27% worse error). Real starters really do miss real games on
average, even setting aside any specific injury signal - broadly shrinking or removing the durability discount
would make the model WORSE, not better. This is reported plainly as a rejected hypothesis, matching this
project's standing discipline, even though it means partially disagreeing with the user's stated framing.

**Narrow, Willis-specific claim tested and CONFIRMED, leading to a real architectural fix**: the "role-upgrade"
cohort (current starter, thin trailing history) is a genuinely different population where the broad finding
above doesn't apply. Tested directly: correlation(player's own prev_games_played, their real future games
played) within this cohort is r=0.057, p=0.67 - completely uninformative. Comparing prediction error on a
held-out validation set: a FLAT REPLACEMENT using the cohort's own empirical mean has MAE 3.906, vs MAE 6.979
anchoring on the player's own wavg_games_played - the replacement is nearly twice as accurate. Conclusion: for
this specific cohort, PATCHING the player's own history (what the previous two iterations of this fix did) was
structurally the wrong shape of correction, not just imprecisely calibrated - the same reason rookies get a
fully separate curve (fit_rookie_curve) instead of a patched veteran wavg_-based formula.

Redesigned `apply_role_upgrade_durability_boost`: REPLACES games_est outright (not adds to it) with the direct
empirical mean actual games_played for players in the same situation, split by injury history as before
(ROLE_UPGRADE_GAMES_EST_HEALTHY/INJURY_HISTORY, season.py).

**Real regression caught and fixed before shipping**: verifying the new version on the board found Kyler Murray
(prev_games_played=5, from his 2025 injury) ALSO satisfied the "thin last season, current starter" trigger and
got swept into the same flat replacement - but Murray is nothing like Willis: he had a full, healthy 17-game
starter season as recently as 2024 (games history 11/8/17/5). Verified this distinction matters empirically:
for players with a real starter season (>=13 games) anywhere in the 3-year lookback despite a thin most-recent
one, their OWN wavg_games_played DOES correlate with their real outcome (r=0.198, p=0.059 - much stronger than
the true role-upgrade cohort), and their actual mean games (12.14) tracks reasonably close to their own wavg
estimate (9.08, still somewhat underestimated - exactly what the ALREADY-VALIDATED QB-specific bounce-back
correction from earlier this session is designed to handle). Added `add_prior_starter_season_flag`
(REAL_STARTER_SEASON_THRESHOLD=13 games) and excluded these players from the role-upgrade replacement
entirely - they now correctly fall through to the standard estimate_games_played path. Constants refit on the
correctly-narrowed cohort (values shifted slightly from the pre-exclusion version, all four positions/injury-
history cells re-derived).

**Verified on the board, both scoring formats**: Malik Willis reached his best result across this whole multi-
round investigation - games_est 4.56 (original) -> 11.0 (final), total_points_pred 54 -> 129, overall rank 648
-> 370 (PPR) - a real, substantial, and now correctly-targeted improvement. Kyler Murray correctly reverted to
his QB-specific-bounce-back-corrected number (games_est 9.2, NOT swept into the role-upgrade replacement) -
this is the number already separately validated earlier this session (moderate-severity QB injuries showed no
bias needing extra correction), so this is the right, evidence-based outcome for him, not a regression. Kirk
Cousins unaffected throughout (his own case, real 2-season age-related decline, was never part of any role-
upgrade cohort).

**Net summary of this whole Malik Willis investigation** (5 rounds of testing across this session): started at
games_est=4.56/total_points_pred=54/rank~648. Fixes applied, in order, each validated against real outcomes
before shipping: (1) QB-specific bounce-back constants (fixed a real bias affecting ALL recent-injury QBs, not
Willis-specific), (2) QB role-upgrade rate boost (+3.45 ppg for current starters with thin history), (3) QB
starter floor on VBD (fixed a structural cross-position comparison bug, not specific to Willis either), (4)
role-upgrade durability correction - tried as an additive patch first (rejected/refined after the direct-
replacement test showed it was structurally wrong), rebuilt as a direct replacement, then further refined to
correctly exclude established-starter-with-recent-injury cases like Murray. Every step was driven by a
specific, testable claim and a real result, including two rejected framings (broad games_est deweighting;
naively extending the flat replacement to Murray-style cases) reported honestly rather than silently dropped.



### 2026-08-27 Ã¢â‚¬â€ rate-side (ppg_pred) role-upgrade fix recalibrated; found and fixed the same Murray-inclusion bug

Follow-up to the games_est redesign: tested whether the RATE side (`apply_qb_role_upgrade_boost`) had the same
"patch an uninformative base" architectural flaw just found and fixed on the durability side.

**Different diagnosis than durability - wavg_ppg is NOT uninformative, unlike wavg_games_played.** Tested
directly on the refined (Murray-style-excluded) role-upgrade cohort: correlation(wavg_ppg, actual future ppg)
= 0.656 pooled (p<0.0001), real signal - the opposite of the durability finding (r=0.057). So a full "replace,
don't patch" redesign was NOT the right move here; an additive correction is still the right shape.

**But found a real, separate bug: the rate boost was calibrated on the SAME unrefined cohort the durability
fix originally used, before add_prior_starter_season_flag existed** - meaning Kyler Murray (an established
starter with a full 2024 season, just hurt in 2025) was mixed into the calibration data, AND was silently
getting the rate boost applied on the live board (his ppg_pred was 14.70 = raw model 11.24 + the old +3.45
boost) despite being exactly the kind of case add_prior_starter_season_flag exists to exclude. Re-derived the
constant on the correctly-narrowed cohort: the real bias is +6.63 ppg for a clean-injury-history QB (p=0.002,
n=12) - substantially BIGGER than the old +3.45, confirming Murray-style cases were diluting the original
number toward zero. Calibrate(2018-2022)/validate(2023-2025): 4.86 -> 5.32, held up out-of-sample (validation
p=0.061, borderline given the now-smaller refined sample but consistent in sign/magnitude). Final constant
(QB_ROLE_UPGRADE_BOOST = 5.02) is the full pooled mean on the refined cohort.

Tested whether to split this by injury history too (matching the durability fix) - the "had injury" sub-group
(n=6) isn't independently significant (p=0.45) at this sample size, so kept a single pooled constant rather
than force an unsupported split just for consistency. Re-confirmed RB/WR/TE remain not significant for this
pattern on the refined cohort too (WR p=0.46, TE p=0.15) - still QB-only, unchanged from the original finding.

Added the `had_real_starter_season` exclusion to `apply_qb_role_upgrade_boost`'s trigger condition (same flag
already built for the durability fix) and reordered the pipeline in build_draft_rankings.py so
`add_prior_starter_season_flag` runs before the rate boost, not just the durability one.

**Verified on the board**: Malik Willis reached his best result across this entire multi-round investigation -
ppg_pred 8.30 (original) -> 13.32 (final), games_est 4.56 -> 11.0, total_points_pred 54 -> 146.5, overall rank
~648 -> 297 (PPR). Kyler Murray's ppg_pred correctly dropped from the inflated 14.70 back to 11.25 (raw model +
his own validated QB-specific bounce-back correction only, no role-upgrade boost of any kind) - the honest,
evidence-based outcome, not a regression, matching the already-established finding that his specific injury
severity doesn't warrant extra credit. QB Spearman vs FantasyCalc moved to 0.586 (down slightly from 0.665) -
expected and correct: Murray losing an inappropriate boost moves him away from the market's optimistic view of
him, which is the right outcome given this project's standing discipline of using market gaps as a diagnostic,
not a target to match.

**Closes out the Malik Willis investigation for now**: six real, independently-tested-and-validated fixes
across two full rounds (QB-specific bounce-back, rate role-upgrade boost, QB starter floor on VBD, durability
role-upgrade replacement, the starter-season exclusion applied to both role-upgrade functions) took him from
rank ~648/total_points_pred~54 to rank 297/total_points_pred~146.5 - a real, defensible, evidence-driven
result, not a name-targeted patch.



### 2026-08-27 Ã¢â‚¬â€ team PPG consistency check built (real, validated signal) - caught a major structural bug: 42 active players missing from the board entirely

User asked to look at several open threads together, including a new idea: check whether a team's QB output is
internally consistent with that team's combined RB/WR/TE output (if a QB isn't producing enough, the skill
positions shouldn't be either, since they draw from the same offensive pie).

**Built and validated the consistency check itself.** Real, significant historical relationship between a
team's QB1 PPG and that team's combined RB/WR/TE PPG (r=0.444, p=4e-26; total-points version even stronger,
r=0.642, p=1e-60, n=512 team-seasons 2010-2025). Normal ratio (skill_ppg_sum / qb1_ppg) 5th-95th percentile:
4.06-8.39. Applied to the current 2026 board and found 3 real outliers: GB, NO, CLE.

**GB and NO turned out to be legitimate personnel situations** (GB has a genuinely spread-out WR corps with no
alpha WR1 despite a good QB in Jordan Love; NO has a modest sophomore QB - Tyler Shough - behind a genuinely
solid supporting cast) - not bugs, no action taken.

**CLE broke the diagnostic open into a much bigger finding.** The consistency check flagged CLE (ratio 9.31,
most extreme of the three) - investigating found CLE had NO QB at depth_chart_rank==1 in our data at all
(Gabriel/Sanders/Green sat at ranks 2/3/4). The real rank-1 QB, per our own (correctly current, Aug 9)
depth-chart pull, is Deshaun Watson - verified via a live news check that Watson was JUST confirmed (Aug 24) as
CLE's real Week 1 2026 starter, beating out Shedeur Sanders in a real camp competition, after missing the
ENTIRE 2025 season with a second Achilles tear. Watson was completely ABSENT from our board - not floored, not
discounted, structurally invisible - because `build_prediction_features` only ever looks at
season_stats[target_season - 1], and a player with zero games that season has no row there at all.

**Checked the scope before fixing (matching this project's established practice)**: 42 real, currently-ACTIVE
2026 roster players are missing from the board this same way. Most are irrelevant deep-bench names who'd be
correctly near-worthless even if included (practice-squad-caliber players), but several are real, board-
relevant misses: Deshaun Watson (CLE QB1), Will Levis (TEN), Tank Dell (HOU WR), Jonathon Brooks (CAR RB).

**Validated the fix population before shipping it, not just patched blind.** The RAW "missed a season, had real
games before" cohort (2012-2025, unconditioned) is dominated (90%) by players whose careers had simply ended
(mean 0.59 games in their return season) - not comparable to Watson at all. Conditioned the SAME way as every
other role-transition check this session (current depth_chart_rank==1, from the contemporaneous week-1/2
snapshot): a completely different, healthy population - mean 11.55 games played, median 14 (n=44, 2012-2025).
Close enough to the already-validated 1-7-games-missed role-upgrade cohort's own QB-healthy constant (11.00
games) that it's reasonably the SAME underlying phenomenon (a current starter with little-to-no recent
track record), not a population needing its own separate calibration.

**Shipped**: `find_players_returning_from_lost_season` (season.py) - finds players with no season_stats row
for target_season-1 but real games in target_season-2 or -3, AND on an ACTIVE target_season roster (rules out
retired/out-of-league players). Wired into `build_prediction_features` only (the PREDICTION path) - deliberately
NOT extended to `build_season_training_table` (the model-FITTING path), since the Ridge model's own accuracy
isn't where this population's real value comes from (the board-build-time role-upgrade replacement functions
already handle it correctly once these players get a row at all) and training on this rare, thin-signal
population risked destabilizing coefficients for the much larger normal population.

**Verified end to end**: Watson now appears with ppg_pred=14.54, games_est=9.75 (exactly matching the already-
validated QB "had_real_injury" role-upgrade constant - correctly picked up automatically via the existing
machinery once he had a row to work with, no new calibration needed), total_points_pred=141.78. CLE's team-
consistency ratio moved from 9.31 (extreme outlier) to 4.65 (squarely normal) - direct confirmation the fix
resolved the actual anomaly the diagnostic flagged, not just a coincidental side effect. "Fitting final veteran
model" log line grew from 608 to 663 returning players projected; board grew from 685 to 740 total rows.

**Secondary observation, not chased further this round**: after the fix, several elite/rushing-heavy QB teams
(BUF/Allen, KC/Mahomes-tier, BAL, JAX, NE, LAC, GB) now cluster just below the historical normal ratio range
(3.4-4.0 vs the 4.06 floor) - plausibly a real, modern trend (QB rushing production has grown league-wide since
the 2010-2025 baseline was set, letting elite dual-threat QBs "keep" more value via their own legs rather than
funneling it through WR/RB/TE), not obviously a bug. Flagged for a possible future look, not investigated
further given the CLE case was the clear, actionable finding this round.

Also surfaced, not yet investigated: Will Levis (TEN, depth_chart_rank==3, a clear backup) still shows a
fairly high games_est (13.03) - likely because QB currently has no role_security_discount equivalent for
backups (the earlier FantasyPros check found zero QB mismatches in the top 200 and concluded nothing needed
fixing there) - worth revisiting now that backup QBs with a real PRIOR starter track record are more visible
on the board via this session's fixes.



### 2026-08-27 Ã¢â‚¬â€ on-demand live-data refresh workflow built and run for real

Added `--refresh-live` to `scripts/pull_data.py`: re-fetches only the 4 sources that actually change
during a live season (sleeper_players, current_depth_chart, rosters, injuries), skipping the 8 static
historical-only pulls. Documented the full on-demand refresh workflow as a project skill,
`.claude/skills/refresh-board/SKILL.md` (snapshot the board, refresh live data, regenerate both boards,
diff against the snapshot, re-run the team-PPG-consistency check from the Watson investigation, verify
anything real via web research, summarize, and always ask before committing - a standing instruction).

Ran the workflow for real (not just designed it): refreshed data pulled 18 days after the original Aug 9
pull surfaced real preseason roster churn (275 depth_chart_rank changes; real RB depth-chart shakeups -
Hassan Haskins/Zamir White/Emmett Johnson/Trey Sermon all dropped 40-95 spots as their real roles firmed
up) and one new, real finding worth a human's attention: Las Vegas's Kirk Cousins/Fernando Mendoza QB
situation is genuinely undecided per live reporting (coach declined to name a starter as of late August),
and our rookie curve projects Mendoza (pick 1 overall, currently depth_chart_rank==2) at 253.78 points
purely from draft capital, with no signal that he's currently behind the incumbent - a different, new
class of question from the Watson case (not a missing-player bug, a "highly-drafted rookie backup
outprojecting the actual starter" question), flagged for a future investigation, not chased this round.

Also caught and fixed a diff-script bug while building the workflow: my first pass didn't drop rows with
a null `player_id` before joining old vs. new boards, hitting the same NaN-merge-fan-out class of bug this
project has documented multiple times (the UDFA-rookies-with-no-gsis_id issue). Fixed in the skill's own
instructions so future runs don't re-report this known, deliberately-deferred issue as new noise.



### 2026-08-28 - RB/WR/TE starter-floor extension: tested, genuine null result, closed

Followed up on the open thread flagged in `apply_qb_starter_floor`'s docstring: does the QB starter-floor
concept (a real starter can't rank below players who'll never see the field, because cross-position VBD
subtraction is blind to a 10x+ gap in absolute production once both are "below replacement") generalize to
RB/WR/TE if grounded in THEIR OWN real snap share, rather than assumed to carry the same magnitude/logic?

**Step 1 - does the mechanical problem QB had even reproduce here?** Checked the current board for every
RB/WR/TE at `depth_chart_rank==1` with negative VBD (37 players - mostly TE, plus a handful of RB/WR: J.K.
Dobbins, Cam Skattebo, Omarion Hampton, Bhayshul Tuten, Rashee Rice, Malik Nabers, Mike Evans, etc.). None of
them land anywhere near the truly-worthless tier the way pre-fix Malik Willis did (QB, overall rank ~600+,
next to players with ~0-5 total points). Worst case here (J.K. Dobbins) sits at overall rank 162 with 93.6
total points; the genuinely worthless bottom of the RB/WR/TE pool doesn't start until rank ~600+ with
total_points_pred near or below zero. Mechanically this makes sense and isn't a coincidence: QB's replacement
level sits at ~252 points (only 32 real per-game starters exist league-wide, and MAN_GAMES_DEPTH_MULTIPLIER's
own QB multiplier is the smallest of the four positions), while RB/WR/TE replacement level sits at 144-151
points (deliberately deepened by MAN_GAMES_DEPTH_MULTIPLIER/FLEX_ALLOCATION, or by TE_MARKET_REPLACEMENT_RANK
for TE) - a much smaller bar to fall below, so the same VBD subtraction can't produce QB's extreme distortion
here even for a real player projected well below replacement.

**Step 2 - is the underlying RATE estimate itself too conservative for real high-snap-share players?** Tested
directly rather than assuming the answer from step 1 alone. Built an empirical PPG floor the same way
QB_STARTER_FLOOR_PPG was derived (a real, same-season, snap-share-defined "how bad can this role realistically
be" distribution, not a lagged predictive feature) - REG-season snap_share (2013-2025) merged to season PPG,
bucketed into 0.05-wide deciles per position. Correlation between same-season snap share and PPG is very
strong (RB r=0.907 n=1266, WR r=0.838 n=1983, TE r=0.763 n=1009) - confirms snap share is a real, reliable
role indicator worth building a floor from, same logic as the QB version.

Compared every flagged player's OWN `ppg_pred` against the empirical p10 floor for their bucket of
`prev_snap_share_level` (last season's average snap share - the closest available proxy to "current projected
role," since a not-yet-played season has no contemporaneous snap share the way QB's depth_chart_rank does).
Result: in all but 4 of 37 cases, `ppg_pred` already MEETS OR EXCEEDS the empirical floor for that player's
own recent role (e.g. Dobbins: floor 8.82 vs ppg_pred 10.29; Nabers: floor 6.02 vs ppg_pred 13.18; Freiermuth:
floor 2.57 vs ppg_pred 9.10). The 4 exceptions (Tre Tucker +3.47, Aaron Jones +0.95, Cade Otton +0.27, Mason
Taylor +0.23 ppg below their own floor) are small, inconsistent, and not a systematic pattern - not worth a
new mechanism for.

**Conclusion: the QB starter-floor fix does NOT generalize to RB/WR/TE, and testing confirms it shouldn't -
this is a real, evidenced null result, not an oversight.** The large negative VBDs driving this list are the
CORRECT, INTENDED output of already-shipped, already-evidenced mechanisms working as designed: TE's shallow
market-calibrated replacement rank (TE_MARKET_REPLACEMENT_RANK, deliberately punishing non-elite TE the way
the real market does) accounts for most of the list; RB/WR's own deeper, man-games-adjusted replacement level
accounts for the rest. Unlike QB, `depth_chart_rank==1` at RB/WR/TE is a genuinely weak, noisy proxy for "real
full-time role" (the flagged players' own `prev_snap_share_level` ranges from 0.22 to 0.96 - nowhere near
QB's near-universal ~100%-snaps-when-active guarantee), so gating a floor on it alone would risk floor-boosting
real committee/timeshare backups just because they're nominally atop a thin depth chart - the opposite of what
the already-shipped `apply_role_security_discount` is deliberately designed to catch. No code shipped; this
closes the open thread from `apply_qb_starter_floor`'s docstring. Matches this project's established pattern
of testing a plausible-sounding generalization on real data before shipping it (see also the RB/WR overrating
investigation and the O-line/incoming-competition null results).



### 2026-08-28 - does the QB model under-credit rushing volume generally? Tested broadly, still a null result

User pushback on Malik Willis's ppg_pred (13.32, QB26 by rate) - "typically rushing qbs with higher
projections meet a certain threshold," questioning whether the model structurally underweights rushing
QBs as a class. This is a broader, whole-population version of a test already run narrowly once before
(2026-08-27, the role-upgrade-boost-magnitude check: n=33 role-upgrade-cohort-only, rushing-volume split
p=0.66) - worth re-testing at full scale rather than assuming the narrow result generalizes.

**Real signal exists in the raw same-season relationship.** Regressed same-season QB PPG on
attempts_pg + passing_epa_pg + carries_pg (566 QB-seasons, games>=8): carries_pg's coefficient is +1.08
ppg per carry/game, highly significant (t=34.5, p<0.0001) even controlling for passing volume/efficiency -
rushing production is real, additive fantasy value largely independent of passing stats, exactly matching
the intuition.

**But the model's own fitted, PREDICTIVE coefficient on wavg_carries_pg is only +0.42** - about 2.6x
smaller. Checked whether this gap is a bug (under-crediting) or correctly-calibrated shrinkage (rushing
volume isn't perfectly sticky year to year, unlike its same-season mechanical relationship to points):
wavg_carries_pg (recency-weighted history) correlates with a QB's own actual next-season carries_pg at
r=0.718, not 1.0 - real, but well short of perfect persistence, so a smaller PREDICTIVE coefficient than
the same-season MECHANICAL one is expected, not automatically wrong.

**Decisive test: walk-forward residual check, full QB population (not just the role-upgrade cohort).**
Trained on seasons < T, predicted T, for T = 2018-2025 (475 QB-season predictions), and checked whether
the residual (actual ppg - predicted ppg) correlates with wavg_carries_pg out of sample. Result: corr =
0.009 - no relationship. Split into a high-rushing bucket (wavg_carries_pg >= 4, Willis's own recent
range) vs. low: high-rushing mean resid = +0.034 ppg (p=0.96, n=97), low-rushing = -0.20 ppg (p=0.44,
n=378) - both statistically indistinguishable from zero. **No exploitable bias for rushing QBs as a class,
confirmed at full population scale, matching and generalizing the earlier narrow n=33 null result.**

**Willis's own feature decomposition, checked directly**: his real wavg_carries_pg (4.29/game) contributes
+1.79 ppg to his RAW model prediction (8.30, before board-time adjustments) - the 3rd-largest positive
contributor after wavg_ppg (+3.19) and sos_pts_allowed_pg (+2.97) - so his rushing floor is not being
ignored by the base model. The already-shipped QB_ROLE_UPGRADE_BOOST (+5.02, a separate, already-validated
correction for current starters with thin trailing history) then applies on top, landing at his final
13.32 ppg_pred. His remaining suppression relative to a true middle-tier starter comes from wavg_ppg
(built on a small, mostly-poor-performance sample) and team_changed (-1.16, a real drag for a real 2026
team switch), not from an under-weighted rushing signal.

**Conclusion: the intuition is real in the mechanical sense (rushing points are real, additive, and the
model does credit them) but does NOT indicate a predictive bug** - tested broadly and rigorously, not just
accepted or dismissed on priors. No code change. Matches this project's standing discipline of re-testing
a plausible, user-flagged pattern at the scale needed to actually trust the answer, even when an earlier,
narrower test already pointed the same direction.



### 2026-08-28 - LV Mendoza/Cousins investigation: found and fixed a real, previously-untested QB gap

Followed up on the open thread from the 2026-08-27 refresh run: LV's Fernando Mendoza (2026 #1 overall pick,
depth_chart_rank==2) projected at 253.78 total points purely from the rookie draft-capital curve, ahead of
Kirk Cousins (the real, current depth_chart_rank==1 starter, 95.38 points) - "a highly-drafted rookie backup
outprojecting the actual starter," flagged but not investigated at the time.

**Verified the real-world situation first, per this project's standing practice**: web search confirms Cousins
is the settled 2026 Week 1 starter - Raiders' HC "has made it pretty clear" he wants Cousins to start, "not...
a true competition," and Mendoza has "primarily been working with the second team" despite being the top
overall pick. Our own depth chart data (Cousins rank 1, Mendoza rank 2) is correct and current, not stale -
this is a real projection-logic problem, not a data-freshness one.

**Root cause: QB was the one position explicitly excluded from `apply_role_security_discount`** (see that
function's own docstring, prior version: "QB: no threshold - not tested here... zero QB mismatches in
FantasyPros top 200"). That conclusion was a weak, indirect signal (aggregate rank alignment) and predates
nearly every QB-specific fix shipped since (role-upgrade boost, starter floor, durability redesign) - worth
re-testing directly with the same rigor already used for RB/WR/TE, not trusting a stale conclusion. Re-ran the
exact same methodology (contemporaneous week-1/2 historical depth chart rank vs. walk-forward QB Ridge
predictions, 2018-2024): depth_chart_rank>=2 shows a real, large, highly significant overprediction bias -
n=163, ratio (actual/predicted) 0.712, mean actual-minus-predicted -2.17 ppg, p<0.0001. Unlike RB (where
rank==2 alone wasn't significant - ratio 0.937, committee value), QB's rank==2 alone is already strongly
biased (n=138, ratio 0.707) - makes sense given QB is a binary, no-committee-value position: a real backup QB
essentially never plays meaningful snaps behind a healthy starter. depth_chart_rank==1 (real starters) shows
ratio 1.08, matching the same mild-underprediction pattern already documented at RB1/WR1 - confirms this is
the same real phenomenon at QB, not a fluke.

**Shipped**: added `"QB": 2` to `ROLE_SECURITY_DEPTH_THRESHOLD` and `"QB": 0.71` to `ROLE_SECURITY_DISCOUNT`
(season.py) - same mechanism already live for RB/WR/TE, no new code path. This one fix resolves BOTH this
session's Mendoza investigation AND the previously-flagged-but-unfixed Will Levis (TEN) gap from 2026-08-27 -
both were symptoms of the same missing QB gate.

**Verified on the regenerated board (both scoring formats)**: Mendoza's total_points_pred 253.78 -> 196.81
(overall rank 86 -> 166, QB rank -> 21st), a real, substantial, evidence-based correction - not eliminated
entirely, since a talented former #1 pick still carries real value even discounted for role, but no longer
projected as if he already has the job. Will Levis (TEN, depth_chart_rank==3) similarly corrected:
total_points_pred 68.26 (was inflated by an undiscounted ppg_pred despite games_est already reflecting his
real limited role) - matches the fix's intent exactly. Malik Willis (depth_chart_rank==1, untouched by this
gate) unaffected as expected, confirming no unintended side effect on QB1s. Backtest headline numbers
unchanged (this is a board-build-time adjustment, same as every other role-transition fix, not a training-
time change) - QB Spearman 0.734, matching the pre-fix value.

**User pushback, correctly caught a real remaining gap**: even after the ppg discount, Mendoza (166 overall)
still outranked Malik Willis (298, an actual current QB1) - "still hard to get behind why Willis is so far
behind Mendoza when we know Mendoza is likely not playing to start the season." Right call: the ppg discount
alone didn't touch `games_est`, which for Mendoza still came from the rookie draft-capital curve (15.98 - a
near-full season) with zero awareness of his current backup role. Confirmed the same real gap independently
affected `apply_role_security_discount`'s design generally: that function deliberately leaves games_est alone
for RB/WR/TE backups, correctly, since a bench RB/WR/TE still dresses and plays real limited snaps most weeks
- but a real backup QB is structurally different, playing close to ZERO snaps all season unless the starter
is hurt or benched, so leaving games_est untouched for a QB backup was a real, distinct miss, not just an
extension of the same already-correct RB/WR/TE design.

**Verified this properly rather than assuming the fix**: pulled REAL games_played (including true zero-game
seasons via a left-join, not a survivorship-biased inner join) for every QB at a real, contemporaneous
week-1/2 depth_chart_rank>=2 snapshot, 2018-2024 (n=317). Mean games played: 3.96, MEDIAN 3.0 - most real
backup QBs play almost nothing all season. Checked whether draft pick predicts more of a chance (plausible -
a team is more likely to eventually turn to a highly-drafted backup than a journeyman): real, clean, monotonic
signal (r=-0.341, n=225 with a known pick) - picks 1-32 average 6.56 games, 33-64 average 4.95, 65-100 average
4.02, 100+/undrafted ~2.9-3.0. Checked a second candidate split (a proven-but-demoted veteran backup,
had_real_starter_season) - real but modest (4.85 vs 3.78 games, n=54 vs 263) and much weaker than the pick-tier
signal, so left out rather than stacked onto an already-small subgroup.

**Shipped `apply_qb_backup_games_est`** (season.py): REPLACES (not multiplicatively discounts - matching the
"replace, don't patch" precedent from the durability role-upgrade redesign) games_est for any QB at
depth_chart_rank>=2 with the empirical tier value for their own career draft pick (any season, not rookies
only - a veteran who was highly drafted years ago but is a backup again this year draws on the same real
signal). Wired into build_draft_rankings.py right after apply_role_security_discount.

**Verified on the regenerated board**: Mendoza's games_est 15.98 -> 6.5 (his real pick-1 tier), total_points_pred
196.81 -> 80.07, overall rank 166 -> 672 - now correctly well below both Cousins (398) and, critically, Malik
Willis (297, an actual real starter) - resolving exactly the inversion flagged. Will Levis (TEN,
depth_chart_rank==3, a 2nd-round pick historically) similarly corrected: games_est 13.03 -> 5.0, total_points_pred
68.26 -> 26.2. Aidan O'Connell (LV, rank3) games_est -> 3.0 (undrafted/low-pick tier). Backtest headline numbers
unchanged (board-build-time fix, not a training-time change) - QB Spearman 0.734, same as before both QB fixes
this session.



### 2026-08-28 - does RB/WR/TE games_est have the same backup-role blind spot as QB? Checked, genuine null result

Direct follow-up to the QB backup games_est fix - since that gap existed because games_est had no awareness of
current depth-chart role, worth verifying (not assuming) that the same blind spot doesn't also affect RB/WR/TE,
rather than trusting apply_role_security_discount's original reasoning ("a bench RB/WR/TE still dresses and
plays real snaps most weeks") without a data check, especially right after that exact kind of assumption broke
for QB.

Pulled real games_played (including true zero-game seasons, left-joined not inner-joined) for RB/WR/TE at
their already-validated role-security gate thresholds (RB>=3, WR>=3, TE>=2), contemporaneous week-1/2 depth
chart, 2018-2024: RB gate median 9 games, WR gate median 8, TE gate median 9 - real backups, unlike QB (median
3), genuinely do play about half a season on average, confirming the original reasoning was correct for these
three positions.

Checked the CURRENT board's games_est for the same gated population (existing games_est, not a hypothetical) -
already closely matches: RB median 9.5, WR median 9.6, TE median 8.9. No gap to fix - the existing
estimate_games_played/rookie-curve machinery for RB/WR/TE already lands close to the real backup-role number,
unlike QB where the rookie curve was completely blind to current role. No code change - a genuine, checked
null result, not an assumption left untested.



### 2026-08-28 - team-level "how TE-friendly is this offense" signal: real but redundant, null result

Tested a genuinely new hypothesis (distinct from the already-closed Freiermuth/Tremble market-overreaction
finding, see the 2026-08-27 entries): does a team's historical tendency to target the TE position - not any
one player's own usage, the OFFENSE's - predict TE fantasy output beyond what the player's own trailing
target share already captures?

Built `team_te_target_share` (sum of TE targets / sum of all-position targets, per team/season, REG only).
Real, meaningfully sticky team-level trait: year-to-year persistence r=0.507 (a real scheme/system tendency,
not noise). But walk-forward tested against the EXISTING TE model's own residual (2018-2025, prior-season
team share lagged so it's known at prediction time): corr(prev_team_te_target_share, resid) = -0.007,
p=0.8508, n=766 - no marginal value at all. Makes sense on reflection: if an offense is TE-friendly, that's
already reflected in the player's own wavg_target_share/wavg_targets_pg (a rookie or new arrival on a
TE-friendly team is the one case this wouldn't cover, but that's a small population and the aggregate test
found nothing to work with regardless). Not shipped - a real signal that turned out to be fully redundant
with what's already in the model, not a wasted or unjustified test.



### 2026-08-28 - Monte Carlo season simulation (phase 1): every player, not just rookies

User asked to start running Monte Carlo-style simulation to "bounce against" the model, in addition to the
targeted investigations above. Scoped as a 3-phase plan before building anything: (1) residual-bootstrap
per-player season simulation - the piece built this round; (2) roster-level simulation (a full drafted team's
season, reusing the real schedule/matchup infrastructure); (3) correlated cross-player simulation (a bad QB
week dragging his receivers down together, dynamic vacated-opportunity on injury) - deferred, most novel/
hardest, only worth it if phase 1/2 prove useful.

**Design**: `compute_walk_forward_residuals` (season.py) reuses the exact walk-forward mechanics already in
`backtest()` (train on seasons < T, predict T, 2018-2025) but keeps the raw (actual - predicted) errors for
both ppg AND games_played, PAIRED by player-season (not sampled independently) - a season that fell short on
games often has a correlated rate effect too, and independent sampling would invent combinations that don't
really happen (e.g. a near-zero games_est paired with a strongly positive rate surprise). Built a SEPARATE
`compute_rookie_walk_forward_residuals` for the rookie pick-curve specifically, rather than reusing veteran
residuals for rookies - a true rookie's uncertainty is structurally different (no NFL track record at all),
and `simulate_season_outcomes` picks the right pool per player via the board's existing `is_rookie` flag.

`simulate_season_outcomes`: for each player, draws n_sims=2000 (ppg_resid, games_resid) pairs from their
position's real historical error distribution, adds to their own FINAL point estimate (after every board-time
correction - role-security discount, role-upgrade boosts, QB backup games_est, team opportunity cap, QB
starter floor), clips to realistic bounds, and reports the simulated total-points distribution as percentiles
(p10/p25/median/p75/p90) plus two decision-relevant probabilities: `sim_bust_prob` (P(total < this position's
own replacement level) - "how often does this pick fail to beat the wire") and `sim_boom_prob` (P(total >=
this position's own current top-5 average, a dynamic self-consistent "elite tier" bar, not a hardcoded number)
- "how often is this a league-winning-caliber season"). Directly operationalizes the "draft for upside, don't
draft scared" philosophy this project has repeatedly validated with data (see the rejected risk-adjusted-VBD
research) - a single point estimate can't distinguish a safe-floor player from a high-variance one with the
same total_points_pred, this can.

**Explicitly scoped limitation, not silently glossed over**: the residual pool reflects BASE-MODEL variance
only, not the extra uncertainty specific to board-time-corrected edge cases (e.g. a role-upgrade QB like Malik
Willis is probably genuinely less certain than a normal established starter at the same position) - applying
positional variance uniformly around the corrected mean is a reasonable phase-1 simplification, not a claim
that every player's true uncertainty is captured perfectly. Flagged in the code for a future revisit.

**Real bug caught before shipping - the same NaN-merge-fan-out class this project has hit repeatedly**: the
first version merged simulation output onto the board on `player_id` without dropping the ~7 UDFA rookies
with unresolvable gsis_id (NaN) from the simulation output first - board rows jumped 740 -> 782 (pandas
matches NaN against NaN, fanning every null-id board row out against every null-id sim row). Fixed by
dropping null-`player_id` rows from `sim` before the merge, same pattern already used throughout this
pipeline. Verified: board back to 740 rows, exactly the same 7 known UDFA players (already a documented,
deliberately-deferred gap) correctly get null sim columns rather than a wrong or duplicated one.

**Sanity-checked the output against players already well understood from this session's other work**:
Christian McCaffrey (real age/injury risk, extensively investigated earlier this project) shows a real,
balanced boom/bust profile (bust_prob 0.24, boom_prob 0.28) rather than either extreme - matches the "genuine
uncertainty, not a bug" conclusion already reached about him. Malik Willis (this session's most-corrected QB)
shows bust_prob 0.87/boom_prob 0.03 - mostly a bust outcome with real but small rushing-driven upside, matching
every finding from his own investigation. Jahmyr Gibbs (RB1) shows boom_prob 0.49 - about a coin flip at a
top-5-RB-caliber season, a sensible number for the consensus RB1.

Wired into build_draft_rankings.py right after apply_qb_starter_floor (the final point-estimate step), columns
added directly onto the main board CSV rather than a separate output file, so every player's simulated range
sits right next to their point estimate. Regenerated both boards (740 rows each, unchanged).



### 2026-08-28 - Monte Carlo phase 2: roster-level simulation, plus a real bug and a real discovery it surfaced

Built `simulate_roster_outcomes` (season.py) and `scripts/simulate_roster.py` - given a specific drafted
roster (player names, via `--players` or `--roster-file`), simulates the TEAM's season-total distribution by
summing each player's simulated outcome WITHIN the same simulated universe (same draw index), not by combining
separately-computed per-player percentiles (statistically wrong - P10+P10 isn't the P10 of a sum). Refactored
the phase-1 draw logic into a shared `_draw_simulated_totals` helper used by both `simulate_season_outcomes`
and the new roster function, to avoid duplicating the resampling mechanics.

**Real bug caught while validating phase 2, not shipped blind**: testing a 10-player stud-heavy sample roster,
the simulated team median (2151.8) sat ~9% below the naive sum of the roster's own total_points_pred (2371.4) -
a gap that shouldn't exist if the simulation is unbiased around the point estimates. Diagnosed directly:
`_draw_simulated_totals` pooled games_resid by POSITION only, ignoring the historical row's own games_est
level. Since real games_played is hard-bounded at [0,17], a historical row with games_est already near 17 has
real, asymmetric room (mostly downside, little upside) - correct for THAT row - but applying the SAME pooled,
already-asymmetric distribution to every player regardless of their own games_est, then re-clipping again,
double-penalized players whose OWN games_est was already high (studs like Gibbs, games_est=16.6) while
under-penalizing low-games_est players in the same pool. Quantified: -18.4 point mean gap (-15.5%) for the
games_est 15-16 bucket, +5.6 points for the 5-10 bucket (opposite-direction bias at both ends, not noise).
Fixed by adding `GAMES_EST_BUCKETS` and conditioning the residual pool on BOTH position AND the historical
row's own games_est bucket (falling back to the whole position pool if a specific cell has under 20 rows) -
verified real historical bucket sample sizes are adequate (70-550 per position/bucket cell) before shipping.

**The fix narrowed but did NOT fully close the gap - investigated further rather than accepting a smaller
residual bias as "good enough," and found something real and unexpected**: even after bucketing, high-
games_est players still showed a real ~9% simulated-mean shortfall vs. their own point estimate. Checked
whether this was a remaining simulation artifact or a genuine, pre-existing bias in `estimate_games_played`
itself, using the RAW (non-simulated) walk-forward residuals: `games_resid` (actual - games_est) by games_est
bucket, is REAL: 0-8 bucket +0.86, 8-13 bucket -0.86, 13-15 bucket -1.70, 15-17 bucket -2.23 (2018-2025
pooled, n=637-1340 per bucket) - a genuine, monotonic, statistically real regression-to-the-mean pattern, not
a simulation bug. Fit a linear correction on calibration data (2018-2022): `games_resid = 2.515 - 0.305 *
games_est` (r=-0.245, p=3.71e-31), then validated out-of-sample on 2023-2025: uncorrected mean resid -0.915,
CORRECTED mean resid 0.121 (p=0.32, not significant - well-centered) - holds up genuinely out-of-sample, same
calibrate/validate discipline as the original BOUNCE_BACK_INTERCEPT/SLOPE correction.

**This is a real, statistically standard phenomenon (shrinkage/regression-to-the-mean for a bounded, noisy
estimate)**: a player's OWN games_est reaching the top of the range partly reflects real durability AND partly
reflects favorable noise in their recent trailing history - some of that noise doesn't repeat, so the true
expected value regresses toward the population mean, a well-established statistical effect (the same logic
behind James-Stein/empirical-Bayes shrinkage), not a fluke of this specific slice of data.

**NOT shipped as a point-estimate correction yet - deliberately paused for a user decision rather than
silently reshaping the whole board.** Unlike every other fix this session (each touching a specific,
identifiable cohort - a role-upgrade QB, a backup, a returning-from-injury player), this pattern is GENERAL
and would shift `games_est` down for EVERY high-durability player on the board by up to ~2.7 games at the
extreme (games_est=17 -> ~14.3) - the single largest-magnitude, broadest-reaching correction found this
entire project, re-ranking a large share of the board (Gibbs, Chase, Allen, and every other true workhorse),
not a narrow edge case. Currently the SIMULATION correctly reflects this real variance/downside risk (that's
its job), while the board's own point-estimate games_est/total_points_pred/VBD are UNCHANGED - flagged as an
open, high-value, already-validated candidate fix for a future session, pending the user's explicit go-ahead
given its scale.

Regenerated both boards with the bucketing fix (740 rows each). `scripts/simulate_roster.py` verified end to
end on a 10-player sample roster (Gibbs/Chase/Allen/St. Brown/McCaffrey/McBride/Lamb/C.Brown/Willis/Mendoza) -
team season-total median ~2160, matching the corrected per-player numbers exactly (sum of player sim_means
2154.9 vs. the roster function's own team_mean, consistent).



### 2026-08-28 - durability shrinkage correction: previewed, real, but rejected (rookie/veteran inconsistency)

User asked to see the general durability-shrinkage correction (from the phase-2 entry above) actually applied
to the board before deciding whether to ship it - regenerated with `GAMES_SHRINKAGE` wired into
`estimate_games_played` (position-specific: QB -0.186, RB -0.332, WR -0.359, TE -0.313 slope on games_est,
refit on the full 2018-2025 pool after the calibrate/validate split already documented above).

**Confirmed the correction is real** (backtest was flat-to-slightly-better across all four positions: RB
0.779->0.788, TE 0.807->0.810, WR 0.805->0.811, QB 0.734->0.730), but the PREVIEW surfaced a real problem not
caught by the backtest alone: this correction only applies to the VETERAN path (`estimate_games_played`) -
rookies get games_est from a completely separate mechanism (the pick curve) that was never checked for the
same pattern. Checked directly: rookies show NO significant shrinkage pattern at any position (p=0.59-0.95
across QB/RB/WR/TE) - a genuine, mechanistic difference (a rookie's estimate comes from OTHER players' pick-
slot history, not their own trailing hot streak, so there's no "got lucky recently" effect to regress away).

That's a real, tested difference, not an oversight - but shipping the veteran-only correction as-is produced
a lopsided board: every proven veteran workhorse dropped (Gibbs 308->258 total points, #1->#2 overall; Bijan
306->255, #2->#3) while every rookie stayed exactly where they were, so unproven rookies leapfrogged
established players purely from asymmetric treatment, not real relative improvement (Jeremiyah Love #9->#1
overall, Carnell Tate #25->#8, both with 0.0 games_est change). **Reverted** (`git checkout` on season.py,
regenerated both boards back to the pre-correction state) rather than ship a result that trades one real bias
for a worse, more visible one. The underlying veteran-side finding remains real and documented above as a
validated, ready-to-revisit candidate - just not shippable alone without also resolving the rookie side.



### 2026-08-28 - rookie games curve ceiling: real artifact confirmed, statistically-correct fix tested and also rejected; team-touch-concentration hypothesis (4th crowding test) also rejected

Follow-up on the Jeremiyah Love investigation, specifically the user's concern about a crowded Arizona
backfield (Tyler Allgeier, James Conner) suppressing his workload despite being RB1 on paper.

**Confirmed a real mechanical artifact in the rookie games curve**: the raw (uncapped) log-linear fit for RB
predicts 23.17 games at pick 1, decaying only to 16.91 by pick 8 - every real pick 1-7 selection silently
collides with the `clip(upper=17)` ceiling and gets flattened to an IDENTICAL games_est=17.0, with zero
differentiation between a true #1-overall selection and the last pick of that same top tier. Checked the real
comps: only 5 RBs have ever been drafted picks 1-7 in this dataset (2010-2025) - Barkley (16 games),
Richardson (15), Elliott (15), Fournette (13), Jeanty (17) - mean 15.2, meaningfully below the flat-capped 17.

**Tried the statistically correct fix (a logit-bounded curve, naturally incapable of exceeding 17) and it
does NOT hold up.** Fit `logit(games_played/17) ~ a + b*log(pick)` instead of raw linear+clip - this
correctly differentiates every pick (RB pick 1: 16.85 vs pick 8: 15.89, a real gradient instead of a flat
line) and moves Love (pick 3) from 17.00 -> 16.57. But walk-forward validated (fit on classes before test_
season, evaluate on test_season, RB only, 2015-2025): MAE 4.71 (logit) vs. 4.56 (current linear+clip) - the
"more correct" functional form is measurably WORSE at real prediction, not better. Root cause: with only 5
real data points ever at picks 1-7, there's no way to fit a meaningfully different, validated shape there
without trading off accuracy in the bulk of the (much larger, mid/late-round) sample the curve also has to
fit. **Not shipped** - matches this project's standing rule that "more principled-looking" isn't the bar,
"actually more accurate" is (same discipline as the routes x YPRR rejection).

**Tested a 4th, genuinely new crowding-adjacent hypothesis (distinct from the three already rejected in the
2026-08-13 entry): does a TEAM's own historical tendency to concentrate or split RB touches (independent of
the specific players on the roster) predict a highly-drafted rookie's outcome?** Built `top1_share` (the
team's leading RB's share of that team's total RB touches, per team-season, REG only) as a lagged (prior-
season) team-context feature and walk-forward tested against rookie RB ppg/games residuals: pooled corr
-0.063/p=0.34 (ppg) and 0.025/p=0.70 (games); restricted to early picks (<=100) specifically, still null
(p=0.29/0.41, n=70). A clean, real null result - a team's own recent touch-splitting PHILOSOPHY does not
reliably predict how a highly-drafted rookie's workload plays out, joining the three already-rejected
hypotheses. Plausible read (consistent with why all four crowding-style tests have failed): genuine top-tier
talent tends to earn a real workload regardless of a team's recent committee habits or existing personnel -
real talent asserts itself past historical team tendencies more often than not.

**Arizona's own real context, reported honestly as informative but NOT a fittable correction**: 2021-2024
Arizona ran a fairly typical touch split (0.53-0.62 top-RB share, close to the league median 0.56), but 2025
was notably lower (0.33) - a real, recent committee approach with the existing Conner/Allgeier group. This is
a real, concrete fact worth knowing, and matches the user's stated intuition - but the league-wide test above
found this kind of signal doesn't reliably predict a rookie's OWN outcome, so it is not incorporated as a
point-estimate adjustment for Love specifically, consistent with this project's discipline against fitting a
correction to one named player's situation without general statistical support (see also the McCaffrey
old-injury pattern and the age x elite interaction, both rejected for the same reason).

**Net conclusion, reported directly rather than defended past the evidence**: neither the ceiling artifact fix
nor a 4th crowding hypothesis produced a shippable improvement to Love's point estimate or games_est. His
current board numbers (ppg_pred 15.12, games_est 17.0, sim_p10 143.0/median 238.8/p90 342.6, bust_prob 13%)
stand as the most defensible number this pipeline can currently produce - a real, historically-grounded
top-tier-RB downside range, not a claim that Arizona-specific risk is fully modeled. No code shipped from
this investigation.



### 2026-08-28 - Patrick Mahomes near-replacement-level: investigated, two known/accepted patterns compounding, not a new bug

User flagged the QB top of the board as "peculiar" - specifically, Mahomes ranking QB86 overall (VBD ~2.09,
barely above replacement) despite being a perennial elite real fantasy QB, well behind Baker Mayfield (QB44)
and Caleb Williams (QB46).

**Durability side - real injury confirmed, but tested a fix hypothesis and the data argues AGAINST it.**
Verified via web search: Mahomes tore his ACL AND LCL in Week 15 2025 (missed weeks 16-18, season-ending
surgery), but is fully recovered and cleared for 2026 - Andy Reid confirmed full strength, Mahomes says he's
hit every recovery benchmark, on track for the Sept. 14 opener. His `prev_games_played=14` sits ABOVE the
existing QB bounce-back correction's `<10` gate, so he gets zero durability credit for the absence. Tested
whether that threshold is too strict by checking real historical QBs with `prev_games_played` in [11,16]
(missed 1-6 games, the same range Mahomes falls in): a real, significant pattern (n=178, p<0.0001) - but in
the OPPOSITE direction from what would help him. `games_resid` (actual - games_est) is NEGATIVE for this
cohort (mean -1.42 raw, still negative after accounting for calibration split) - comparable players
historically play FEWER games the following season than the plain estimate already predicts, not more. Tried
a continuous (not threshold-gated) reformulation of the bounce-back correction across the full games_missed
range - it does NOT validate out of sample either (calibration fit looked real, r=0.234, p=7.8e-10, but
validation-period corrected resid got WORSE, not better: -0.545 uncorrected -> -0.750 corrected, p moved from
0.11 to 0.03). **No durability fix shipped** - the data does not support raising Mahomes' games_est, even
though we know specifically (via news, not model-visible data) that his particular injury has genuinely and
verifiably resolved. This is the same class of gap already documented for `flag_injury_affected_weeks` (the
model can only see officially-structured injury/game data, not a beat-reporter-confirmed "he's specifically,
verifiably fine now").

**Rate side - the same Ridge-shrinkage-for-elite-profiles pattern already documented for Burrow/Daniels/Lamar
Jackson (2026-08-27 entry), now confirmed to also apply to Mahomes.** Decomposed his QB Ridge prediction
(same method as the earlier Willis/Burrow work): `wavg_passing_yards_pg` (253.9 yds/game) contributes
NEGATIVELY to his own ppg_pred (-3.73) - a real multicollinearity artifact, since passing yards correlates
heavily with attempts_pg and passing_tds_pg (both already counted positively in the model), so Ridge partially
"double-discounts" raw yardage for a high-efficiency passer. `wavg_ppg` (18.92, his own real recent blended
rate) only translates to ppg_pred=16.79 - the same shrinkage pattern, not a new one.

**Net read: two independently real, already-validated modeling behaviors compounding, not a new bug.** Neither
component alone is dramatic, but a modest, data-supported durability caution (recent partial-season absence)
stacking with inherent linear-model shrinkage for an elite/unusual rate profile produces a much more jarring
combined outcome than either effect alone. No code changes shipped - both hypotheses were tested and the
evidence argued against a fix in both cases, consistent with this project's standing discipline (see also the
McCaffrey old-injury pattern and the Burrow/Daniels gap, both similarly diagnosed and left as accepted, known
limitations of the deliberately simple linear model rather than force-fit).



### 2026-08-28 - Bo Nix over Burrow/Lamar Jackson: verified real facts, tried one genuinely new angle, still no fix

Direct follow-up to the Mahomes investigation - user's real question: "am I really going to take Bo Nix over
Burrow, Lamar, etc. when I know Burrow and Lamar have been better/more elite than Bo Nix?" Bo Nix ranks QB33
(VBD 52.83) - well ahead of Lamar Jackson (QB59, VBD 24.68) and Joe Burrow (QB228, VBD -85.20, BELOW
replacement).

**Verified the real facts first, not just the model's read of them.** Bo Nix: exactly 2 NFL seasons, BOTH
full 17-game seasons, with improving efficiency (EPA/play 2.03 -> 3.72). Lamar Jackson: real elite peaks
(2019 27.71 ppg, 2024 25.32 ppg) but a real, notable decline in his most recent season (2025: only 13 games,
16.53 ppg - his worst rate since being a part-time player). Joe Burrow: real elite peaks when healthy (2022
21.92 ppg, 2024 21.93 ppg) but a real pattern of THREE separate missed-time seasons in 6 years (2020 rookie
ACL, 2023 wrist, 2025 - confirmed via web search: Grade 3 turf toe requiring surgery, 9 games missed) -
critically, three DIFFERENT, unrelated injury types, not the same body part recurring.

**Confirmed every mechanism driving these numbers has ALREADY been tested and validated by this project -
none of them show a fixable bias for this exact situation.** (1) Burrow's `prev_games_played=8` falls in the
already-tested "moderate severity" (5-9 games) cohort, already found to need no bounce-back correction. (2)
His 3-year games pattern (8/17/10) is exactly the "oscillating" short-full-short shape already tested
2026-08-27 and found not significant for QB (mean resid 0.384, p=0.12). Re-ran that exact test fresh as part
of this investigation (n=255 oscillating QB-seasons): mean resid 0.093, p=0.70 - a clean replication, not a
new result, confirming no aggregate bias. (3) The Ridge-shrinkage-for-elite-profiles pattern (documented
2026-08-27, reconfirmed for Mahomes above) also applies to Burrow and Lamar's rate predictions.

**Tried one genuinely new angle: does the INJURY TYPE matter - a chronic, same-body-part-recurring pattern
vs. Burrow's actual varied/freak-injury pattern (ACL, then wrist, then turf toe)?** A real, well-motivated,
previously-untested hypothesis. Split the already-tested oscillating cohort by whether the two short seasons'
primary injury tag (from real Out/Doubtful designations) matched or differed. Result: NOT a null finding, an
INCONCLUSIVE one - only 14 of 255 oscillating QB-seasons had a resolvable serious-injury tag on both short
seasons at all (same-type n=1, different-type n=13) - the other 241 show no "Out"/"Doubtful" designation
during their short season, matching the already-documented gap that official injury reports often stop
tracking a player once they're on injured reserve for an extended stretch (same mechanism as the Mahomes
case above). **The data cannot currently support or refute this hypothesis - not enough resolvable cases to
test it, not evidence that it doesn't matter.** A real, honest data-coverage limit, not a rejected idea.

**Direct answer to the question asked**: per everything actually testable right now, YES - the model's
current point estimate is a defensible, evidence-grounded preference for Nix's fully-proven, healthy,
improving floor over Burrow's/Lamar's higher peak-but-real-recent-uncertainty profiles, for a PURE expected-
value ranking. This is not a bug; it's several already-individually-validated real patterns compounding.
BUT this is fundamentally a floor-vs-ceiling tradeoff, which a single point-estimate/VBD ranking is not
designed to resolve - checked the Monte Carlo sim specifically for this: Burrow's own sim_p90 (307) doesn't
even exceed Nix's (363), NOT because his rate ceiling isn't respected but because his own low games_est
(11.1) caps his simulated upside even in good draws - meaning "should Burrow rank higher" reduces entirely to
"is 11.1 games a fair durability number for him," which has now been tested three ways (moderate-severity
threshold: no bias; oscillating pattern: no bias; injury-type variety: inconclusive, insufficient data) and
none support raising it. No code shipped - this is the model's honest, currently-best-supported answer, with
the one remaining open question (injury-type variety) flagged as genuinely untestable with current data
rather than closed.



### 2026-08-28 - compounding-bias hypothesis tested and SHIPPED: elite players recover from missed time better than the model assumed

Direct follow-up: user's sharper question after the Nix/Burrow/Mahomes work - "should we be that concerned
with durability?" Answered the broad version first by recalling the already-tested finding (2026-08-27):
removing durability-awareness entirely makes real predictions measurably worse (MAE 3.74 vs 2.94, ~27%
degradation) - durability matters, tested and confirmed, not re-litigated. Quantified HOW MUCH it actually
reshuffles outcomes, a new angle: ranking real historical players by rate alone vs. by real season totals
correlates at 0.93-0.94 across positions - durability is real but secondary, moving roughly 1-in-5 top-24-by-
rate players out of the top-24-by-total tier. A meaningful, non-trivial effect, not a dominant one.

**The sharper, genuinely new question this raised**: do two SEPARATELY validated, individually-unbiased-on-
average corrections (Ridge rate-shrinkage for elite/unusual profiles, and the durability discount machinery)
compound unfairly for players who land in BOTH populations at once - exactly Burrow's and Mahomes' situation.
Tested directly with an interaction regression on walk-forward residuals (`games_resid ~ is_elite +
recent_missed_time + interaction`, all positions pooled, wavg_ppg z-scored within position/season as the
"elite" measure, prev_games_played<14 as "recently missed time," 2018-2025, n=3513): the interaction term is
real and significant (coef +0.90, p=0.039). Group means tell a clean story - every OTHER combination is at or
below zero (non-elite/healthy -2.00, non-elite/missed-time -0.40, elite/healthy -1.26, all consistent with
the already-known general durability-shrinkage pattern) - but elite AND recently-missed-time is the one cell
that flips positive: +1.25 games, n=176.

**Calibrated and validated properly before shipping, same discipline as every other correction**:
calibration (2018-2022) mean +0.92 games (p=0.021), validation (2023-2025) mean +1.77 games (p=0.0009) - the
effect held up AND GREW out of sample, a strong sign this is real signal, not a calibration-period fluke.
Final constant (ELITE_RECENT_INJURY_GAMES_BOOST=1.24) is the full 2018-2025 pooled mean.

**Real, intuitive mechanism**: a true elite player missing some time is more often a real, explainable,
one-off event - they keep their job unquestioned, get real medical/support resources, aren't at risk of a
role change stacking on top of the injury. A similar absence for a replacement-level player more often
reflects both a real injury AND underlying precariousness (losing snaps/role on top of getting hurt) that
compounds against them - the model's general durability caution is reasonably calibrated for THAT population,
just not for the elite intersection.

**Shipped `apply_elite_recent_injury_durability_boost`** (season.py): adds 1.24 games to games_est for any
veteran with wavg_ppg in the top ~16% of their position (z-score >= 1.0, computed fresh each board build from
the current prediction cohort) AND prev_games_played < 14. Veteran-only (needs wavg_ppg, which doesn't exist
for true rookies) - correctly a no-op for the rookie curve, same property as every other durability
correction in this pipeline, so no new rookie/veteran asymmetry introduced (unlike the reverted general
shrinkage attempt).

**Verified on the regenerated board**: Lamar Jackson games_est 14.8 -> 16.04 (+1.24), total_points_pred
274.37 -> 294.32, overall rank 59 -> 38 - a real, meaningful improvement. Joe Burrow games_est 11.1 -> 12.34,
total 164.49 -> 182.86, rank 228 -> 186 - improved but still well below replacement, correctly reflecting that
his situation is more severe (his rate is ALSO shrunk, and his prev_games_played=8 is a more extreme absence)
than the boost alone can fully resolve. Patrick Mahomes UNCHANGED (prev_games_played=14 sits exactly AT, not
below, the <14 threshold - a real boundary miss, left as-is rather than hand-tuned to include one named
player without re-validating the threshold itself). Backtest headline numbers unchanged (board-build-time
fix, not a training-time change) - matches every other role-transition correction in this pipeline. Both
boards regenerated (740 rows each, no new NaN-merge issues).

**Net answer to "should we be concerned with durability"**: yes, moderately (validated, real, ~1-in-5 effect)
- but the SPECIFIC concern the user raised (elite players getting unfairly double-penalized) was real and is
now fixed with genuine, out-of-sample-validated evidence, not a philosophical override of the model's
caution.



### 2026-08-28 - games_est rebuilt: GBM replaces the linear-plus-patches durability formula

Direct continuation of the Dak Prescott investigation. User's question: "is .5/.3/.2 for the last 3 years the
best way to look at this? is this punishing players too much for missing games?"

**Tested the weighting-scheme question directly and empirically - answer: no, not really, and NOT via a
robust statistic either.** `HISTORY_WEIGHTS = [0.5, 0.3, 0.2]` is a SHARED constant also used for rate-stat
blending, never separately validated for durability specifically. Tested the natural "fix" for the user's
exact intuition - MEDIAN of the last 3 seasons, which would fully ignore one outlier bad year (and would
have completely rescued Dak: median(17,8,17)=17) - walk-forward evaluated across the full 2012-2025 window,
all positions: median performs WORSE than the current weighted mean in EVERY position (overall MAE 3.71 vs
3.64), as do equal weights, fewer years of history (1yr/2yr), or "max of last 2." Only a 4-year window with
a modest 4th-year weight beat the current 3-year scheme, and only marginally (~0.5-1%). Real injuries carry
genuine recurrence signal on average across the population, even when any INDIVIDUAL case (like Dak's) turns
out fine - a statistic built to ignore a bad year throws away real predictive information. The weighting
scheme itself was not the real problem.

**The real lever, tested and validated separately: GBM.** Built `fit_durability_models_by_position` (one
HistGradientBoostingRegressor per position, DURABILITY_FEATURES = prev_games_played, wavg_games_played,
prev_made_playoffs, wavg_ppg, years_past_decline_age, team_changed, cap_percent - deliberately includes
wavg_ppg, a talent proxy, unlike the old formula, letting a tree find the elite x recent-injury interaction
automatically instead of it needing hand-discovery). Backtested through EVERY season with enough trailing
history to predict at all (2012-2025, 14 seasons, minimum 391 players in any single season - user's explicit
ask for "as many seasons as possible... at least 200 players per season," cleared comfortably): QB MAE
3.164->3.117 (+1.5%), RB 3.859->3.443 (+10.8%), WR 3.598->3.197 (+11.1%), TE 3.362->3.200 (+4.8%), ALL
3.555->3.251 (+8.6%) - real, consistent, position-general improvement, strongest at RB/WR.

**User's explicit scope decision**: GBM replaces the BASE formula (the old recency-weighted average, the
general bounce-back correction, the QB-specific bounce-back refit, AND the elite-recent-injury boost shipped
earlier the same day - GBM should rediscover all of these automatically via its richer feature set) but does
NOT replace the role-transition corrections (apply_role_upgrade_durability_boost, apply_qb_backup_games_est,
apply_qb_starter_floor) - those depend on CURRENT depth-chart role, a live signal no model trained only on
trailing historical stats can see, and stay layered on top exactly as before.

**Real anomaly caught and fixed before shipping, not glossed over.** The first (unconstrained) GBM version
predicted Jahmyr Gibbs (a perfectly healthy elite RB: prev_games_played=17, wavg_games_played=16.6) BELOW
several less-healthy comps - a real instability, not just a surprising number. Checked whether this was
overfit noise or a real pattern before reacting either way: pulled the real historical rate for RBs with
prev_games_played==17 - mean actual NEXT-season games is only 13.57 (n=75), and the elite-and-perfectly-
healthy subset matching Gibbs' exact profile averages 14.07-14.42 (n=19-30). The LOW number itself is real
and validated - RB workload risk is largely independent of recent health, a genuine pattern the old linear
formula never captured at all (it had nothing to correct for a fully healthy player). But the INSTABILITY
(ranking a perfectly healthy player below LESS healthy ones, not just lower than intuition suggests) was a
real, fixable problem: added `DURABILITY_MONOTONIC_CST` (prev_games_played and wavg_games_played forced
non-decreasing; the other 5 features left unconstrained since they need to express real interactions, not a
flat rule) - verified this is a STRICT improvement, not a safety/accuracy tradeoff (walk-forward MAE
3.251->3.239, slightly better, not worse).

**Removed, not left as dead code** (matching this project's standing discipline against confusing no-op
landmines - see the reverted QB_STREAMING_DEPTH_MULTIPLIER): `estimate_games_played`, `RECENT_INJURY_
THRESHOLD`, `BOUNCE_BACK_INTERCEPT`/`SLOPE`, `QB_BOUNCE_BACK_INTERCEPT`/`SLOPE`, and
`apply_elite_recent_injury_durability_boost` with its constants - all fully superseded by the GBM model.
Also updated `compute_walk_forward_residuals` (used by the Monte Carlo simulation, phases 1-2) to fit/use
the same GBM durability model per walk-forward test season, so the simulation's residual pool matches what
the real board actually uses.

**Verified on the regenerated board (both scoring formats, 740 rows each, no new NaN-merge issues)**:
- **Dak Prescott: rank 122 -> 69, VBD -25.96 -> +10.21 (now above replacement)** - games_est 14.63, a real,
  validated improvement achieved by a properly-tested model learning from the WHOLE population, not by
  hand-patching his specific case (which was explicitly tried and rejected earlier the same day).
- Jahmyr Gibbs: games_est 14.27 (down from the old formula's 16.6, but now validated as the real historical
  rate for his exact profile, not an artifact) - still ranks #3 overall on rate alone.
- Patrick Mahomes: games_est 14.47, VBD ~0 (essentially unchanged from the earlier hand-patched investigation
  - GBM independently arrives at a similar conclusion via a completely different mechanism).
- Joe Burrow: games_est 13.13, VBD -48.41 - improved from the pre-GBM state but still clearly below
  replacement, consistent with his situation being more severe on two fronts (rate AND durability) that no
  single durability fix was ever going to fully resolve.
- 2025 single-season backtest (printed at build time, a smaller sample than the full 2012-2025 validation
  above but the number this project has historically cited as the headline): QB 0.734->0.741, RB
  0.779->0.801, TE 0.807->0.815, WR 0.805->0.820 - improved across all four positions.

This closes out the full investigation chain from this session: Mahomes (durability + rate diagnosis) ->
Bo Nix vs Burrow/Lamar (verified real facts, confirmed existing mechanisms) -> "should we care about
durability" (quantified: real but secondary, ~1-in-5 effect) -> compounding-bias test (shipped the elite-
injury boost) -> Dak Prescott (exposed the boost's limits) -> weighting-scheme test (rejected median/simpler
alternatives) -> GBM backtest and shipped as the new base durability model, replacing four separate hand-
patched corrections with one validated, richer model.



### 2026-08-28 - rookie games ceiling fix, and the mean-vs-mode question tested directly

Immediate follow-up: once veteran durability was properly discounted toward real historical rates, the
rookie curve's OWN version of the same silent-ceiling bug (already flagged as a known soft spot back on
2026-08-13) became glaring by comparison - Jeremiyah Love and Carnell Tate (both real 2026 top picks) sat at
a flat games_est=17.0, now clearly out of step with veterans who'd just been properly discounted.

**Confirmed the mechanism, quantified the real gap.** The rookie curve's raw (uncapped) log-linear fit
massively exceeds 17 at the top of the draft for RB/WR/TE (games_intercept 23.2/22.5/29.2 respectively - QB's
own intercept, 16.0, never exceeds 17, so QB was never affected) - meaning nearly every early pick silently
collided with the old flat `clip(upper=17)` and got flattened to an identical number regardless of how early
they went. Real historical top-15-pick averages: RB 14.75, WR 12.90, TE 15.17 (2010-2025).

**Learned from the earlier failed full-curve-reshape attempt (2026-08-28, logit-transform test) - fixed the
CEILING specifically instead of reshaping the whole curve.** Walk-forward tested candidate ceilings (12-17)
against real outcomes, 2015-2025: RB/WR show a small, real improvement at ceiling=15-16 (RB MAE 4.556->4.547,
WR 4.511->4.501), TE shows NO benefit from lowering (17 stays optimal, left unchanged). Shipped
`ROOKIE_GAMES_CEILING = {"QB": 17, "RB": 15, "WR": 15, "TE": 17}`, applied in both `project_rookies` and
`compute_rookie_walk_forward_residuals` (so the ceiling used for prediction and for the Monte Carlo residual
pool stay consistent) - deliberately set at 15 rather than the raw empirical top-tier average (~13-15),
leaving room rather than being maximally punitive.

**User pushed back hard and correctly on the framing, twice - both pushbacks led to real, useful additions,
not just reassurance.** First: "not everyone will miss 3-4 games, many will play 17 - shouldn't this curve be
elevated?" Second, more precisely: "we are purpose-driven for ONE singular season... we should backtest how
many players play 17 and use that as well." Rather than just asserting the mean is correct, ACTUALLY
backtested it: among players who were THEMSELVES perfectly healthy the prior season (prev_games_played==17 -
literally the best-case cohort), only 25-31% repeat a full 17-game season the following year, and only
45-50% hit 16+, consistent across all four positions. This directly answers the mean-vs-mode question with
real data rather than assumption: 17 is NOT a hidden majority outcome the mean is obscuring - the real
distribution is genuinely spread out even in the best-case cohort, so a mean-based games_est below 17 is a
fair, non-artifactual summary, not underselling durability.

**Shipped a new board column making this concrete per-player rather than just as a population statistic**:
`sim_full_season_prob` (P(simulated games_played >= 16), drawn from the same Monte Carlo machinery already
built). Required exposing `games_draws` as a second return value from `_draw_simulated_totals` (previously
only the merged total_draws was returned) - both `simulate_season_outcomes` and `simulate_roster_outcomes`
updated accordingly. This directly operationalizes "many will still play 17" as a real, per-player,
backtested number sitting right next to games_est, rather than leaving it implicit or asserted. Verified:
Gibbs sim_full_season_prob=0.54, Love=0.58, St. Brown=0.37, Jonathan Taylor (more real recent injury
history)=0.18 - sensible, differentiated numbers matching each player's real durability profile.

**Verified St. Brown ranking #2 overall (separately flagged as "crazy") is real, not an artifact**: pulled
his and Ja'Marr Chase's actual games-played history side by side - St. Brown has literally never missed more
than 1 game in 5 years (16/16/16/17/17), while Chase has a real missed-significant-time season on record
(17/12/16/17/16, the 2022 dip). The GBM durability model correctly rewards St. Brown's superior CAREER-LONG
consistency (not just his last 3 years, which look similar to Chase's) - a legitimate, data-grounded
separation, not a modeling artifact. No change made.

Regenerated both boards (740 rows each). Net effect: Love #4->#6 (VBD 122.5->107.7), Tate #9->#17 (93.6->
66.3), Tyson #31->#38 - rookies now correctly differentiated by draft slot on the games side (not just rate)
and brought into line with the newly-realistic veteran durability standard, while the simulation output
makes the "many still hit 17" reality visible and quantified rather than left implicit in a single point
estimate.



### 2026-08-28 - "are we hallucinating the goal?" - verified every claim, then closed the loop with a real GBM-for-rate test

User's challenge, after a long stretch of durability-focused work: "are we just ranking based on durability or
are we ranking for actual output? i feel like we've started hallucinating on the goal here." Asked to verify
every claim in the response rather than take it on trust - did so, in order, and found one real error along
the way.

1. **Ranking formula**: confirmed directly in code - `total_points_pred = ppg_pred * games_est` (8 call sites),
   and `compute_vbd` ranks/subtracts replacement strictly off `total_points_pred`. Durability was never a
   separate ranking axis - it's one of two multiplicative inputs into total expected output.
2. **Rate-alone correlation with real outcomes**: re-derived from scratch (not trusted from memory) - Spearman
   0.927-0.938 across all four positions, 80-84% of top-24-by-rate players stay top-24-by-total. Reproduced
   exactly.
3. **"~1-in-5 reshuffled" claim**: confirmed as the arithmetic complement of #2 (100% minus 80-84% overlap).
4. **Recent effort skewed toward durability**: confirmed via actual commit history, not impression - 6-7 of
   the last 10 commits were primarily durability work; only one touched rate, and it shipped no code (a null
   result). The rate feature set itself hadn't changed since commit 2618936, very early in the project.
5. **Caught and corrected a real error**: originally claimed "GBM was tested for ppg before, Ridge kept for
   interpretability" - checked git history for `HistGradientBoostingRegressor` in `season.py` specifically
   and found it appears NOWHERE before this session's durability work. The earlier GBM-vs-Ridge comparison
   was for the WEEKLY model (`model.py`, a different, largely dormant pipeline), not the draft-rankings rate
   model. The accurate statement is stronger than what was first said: the season-long rate model had NEVER
   been compared against anything but Ridge, at all - not a revisited decision, genuinely untested ground.

**Closed the loop with a real test, not just a promise to look into it.** Built the same walk-forward
comparison used for durability (GBM vs Ridge, same POSITION_VET_FEATURES each model already uses, 2012-2025,
14 seasons, minimum 50-148 players/season per position) - evaluated on BOTH MAE and within-season Spearman
rank correlation (the actual metric this pipeline cares about for ranking, not just point-error). Result: a
genuine, clean NULL - GBM does not meaningfully beat Ridge for rate prediction. MAE differences are all
within 1-2.5% either direction (QB/RB/TE: Ridge slightly better; WR: GBM slightly better), Spearman
differences are noise-level (within 0.001-0.01 for every position). Unlike durability (where GBM's edge was
a consistent 8-11%), there's no equivalent unexploited signal here - the rate model already has a rich,
deliberately-built feature set (9-24 features with real linear relationships), unlike durability's original
2-3-feature formula, which is exactly why GBM had real room to add value there and doesn't here.

**Net conclusion**: the recent skew toward durability work wasn't chasing a rabbit hole while a bigger,
neglected problem sat untouched - it was justified by real, confirmed bugs (four separate corrections, then
a full architecture replacement, all individually validated). The rate model, when finally given equivalent
scrutiny for the first time in the project's history, holds up as sound - no architecture change needed. No
code shipped from this investigation; a genuine, validated null result closing out the "hallucinating the
goal" concern with real evidence rather than reassurance.



### 2026-08-28 - first paid data source (FantasyPoints): loaders built, all four reports tested, none shipped

User got FantasyPoints access and provided four weekly export reports (offensive snap share RB/WR/TE/FB,
receiving route share WR/TE, receiving target share WR/TE, team-level Pass Rate Over Expectation), eventually
covering 2021-2025 after starting with just 2025.

**Infrastructure**: `src/ffmodel/paid_data.py` (new module, separate from `data.py` since these are hand-
downloaded CSVs, not programmatic pulls) - handles FantasyPoints' export quirks: wide W1-W18 format (melted
to long), a different team-code scheme (ARZ/BLT/CLV/HST vs standard ARI/BAL/CLE/HOU), multi-team players
shown as "ARZ, DEN" (first team kept), and no player_id at all - only a display name with suffixes (Jr./Sr./
II/III/IV) already stripped, requiring a name crosswalk against this project's own weekly_stats
(`build_name_crosswalk`, same suffix-stripping applied for matching). Files live in `data/paid/<year>/`,
gitignored (paid third-party data, not ours to redistribute even in a private repo - see .gitignore).

**Real data-quality catch before analysis**: verified every file's own `Season` column against its folder
before trusting the multi-year set - found `data/paid/2024/proeReportExport (1).csv` actually contained 2025
data (a real misfile), caught before it could poison the test. User re-downloaded the correct file; re-
verified clean. Also found and fixed a real team-code gap: 2021 PROE failed to map "Football Team"
(Washington's name before the 2022 "Commanders" rebrand) - added to `MASCOT_TO_TEAM`.

Match rates (player-level reports, name crosswalk): 90.3-94.7% across all 5 seasons, consistently - the
unmatched ~5-10% is dominated by fullbacks (a position this project doesn't track at all) and deep-bench/
1-3-game players; one real, notable gap (Travis Hunter, 2025) traces to a pre-existing hole in nflreadpy's
own weekly_stats, not a crosswalk bug.

**Tested all four reports, walk-forward where the 5-season depth allowed it (2022-2025 test seasons, lagged
so each season's report predicts the NEXT season - same convention as SOS/vacated-opportunity elsewhere in
this pipeline) - none shipped:**

1. **PROE (team-level Pass Rate Over Expectation)**: real same-season relationship with real outcomes (QB
   r=0.392, WR r=0.135, TE r=0.107, all p<0.05 - not spurious) - but ZERO marginal predictive value once
   lagged for next-season use, at every position (QB/RB/WR/TE all p=0.44-0.64 against the existing model's
   own residual). Team PROE persists only moderately year to year (r=0.479 - real scheme shifts happen), and
   whatever real "pass-heavy team helps its pass-catchers" signal exists is already absorbed into each
   player's own trailing usage stats, which the model already has. Not shipped.
2. **WR route/target share**: near-total redundancy with what this project already computes internally from
   free nflreadpy data - target_share correlates at r=0.986, routes_run_pg at r=0.952 with the paid
   equivalents (same underlying signal, different source). No marginal value beyond what's already there
   (p=0.06-0.45). Genuinely useful side-finding: this is real, independent, paid-data confirmation that the
   existing free-data-derived features are accurate, not just a null result.
3. **TE route/target share**: the ONE report that showed a real-looking pooled signal (target_share r=0.120
   p=0.018, route_share r=0.124 p=0.014, n=390) - but split into a proper calibrate(2022-2023)/validate
   (2024-2025) check, NEITHER survives independently (calib p=0.05-0.06, valid p=0.08-0.13 for both). Same
   direction and magnitude in both halves, consistent with a real-but-underpowered signal rather than pure
   noise, but doesn't clear this project's bar for shipping - the pooled significance was an artifact of
   combining both halves into a bigger sample, the same trap this project has been burned by before. Not
   shipped; worth revisiting if more seasons of TE-specific charting become available.

**Net conclusion**: all four reports tested with real rigor, none justified a pipeline change this round -
an honest, complete null result, not a wasted effort. The loader infrastructure (`paid_data.py`,
`build_name_crosswalk`, the verified 5-season combined data) is real and kept for future paid-data drops or
a different hypothesis, even though this round's specific angles didn't pan out.



### 2026-08-28 - unrostered-veteran games_est: real, large, general fix (Tyreek Hill investigation)

User asked to look into Tyreek Hill's `team=NaN` gap specifically - he's currently unsigned and recovering
from a serious injury. Verified the real situation via web search before assuming anything: Miami actually
RELEASED him (not just an unresolved data gap - he genuinely has no team), and the most recent reporting has
him still saying he has "no power" in his leg with no set 2026 return timeline. `team=NaN` is CORRECT here,
not a bug - both nflverse and Sleeper are right that he has no team.

**The real, fixable question was different: does games_est account for currently having no roster spot at
all?** It didn't - `DURABILITY_FEATURES` (the GBM durability model's inputs) is built entirely from trailing
performance/health stats, with no signal for current roster status. Hill's games_est (7.31) was computed as
if he were a normal rostered veteran with his exact recent injury history, with no awareness he currently has
no team to report to. Checked the scope first: 58 players on the current board share this null-team
situation, not just Hill (DeAndre Hopkins, Russell Wilson, Nick Chubb, Tyler Lockett, and more) - so this
needed a general fix, not a Hill-specific patch.

**Tested using the same contemporaneous-depth-chart methodology already validated elsewhere in this pipeline**
(role security discount, QB backup games_est) as a real historical proxy for "had no team at this point in
the year": for 2019-2024, checked whether being ABSENT from every team's real week-1/2 depth chart - despite
having enough trailing history to get a real games_est - predicts a bias beyond what the durability model
(no roster-status feature) already accounts for.

Result: a real, LARGE, general effect, not position or injury-specific. Split by whether the player's recent
health record looked normal or already-injury-shortened:
- **Unrostered + recent injury** (prev_games_played<8, Hill's exact shape): mean games_resid -1.82 (p<0.0001,
  n=256) - real games played averaged only 4.27, not the ~7 the trailing-stats-only model would give.
- **Unrostered but otherwise healthy** (prev_games_played>=8, e.g. an aging veteran cut with no obvious
  injury): mean games_resid -2.96 (p<0.0001, n=216) - an even LARGER effect, real mean games played only
  5.68. Makes sense: no injury to explain the gap means an even stronger "the market has passed on them"
  signal than an injury does.

Calibrated (2019-2021) and validated (2022-2024) separately for both buckets - both replicate almost exactly
out of sample (injured: 4.63 vs 3.96 actual games in each half; healthy: 5.65 vs 5.70 - both p<1e-7 in BOTH
halves, one of the cleanest replications this project has found).

**Shipped `apply_unrostered_games_est`** (season.py): REPLACES games_est (matching the "replace, don't patch
a structurally uninformative base" precedent from the role-upgrade durability redesign - the player's own
trailing stats are genuinely uninformative here, what matters is roster status, which the model has zero
signal for) for any veteran with `team` still null after `apply_current_team_from_sleeper`, using the
appropriate bucket (`UNROSTERED_GAMES_EST = {"injured": 4.27, "healthy": 5.68}`). Applies to all 58 affected
players, not just Hill, regardless of position.

**Verified on the regenerated board**: Tyreek Hill games_est 7.31 -> 4.27, total_points_pred 89.9 -> 52.5,
overall rank 38 -> 245 - a real, substantial, evidence-based correction reflecting his genuinely uncertain
situation, not a name-targeted patch (he happened to be the highest-value player in the affected population,
which is why he was the one flagged, but the fix is general). DeAndre Hopkins, Russell Wilson, Nick Chubb,
and the other 54 affected players moved similarly. Backtest headline numbers unchanged (board-build-time fix,
not a training-time change) - matches every other role-transition-style correction in this pipeline.
Regenerated both boards (740 rows each, no new NaN-merge issues).



### 2026-08-29 - null-team root cause (real gap found and fixed) and games_est shrinkage retested under GBM (null result)

Picked up two open threads flagged at the end of the previous session: (1) WHY 58 players have no resolvable
team in either nflverse or Sleeper, and (2) whether the general games_est shrinkage correction (tested real,
but reverted 2026-08-28 for creating a rookie/veteran inconsistency) should be revisited now that games_est
is GBM-based rather than the old linear formula it was originally tested against.

**Thread 1 - real, fixable gap found: a live depth-chart feed updates faster than both existing team sources.**
Verified a sample of the 58 via web search before assuming anything (matching this project's standing
practice) rather than trusting stale training knowledge for current 2026 facts: confirmed Nick Chubb actually
retired (Aug 22, 2026) and Hopkins/Lockett/Ekeler are all real, current free agents - `team=NaN` is CORRECT
for all of them, not a bug. But cross-checking the full 58 against `current_depth_chart.parquet` (loaded
every pull but, until now, only ever used for `pos_rank`, never `team`) found 11 of the 58 DO have a real
team there despite being absent from both nflverse rosters AND Sleeper's player list - most notably Najee
Harris, confirmed via web search to have signed a one-year deal with the Giants in August 2026, so recently
that neither of the other two (slower-updating) sources had caught up, while the depth chart already had him
at RB, pos_rank 3, team NYG. Depth chart's own `team` column already uses the same standard codes as
everywhere else in this pipeline (ARI/LA/LAC/LV) - no TEAM_CODE_FIXES-style normalization needed.

Shipped `apply_depth_chart_team_fallback` (season.py) - a third tier after nflverse (periodic) and Sleeper
(live but still has real gaps), filling any `team` still null after `apply_current_team_from_sleeper` from
the depth chart, never overriding an existing value. Wired into build_draft_rankings.py between the Sleeper
override and `apply_unrostered_games_est`, so recovered players get their real, role-aware games_est (via the
normal depth-chart-rank machinery) instead of the generic unrostered-veteran fallback. Verified: Najee Harris
now resolves to NYG with games_est=6.13 (role-security-discounted RB3 behind Skattebo/Tracy/Singletary, not
the flat 5.68 "unrostered but healthy" number he'd have gotten otherwise). 47 of the original 58 remain
correctly unresolved (real free agents/retirees) - down from 58, not eliminated entirely, which is the right
outcome since most of the population really is unrostered. Both boards regenerated (740 rows each, unchanged
row count - a pure team-resolution and games_est-precision fix, not a population change).

**Thread 2 - retested under GBM, found a real-but-narrow effect that did NOT survive out-of-sample MAE
testing - not shipped, a genuine null result.** Used the existing `compute_walk_forward_residuals`/
`compute_rookie_walk_forward_residuals` infrastructure (already GBM-based since the 2026-08-28 replacement)
to re-run the same bias-by-games_est-bucket check the original (reverted) correction was built from. Found a
real, statistically significant negative bias specifically in the games_est>=15 tier (mean -2.01, n=107,
p<0.0001), replicating in both calibration (2018-2022: -2.24, p=0.0003) and validation (2023-2025: -1.83,
p=0.001) halves - unlike the original broad, whole-population linear-slope bias the old formula had, this is
narrow (only 18 of 740 players on the current board sit in this tier, mostly durable QBs) and doesn't
obviously recreate the rookie-vs-veteran inconsistency that sank the earlier attempt (rookies barely reach
this tier at all - RB/WR are capped at 15 by ROOKIE_GAMES_CEILING, and the few QB/TE rookies that do reach it
show no significant bias, p=0.73, n=28).

But digging into the DISTRIBUTION (not just the mean) before shipping anything - matching this project's
established discipline of checking whether a plausible-looking bias is actually a broad population effect or
a few outliers dominating a mean - found the -2.0 mean is driven almost entirely by a real but small (20%,
n=21) subset of genuinely catastrophic, unpredictable injuries (mean -8.82 games for that subset); the other
80% has mean -0.34, median +0.07 - essentially unbiased. A Wilcoxon signed-rank test on the median is still
technically significant (p=0.0003, driven by n=107's statistical power more than a large real effect), but
the decisive test was practical, not just statistical: swept correction magnitudes from 0 to -2.24 (the
calibration-fit constant) and scored each against VALIDATION-period MAE, the same real-accuracy standard
already used to reject the median-of-3-years and logit-rookie-curve ideas. Result: the MAE-minimizing shift
on held-out data is ~0 (best around -0.2, barely distinguishable from no correction at all), and MAE gets
monotonically WORSE the larger the correction gets (3.077 uncorrected -> 3.458 at the full calibration
constant) - the opposite of what would justify shipping a fix. **No correction shipped.** This is a clean,
honest confirmation that the GBM durability model replacement already resolved the real, broad-based bias the
old linear formula had; what's left in the extreme top tier is real but unpredictable tail risk (a handful of
genuinely unforeseeable season-wrecking injuries among otherwise-healthy players), which the Monte Carlo
simulation's residual-based variance is already the right tool for (it's designed to show this kind of
downside risk in the distribution, not something a point-estimate shift should try to chase away) - not a
gap in the point estimate itself.



### 2026-08-29 (cont'd) - Garrett Wilson case: found and fixed a real bug in the injury-affected-week flag

User's broader worry after the last round of fixes: "we're not getting durability type items right and it is
improperly discounting players we should be higher on," pointing to Garrett Wilson as an example (same case
flagged but not investigated on 2026-08-27). Investigated concretely rather than reacting to the general
worry in the abstract.

**Root cause, verified before assuming anything.** Wilson's 2025 weekly_stats shows only 7 real games (weeks
1-6, then week 10 at 0.0 points, nothing after). Verified via web search: real knee injury - Doubtful wk7,
Out wk8, returned wk10 after the bye and immediately re-aggravated it (0.0 points that game), shut down for
the year. Fully healthy and cleared for 2026 training camp per July reporting; considered a top-15-ish WR by
outside analysts. His wk10 0.0-point game - clearly a "played hurt, understates true talent" week, exactly
what `flag_injury_affected_weeks`/`aggregate_healthy_season_stats` exists to exclude from trailing rate
stats - was NOT being excluded. Traced the real injury report (`injuries.parquet`): Doubtful(wk7,Knee) ->
Out(wk8,Knee) -> [bye wk9] -> Questionable(wk10,Knee). Two independent bugs in the flagging logic broke the
chain: (1) `is_hurt` only counted Questionable/Doubtful, so wk8's "Out" didn't count as continuing the injury
at all - backwards, since Out is if anything a MORE serious signal than Questionable/Doubtful, not a reason
to reset the streak; (2) adjacency required the literal next calendar week (`week == prev_week + 1`), so the
wk9 bye broke continuity between wk8 and wk10 even though it's the same uninterrupted absence.

**Checked real scope before shipping** (matching this project's standing practice): broadened `is_hurt` to
include "Out" and relaxed adjacency to tolerate a gap of up to 2 weeks (covers exactly one bye, not an
arbitrary gap that could bridge two unrelated same-body-part dings months apart). Raw flagged-row count
roughly tripled (6,890 -> 18,118), but most of that is "Out" weeks getting flagged, which is a no-op (no stat
line to exclude when a player didn't play). The real-world effect - weeks with an actual stat line AND a
Questionable/Doubtful tag that are newly excluded - is 471 real player-weeks across 347 distinct players,
2010-2025. Spot-checked the 2025-specific list against the current board: catches real, well-known 2025
injury situations beyond just Wilson - Tee Higgins, Drake London, D'Andre Swift, Brian Thomas Jr., Rhamondre
Stevenson, Marvin Harrison Jr., Rome Odunze, Chris Godwin, and more.

**Re-ran the full walk-forward backtest before shipping**: flat/noise-level (QB 0.731->0.728, RB
0.796->0.797, TE 0.815->0.813, WR 0.818->0.818 Spearman; the small top-24-hit-rate dips at RB/WR are single-
player flips in a 24-player cutoff for one test season, not a real signal). No regression - shipped.

**Verified on Wilson specifically**: ppg_pred 9.92 -> 10.27, games_est 12.63 -> 12.97, total_points_pred
125.25 -> 133.20, position_rank 28 -> 24 (now inside a startable WR2 range), VBD 9.83 -> 17.08 - a real,
mechanically-justified improvement. **Honestly incomplete, not fully resolved**: his wk6 game (1.3 points,
plausibly when the injury actually happened mid-game) has NO injury-report entry at all for that week - the
official Friday report only started tracking him from wk7 - so it can't be caught by this or any report-based
mechanism. This is the same class of gap already documented for the CeeDee Lamb 2024 case (the injury report
tracks "will they play," not "are they compromised," and doesn't retroactively flag the week an injury
actually occurred) - a real, known, data-availability limit, not something left unfixed by oversight. Both
boards regenerated with the fix.



### 2026-08-29 (cont'd) - return-from-absence exclusion (RB/WR only), and an honest QB power gap left open

User asked to keep digging for Wilson-shaped cases rather than stop at the one fix. Scanning the board for
players with a partial 2025 season and a game well below their own median surfaced a distinct, broader
pattern beyond the chain-continuity bug just fixed: a player's FIRST game back after a real 3+-week injury
absence often underperforms their own established rate, even when that return game gets no fresh
Questionable/Doubtful tag at all (so flag_injury_affected_weeks structurally can't catch it - it only looks
at the calendar week's own report status).

**User's explicit instruction mid-investigation: "we have to get this right, verify with multiple sources."**
Cross-checked the general phenomenon against a peer-reviewed source (PMC, "The Use of Fantasy Points to
Evaluate Return-to-Play Performance After Time-Loss Injuries in the National Football League") - found -0.50
ppg overall, largest at QB (-1.95) and WR (-0.33) - independently confirms the pattern exists in real NFL
data, not just this project's own numbers. Verified two concrete 2025 anecdotes via web search rather than
trusting the raw data alone: Joe Burrow's 9-game turf-toe absence and week 13-15 return window matched
exactly; Jayden Daniels' flagged week 14 (2.72 pts on his own 17.74 median) turned out to be even more
direct than "rust" - he re-injured the SAME elbow mid-game on a tackle attempt and was pulled from a 31-0
loss, fully explaining the score.

**User's second pushback, also correct and directly acted on: "we can't just blanket this stuff, everyone's
games played and situations can be different."** Was about to apply this as one flat rule across all
positions - stopped and tested position-specific MAE improvement (calibrate <=2020, validate >2020) instead
of assuming the pooled signal generalizes. Real, validated split: RB holds up (mean resid -0.87, p=0.05,
MAE 3.92->3.68 on held-out data, still significant in just the shortest 3-4-week-gap cohort, p=0.002); WR
is real but weaker (MAE 3.72->3.60, short-gap cohort p=0.003, though the full validation split alone is
p=0.14); TE shows literally nothing at any cut (validation mean resid -0.09, p=0.86 - statistically zero,
not just "not significant"). Also confirmed this isn't just re-solving the already-shipped chain-fix: of 970
real RB/WR return-from-absence candidates (2010-2025), 681 (70%) are genuinely new exclusions.

Shipped `flag_return_from_absence_weeks` (season.py), gated to RB/WR only via `RETURN_FROM_ABSENCE_
POSITIONS`, wired into `aggregate_healthy_season_stats` alongside the existing chain-based flag. Re-ran the
full backtest before trusting it: QB and TE Spearman came back BYTE-IDENTICAL to the pre-fix run (0.728399
and 0.813104 to six decimals) - direct confirmation the position-gating works exactly as designed, zero
leakage into untouched positions. RB/WR moved within noise (RB 0.797->0.793, WR 0.818->0.820). Ran the whole
pipeline twice end to end per the user's request to confirm stability - both runs produced byte-identical
backtest numbers, fully deterministic.

**QB - user pushed back a third time ("are we sure we shouldn't ship QB-specific scenarios?") and this
pushback caught a real analysis error, not just a disagreement.** Re-examined rather than defending the
original call: QB's own test (n=116, the smallest of the four positions by a wide margin) showed mean resid
-0.99 with a 95% CI of [-2.47, +0.49] - THAT INTERVAL FULLY CONTAINS the published study's -1.95 ppg QB
estimate. Computed the minimum detectable effect at 80% power for this sample size: 2.11 ppg, larger than
what was even observed. **The earlier "QB shows no signal" framing was wrong**: QB's test was genuinely
UNDERPOWERED, not evidence of a null effect. Real, structural reason for the smaller QB sample: there are
only 32 starting jobs league-wide and a QB who misses 3+ weeks is often permanently replaced by a backup for
the rest of the season rather than returning himself, so real "same-QB return from a real absence" events are
inherently rarer than the equivalent RB/WR events.

**User pushed a fourth time ("I still think we should be utilizing for all scenarios, not ruling out on
position") - re-checked TE with the same rigor just applied to QB rather than treating TE's earlier
validation-split result as settled.** TE's validation-SPLIT estimate (-0.09, which looked like a clean zero)
turned out to be a smaller, noisier slice of a fuller story: the full POOLED sample (n=256, all seasons, not
just the >2020 validation half) gives mean -0.29 with 95% CI [-0.82, +0.24] - a tighter interval than QB's
(more data, smaller intrinsic variance), but still genuinely unable to rule out a real, modest effect. Same
underpowered shape as QB, not a confirmed null.

**Decisive test: re-ran the actual end-to-end backtest (the 2025-holdout Spearman this project treats as its
headline validation number everywhere else) with all four positions included, rather than continuing to argue
from split-sample p-values alone.** Result: QB improved meaningfully (0.728->0.745), TE improved slightly
(0.813->0.818), RB/WR unchanged (no logic difference for them - confirms this isn't just noise from touching
unrelated code). No regression anywhere. **Shipped position-blind (`RETURN_FROM_ABSENCE_POSITIONS` includes
all four positions)** - the real, trusted validation metric settled what the smaller split-sample tests
couldn't. Ran the full pipeline twice end to end to confirm determinism before trusting any of this - both
runs produced byte-identical backtest numbers to six decimals.

Net lesson worth keeping: a "not significant" result from a SPLIT sample (calibrate/validate, which halves an
already-modest n) can look like a confirmed null when it's really just underpowered - checking the full
pooled estimate's confidence interval (not just its own split p-value) and, where possible, validating against
the project's actual real-world backtest rather than stopping at a synthetic split test, is the more reliable
way to tell the two apart. Both boards regenerated and verified deterministic (740 rows each, two identical
runs, all four positions).



### 2026-08-29 (cont'd) - REVERTED both injury-week-exclusion fixes: a real, decisive test the earlier validation missed

User asked to look at Kenneth Walker III (team-change role increase) and Brock Bowers (ranked "several rounds
past when he's going" per real market, specifically citing a Raiders insider quote about a record-breaking
target-share plan). Investigating Bowers surfaced something much bigger than his own case.

**Bowers' flagged "return game" (2025 wk9, after a real 4-week knee absence) was his BEST game of the season
(31.3 pts) - and the return-from-absence exclusion shipped earlier today was blindly throwing it out
regardless of outcome.** This directly contradicted the mechanism's own premise (a return game understates
true talent) and was exactly the kind of situational blindness flagged earlier in the session ("everyone's
situations can be different").

**Built a genuinely decisive test rather than just patching Bowers' case: predict each affected player's REAL
NEXT-SEASON ppg (not same-season residuals, not a single test-season Spearman snapshot) using three versions
of the trailing average - no exclusion, chain-fix only, chain-fix + return-exclusion - pooled across 15+
years.** Result, and it overturned both fixes shipped earlier today:
- Return-from-absence exclusion: significantly WORSE at predicting real future ppg, both in its own target
  population (n=858, MAE 2.415->2.476, p=0.002) and pooled across the whole dataset (n=4681, p=0.0007).
- Chain-continuity fix (the Wilson "Out status + bye week" broadening): isolated to just the 720 player-
  seasons it actually affects, WR shows significant harm (p=0.0037, MAE 2.295->2.391) and TE trends harmful
  (p=0.13, underpowered); QB/RB are statistical noise either way. No position shows a validated benefit.

**Root cause of why the earlier same-day validation missed this**: removing a game from a trailing average
always adds variance from a smaller sample, and a persisting injury may carry real forward-looking risk that
shouldn't be fully erased from the signal - neither cost is visible in a same-season residual check or a
single test-season rank correlation, only in a real, pooled, next-season prediction test. **Reverted both**:
removed `flag_return_from_absence_weeks` entirely, restored `flag_injury_affected_weeks` to its original
narrow form (Questionable/Doubtful only, exact week+1 adjacency). Backtest returned to the EXACT pre-session
baseline (QB 0.731231/RB 0.796325/TE 0.814827/WR 0.817914, matching to six decimals) - confirms the revert is
clean. This is now the documented, generalizable lesson for all future durability/injury feature work in this
project: validate against real next-season outcomes pooled across many years BEFORE shipping, not a single
test season's rank correlation - the Wilson case that started both fixes was a real, individually-verified
anecdote, it just never generalized into a validated population-level improvement (the same shape as the
reverted age x elite interaction, QB streaming multiplier, and general games_est shrinkage).

**Kenneth Walker III / team-changed role increases: real gap found, addressed via a different, validated
route.** Verified his situation: signed a 3-year, $45M deal with KC (the richest FA RB contract in NFL history
per contemporaneous reporting), fresh off Super Bowl MVP honors, specifically to upgrade a KC rushing attack
that ranked 25th in yards/game. Dumped the fitted RB Ridge coefficients directly: `team_changed` = -1.27 ppg,
a FLAT penalty applied identically whether a player lost his job and signed for scraps or, like Walker, signed
a record deal to be a desperately-needed lead back - the model has no feature that distinguishes direction of
a team change. `cap_percent` (already a contemporaneous, un-lagged feature - a contract is known at prediction
time, unlike performance stats) should partly counteract this, but Walker's 2026 cap_percent is a modest 0.019
(same real backloaded-contract structure documented elsewhere in this pipeline for big free-agent deals), which
doesn't clear the same numeric bar as an established veteran's raw cap share.

**User's specific ask: test whether contract share of cap correlates with usage, by position, since RBs/TEs
are paid far less than QBs in raw terms.** Verified before building anything: real, significant same-season
correlation between `cap_percent` and real usage (season snap share, 2010-2025) at every position (QB r=0.39,
RB r=0.51, WR r=0.49, TE r=0.51), and the correlation gets STRONGER at every position when cap_percent is
ranked WITHIN POSITION instead of used raw (QB 0.39->0.43, RB 0.51->0.54, WR 0.49->0.62 - the biggest gain,
TE 0.51->0.57) - confirms the scale-difference concern is real, not just theoretical: median cap_percent by
position is QB 0.035, WR/TE 0.006, RB 0.005 - a QB's MEDIAN contract share alone is ~6x every other position's,
so a raw dollar-share threshold that reads as "a real investment" for a QB is unremarkable for an RB and vice
versa.

**Shipped `cap_percent_pos_rank`** (season.py, `add_contract_signal_features`) - cap_percent's percentile rank
within the same season+position, added ALONGSIDE the raw value (not replacing it) to `COMMON_VET_FEATURES`.
Validated with the rigor this session's revert just re-established: walk-forward tested across SIX independent
test seasons (2020-2025, not just one), isolating this single feature's effect (with vs. without, same
training data otherwise) - improved BOTH Spearman and MAE at every position, every season pooled: QB Spearman
0.691->0.699 (MAE 4.021->3.988), RB 0.746->0.752 (MAE 2.630->2.587), TE 0.746->0.754 (MAE 1.557->1.556, near-
flat but Spearman clearly better), WR 0.792->0.801 (MAE 2.123->2.082) - a real, broad, position-general
improvement, not a single-season artifact. Real board effect: Kenneth Walker III's ppg_pred 9.81->10.56,
overall rank 57->50, RB23->RB21, VBD 16.23->20.69 - his real, market-leading RB contract now counts for
something instead of being swamped by the flat team_changed penalty.

**Brock Bowers - diagnosed further, not yet fixed, flagged as an open next step.** His remaining gap traces to
`games_est` (11.88, well below TE1 Trey McBride's 14.27) despite Bowers having the HIGHER snap share of the
two (0.921 vs 0.918) - not a contract issue, since he's still on his rookie deal. Verified his real 2025
injury via web search: a genuine, acute PCL sprain + bone bruise from a Week 1 hit, missed ~5-6 games, and is
now reported "100 percent" for 2026 training camp with no lingering concerns - exactly the "elite player, real
injury, clean recovery" pattern this project already built a mechanism for (the elite-recent-injury durability
boost, since folded into the GBM durability model's own feature set). Hypothesis, not yet tested: the GBM's
"elite talent" detection runs off `wavg_ppg`, and Bowers' own wavg_ppg (~9.1) doesn't read as elite in HALF-PPR
terms even though his underlying USAGE (92% snap share, high target volume) clearly is - half-PPR compresses
the value of a catch-volume-heavy TE relative to a big-play scorer, potentially masking his real elite-ness
from any wavg_ppg-keyed "give this player durability leniency" logic. Not tested or shipped this session -
flagged as the concrete next thing to check (does a usage-based elite-detection, e.g. target-share percentile
instead of/alongside wavg_ppg, produce a validated durability benefit for this specific player profile).

Both boards regenerated with the revert + the new cap_percent_pos_rank feature (740 rows each).



### 2026-08-29 (cont'd) - usage-aware durability feature shipped (RB/TE only), Bowers gap partly closed, honestly not fully

Followed up on the open Bowers hypothesis flagged at the end of the last entry: does the durability GBM's
"elite talent" detection (keyed off wavg_ppg) miss a high-usage, catch-volume player whose raw half-PPR ppg
doesn't read as elite even though his real opportunity (target share) clearly is?

**Tested before shipping, same multi-season rigor this session re-established after the injury-flag revert.**
Added `wavg_target_share` to the durability feature set and walk-forward tested across 6 independent seasons
(2020-2025), by position: RB improved (MAE 3.363->3.341) and TE improved (3.075->3.062); QB was flat/no signal
(3.054->3.053 - target share isn't a meaningful concept for a passer); WR was slightly WORSE (3.164->3.172,
small but consistently wrong-direction). Also tested directly on the narrow cohort this is actually meant to
help (top-quartile wavg_target_share within position AND a recent short season, prev_games_played<14 - Bowers'
exact profile): the BASE model systematically under-predicts this cohort's real games_played (RB resid +0.77,
TE resid +1.79 games), and adding wavg_target_share narrows both gaps (RB +0.77->+0.63, TE +1.79->+1.66) -
real, if modest, movement in the right direction. WR's own cohort residual was already near zero either way,
consistent with WR not needing this signal.

**Shipped RB/TE only** (`DURABILITY_USAGE_FEATURE`/`DURABILITY_USAGE_POSITIONS` in season.py), matching this
session's established "don't blanket, check by position" rule - required making the previously-flat, shared
DURABILITY_FEATURES list position-aware (`durability_features_for_position`/`durability_monotonic_cst_for_
position`), used by both `fit_durability_models_by_position` and `predict_durability` (and automatically by
`compute_walk_forward_residuals`, which calls both). Verified on the real backtest: QB and WR Spearman came
back BYTE-IDENTICAL to the pre-change run (0.732959 and 0.808578) - confirms clean position-gating, zero
leakage into untouched positions; RB improved 0.798885->0.802010, TE improved 0.821432->0.825065.

**Board effect on Bowers, reported honestly rather than oversold**: games_est 11.88->12.01 (+0.13, matching
the small effect size found in testing - this was never going to be a full fix, just a validated, modest
correction). His overall rank barely moved (66->65) because OTHER high-usage TEs (George Kittle, games_est
12.67) picked up a similar boost from the same fix, raising the position's whole bar along with him - a real,
honest side effect of a position-general (not player-targeted) correction. **The larger gap between Bowers'
board position (65th, TE4) and his real 2026 market ADP (~pick 22-34, TE2) remains substantially open.** This
session traced and fixed one real, validated, evidenced mechanism (durability under-crediting elite-usage-
but-modest-raw-ppg players) but did not find or claim a full resolution - the remaining gap may be a genuine,
harder question (does half-PPR structurally undervalue a catch-volume-over-efficiency TE profile relative to
how real drafters value him, independent of any fixable model bug) worth a dedicated future investigation
rather than force-fitting another correction onto one named player without equivalent evidence.

Both boards regenerated (740 rows each) with all three of this session's validated changes: the injury-flag
revert, cap_percent_pos_rank, and the RB/TE usage-aware durability feature.



### 2026-08-29 (cont'd) - a real, layered TE durability boost, and closing the PPR/half-PPR anomaly

User pushed to keep digging on Bowers specifically ("we need to figure out why we're so far off"), and
separately re-raised the standing worry about durability being over-punished generally. Addressed both:
confirmed directly (not just reasserted) that the BROAD version of that worry was already tested and
rejected earlier in this project (assuming every starter plays a full season is measurably WORSE than the
model's own estimate - MAE 3.74 vs 2.94) - what actually works is narrow, evidenced corrections, and this
round found a real one.

**Dumped Bowers'/McBride's/Kittle's full durability feature vectors side by side**: all three have nearly
identical wavg_ppg (12.08-12.64 - genuinely clustered on talent), so the real driver of Bowers' games_est gap
is wavg_games_played (13.875 vs McBride's near-perfect 16.7) - McBride simply has a cleaner recent health
record. Re-checked the elite-usage+recent-injury TE cohort (already flagged as an open thread) after the
usage-feature fix: the GBM, even with wavg_target_share included, still leaves a real, systematic ~1.66-game
under-prediction for this cohort - only partially closed (was 1.79), not resolved. Plausible cause: the cohort
is small (n=72 pooled TE-seasons across 11 years) - thin for a tree ensemble to isolate a clean interaction.

**Tested a LAYERED, board-time correction on top of the GBM (same established pattern as apply_role_upgrade_
durability_boost), not a bigger GBM feature-engineering push.** Walk-forward calibrated (2015-2020) and
validated (2021-2025) on the residual AFTER the already-usage-aware GBM's own prediction, to avoid double-
counting: TE validation-period residual went from +1.104 games uncorrected (p=0.11) to +0.091 corrected
(p=0.89) - lands almost exactly on zero out of sample, a clean validation. Tested the identical cohort/
methodology for RB too and explicitly REJECTED it there - the calibration-period sign doesn't even match what
validation needs (applying it makes RB's validation residual WORSE, +1.405->+1.902) - matches this session's
now-repeated "don't blanket, check by position" rule.

**Shipped `apply_te_elite_usage_durability_boost`** (season.py) - TE only, gated on wavg_target_share >=0.125
(the real 75th-percentile threshold within TE, computed from 2010-2025 history) AND prev_games_played<14,
adding +1.05 games to games_est (the full-data pooled constant). Required adding `wavg_target_share` to the
board's retained columns (it was being computed but dropped before this point in the pipeline) in both the
vet and rookie board schemas (NaN for rookies, correctly making the gate a no-op for them).

**Verified on Bowers**: games_est 12.01->13.06 (+1.05 exact), total_points_pred 116.23->126.39, overall rank
65->59. George Kittle (also elite target share, also a recent short season) picked up the identical +1.05 and
moved similarly (45), so the two moved together rather than Bowers closing ground on him specifically - an
honest, expected side effect of a position-general (not player-targeted) fix.

**User's continued, fair pushback ("still doesn't feel like a good enough change") led to finding one more
real thing, not just reassurance: the PPR-board anomaly flagged two entries ago (Bowers ranking WORSE in PPR
than half-PPR, which is backwards for a high-catch-volume player) was checked again on the freshly-rebuilt
PPR board and is GONE** - it was a stale read from before this session's fixes (cap_percent_pos_rank and the
TE durability work hadn't been applied to that PPR snapshot yet). On the current, fully-updated PPR board
(the format closer to how real market ADP is typically quoted), Bowers is TE3, overall 47th - a real,
substantial improvement from where the earlier snapshot had him (TE10, 88th). Real market ADP is ~pick 22-34
- so a real gap remains (roughly 1-2 rounds), but it's no longer the "wildly backwards" picture flagged
earlier; McBride (25th) and Kittle (39th) both sit ahead of him on real, evidenced grounds (McBride's clean
health record, both players' fully-credited elite usage) rather than an unexplained anomaly.

**Honest state of the remaining gap**: not fully closed, and not chased further this round without new
evidence to test - the most likely remaining explanations are qualitative signal this project's data sources
structurally can't see (the Paganetti-quoted coaching intent to feed him at a historic rate, verified real but
not something any nflreadpy source captures) or a genuine model-vs-market difference in how much credit a
still-unresolved injury history deserves once "clean recovery" is reported but not yet proven on the field -
neither is a fixable bug with current data, matching this project's established practice of naming a real,
evidenced limitation rather than force-fitting another correction without support.

Both boards regenerated (740 rows each) with the TE durability boost included.



### 2026-08-29 (cont'd) - Bowers rate-side audit: full feature decomposition, no hidden bug found

User pushed to check the efficiency/rate side specifically ("still doesn't feel like a good enough change").
Rather than guess, pulled real per-target box-score numbers (2024-2025) for Bowers/McBride/Kittle: Bowers and
McBride are genuinely comparable possession-receiver profiles (both ~7.3-7.9 yards/target, ~74-75% catch
rate) - Kittle is the real outlier of the three, a much more explosive big-play threat (9.1-11.8 yards/
target). This rules out "Bowers is secretly less efficient than McBride" as an explanation.

**Checked wavg_separation specifically** (Bowers sits at just the 10.6th percentile among 2026 TEs, real and
striking) - hypothesized this might be dragging his rate down, matching the real NFL scouting read that he
wins more through contested-catch ability/body control than route-separation. Pulled the TE Ridge model's own
fitted coefficient: wavg_separation is NEGATIVE (-0.106), and directly tested the raw same-season relationship
(corr(wavg_separation, ppg) = -0.198, p<0.0001, n=567, TE-only - a real, new finding, distinct from the
already-established near-zero WR result from 2026-08-09). Net effect: Bowers' LOW separation actually works
SLIGHTLY IN HIS FAVOR relative to a high-separation comp like McBride, not against him - directly ruled out as
an explanation, the opposite of the hypothesis.

**Full linear decomposition of Bowers vs. McBride's ppg_pred gap** (contribution = coefficient x feature
difference, using the imputed, exact values each model actually saw): the -1.04 ppg gap breaks down into many
small, individually real factors, not one dominant fixable error - prev_games_played (-0.38, real durability
difference), wavg_ppg (-0.31, real modest talent/rate gap), vacated_targets_pg (-0.21), wavg_targets_pg
(-0.16), new_head_coach (-0.14), cap_percent_pos_rank (-0.14), with several smaller factors partially
offsetting in Bowers' favor (wavg_yac_above_exp +0.06, wavg_carries_pg +0.08, vacated_routes_run_pg +0.21).

**Verified the two largest unverified pieces rather than trusting the decomposition blindly**: (1) vacated_
targets_pg (McBride's Arizona at 13.33 vs Bowers' Las Vegas at 5.71) - pulled the actual player list driving
Arizona's number (Michael Carter, Zay Jones, Greg Dortch, Emari Demercado, and others - real, verified 2025-
>2026 departures, not a data artifact); (2) new_head_coach=1 for Bowers' team - verified via web search that
the Raiders hired Klint Kubiak as HC in February 2026 (their third HC in three seasons, genuine real
turnover) - matches data this project already had flagged correctly since mid-August.

**Conclusion: no hidden bug found in the rate side.** Every individually-checkable piece of the remaining gap
traces to something real and verified - not an error, an omission, or a stale value. The residual gap between
Bowers' board position and his real market ADP most likely reflects the two things already named in the prior
entry (qualitative coaching-intent signal this project's data can't see, and a real, still-unresolved "clean
recovery reported but not yet proven on the field" premium the market may be pricing that a backward-looking
statistical model structurally can't credit until it's demonstrated). This is now a closed, evidence-backed
diagnostic, not an open bug - no further code changes indicated from this specific investigation.



### 2026-08-29 (cont'd) - Kraft/Burden flagged: real gaps found, traced to a breakout-trajectory pattern, not coachspeak

User flagged Tucker Kraft (TE, GB) and Luther Burden III (WR, CHI) as further real market-consensus gaps, and
said the project will need to incorporate "coachspeak" (qualitative beat-reporter/coach intel) on a future
session to close gaps like this. Verified both gaps via web search before doing anything else: Kraft's real
ADP is TE5-6 (~69th overall) vs our board's TE20 (~124th) - he was literally TE2 in scoring behind only
McBride before a season-ending ACL/meniscus tear, and Green Bay's GM says his rehab is "going great," ahead
of schedule. Burden's real ADP ranges WR24-56 across sources vs our board's WR52 (~125th, behind even the
bearish end) - DJ Moore's trade to Buffalo opened real target share for him in year two.

**Investigated before assuming this needs coachspeak - found a real, DATA-ONLY explanation for both, not a
qualitative-intel gap.** Kraft's actual season-by-season ppg is a clean, steep, monotonic breakout (2023: 3.39
-> 2024: 6.66 -> 2025: 10.65, injury-shortened at 8 games). The project's standard `HISTORY_WEIGHTS = [0.5,
0.3, 0.2]` recency blend still gives his now-stale rookie-year 3.39 ppg a full 20% weight. Burden shows the
identical pattern on a single-season timescale: a true rookie whose 2025 game log has an unmistakable in-
season role ascension (1-4 targets/game weeks 1-8, climbing to 6-9 targets/game weeks 14-18), but his full-
season average (5.39 ppg) is dominated by the early, since-outgrown low-usage stretch.

**Not tested or shipped this session** - flagged as the concrete next hypothesis (does a differently-shaped
recency weighting, or a trend-extrapolation approach, predict real next-season outcomes better than the
current flat blend for players on a clear improvement trajectory?), saved to persistent memory
(`breakout_trajectory_hypothesis.md`) rather than acted on immediately, since: (1) it's a change to a
foundational, widely-used feature (HISTORY_WEIGHTS affects every player, not just these two - a much bigger
blast radius than the TE-specific fixes shipped earlier today), and (2) this session already had to revert
two corrections that were validated on too narrow a test before catching the mistake - this one needs the
same walk-forward-against-real-next-season rigor before shipping anything, not a quick anecdote-driven patch.
The "coachspeak" plan itself is also saved to memory (`coachspeak_plan.md`) - it needs the user's own compiled
beat-reporter data file, which doesn't exist yet, so it's a separate, later-scheduled piece of work from the
breakout-trajectory hypothesis (which is fully testable right now with data already in the pipeline).



### 2026-08-29 (cont'd) - breakout-trajectory hypothesis: tested three ways, rejected all three - real pattern, not statistically exploitable

User confirmed the diagnosis and added a third example (Parker Washington, WR, JAX) with the same framing:
"it's near impossible to root it in data but these guys are going to have many chances to churn a big year."
Verified Washington via web search before testing anything: real ADP ~67-84 overall (WR31) vs our board's
WR47 (~111th) - and independently confirmed his real 2025 surge ("WR12 over the final nine weeks of the
regular season" per public reporting), matching his raw game log exactly (final 3 games of 2025 averaged
~15.4 ppg vs a 7.92 season average).

**Tested the hypothesis properly, three ways, using the walk-forward-against-real-outcomes rigor this session
already re-established - all three came back clean nulls:**
1. `ppg_trend` (progressive within-season recency-weighted ppg minus flat average - the exact methodology
   already validated for `snap_share_trend`, applied to points instead): made every position flat-to-WORSE
   (QB clearest: Spearman 0.699->0.688, MAE 3.988->4.021). Likely explanation: raw fantasy points carry far
   more week-to-week noise (TD variance, garbage time) than snap share does, so a points-based "trend" is
   mostly noise.
2. `targets_trend` (same methodology, opportunity-based instead of points-based, to strip out scoring noise):
   essentially flat everywhere (all four positions within ~0.1-0.3%, noise-level either direction).
3. Restricted to a young-player cohort (age<25, matching all three named examples) for WR/TE specifically:
   still flat (WR MAE 2.273->2.276, TE 1.740->1.736).

**Conclusion: the pattern is real (all three anecdotes independently verified via web search) but genuinely
not exploitable as a simple trend feature, tested three reasonable ways.** This directly, empirically confirms
the user's own stated intuition, not just philosophically - `prev_snap_share_trend` (already shipped, kept)
likely already captures what CAN be extracted about in-season role change from structured data; what's left
for cases like these needs something closer to real coaching intent/beat-reporter signal than any counting
stat can provide. No code shipped. Closed this specific data-only avenue in persistent memory
(`breakout_trajectory_hypothesis.md`, updated from "untested" to "tested and rejected") - the coachspeak plan
remains the live path for this whole class of case, not a fallback after a failed data fix.

### 2026-08-30 - coachspeak ingested: a per-player quote overlay, informational only

User delivered the compiled coachspeak file promised in the plan above: two files in
`data/paid/Coachspeak/` (gitignored, proprietary - same treatment as the FantasyPoints CSVs) -
"Coach Gauges.docx" (32 screenshots from a site called The Coachspeak Index, one per team, showing a
coach's editorial blurb plus 4 needle-gauge dials - Injuries/Depth Chart/Usage-Workload/Transactions -
rating how much to trust that coach's public statements in each category) and "Coachspeak 8.30.26.docx"
(Greg Brainos's own compiled presser notes, "since the beginning of the year").

**Cataloged both before building anything** (via a forked background agent, to keep the raw
image-reading and 8.7MB-XML grunt work out of the main context). Real finding that changed the design:
the gauge screenshots have no numeric labels (needle-angle-only, eyeballed at best), but the SECOND
file turned out to be a raw Discord channel export containing dated bracketed annotations like
`[Payton has an 85% reliability rating on injury coachspeak]` and `[injury coachspeak 60% -> 65%]` -
a precise, dated time series of the same 4 scores, and a strictly better source than the gauge images.
Decided not to parse the gauges doc at all - everything useful in it (team/coach identity, current
scores) is already derivable from the notes doc, which is also the only source with real quotes.

**Verified one apparent anomaly before trusting the data**: the gauges doc shows Kevin Stefanski
coaching Atlanta, which looked like a mislabel (Stefanski's long association is with Cleveland). Web
search confirmed it's real - Stefanski was named Falcons HC on 1/17/26, replacing Raheem Morris. Notably
this project's OWN coaching-history data had never flagged that move - a useful cross-check finding for
later (Coachspeak Index may track some real moves faster than this pipeline's own nflreadpy-based
sources).

**Scoped the mechanism with the user before building**: recommended (and user agreed) a per-player quote
overlay - informational board columns only, no numeric feature - and explicitly NOT a trust-weighting of
existing depth-chart-based corrections (apply_role_security_discount etc.) by coach reliability score.
Reasoning: every correction currently in this pipeline was walk-forward validated against MULTIPLE real
seasons of outcomes before shipping; the Coachspeak reliability scores only cover this one season
(Jan-Aug 2026, the site's first year, and per the user Greg's own graded/actionable coachspeak data only
goes back a couple of years - not deep enough to validate a numeric weighting scheme the way this
project validates everything else). Same treatment already given to the OC-lineage CSV (informational,
not trained, for the same single-season-of-coverage reason).

**Built `src/ffmodel/coachspeak.py`** - parses the Discord export directly from the zipped .docx XML
(no new dependency - zipfile + stdlib xml, matching this project's "ask before adding deps" practice).
Real structural finding, verified empirically rather than assumed: the export has NO team-header text
anywhere - team boundaries were reverse-engineered as a backward jump in the post timestamp (each
team's section is internally chronological Jan->Aug, then jumps back to January for the next team) -
confirmed by counting exactly 31 backward jumps for the known 32 teams before trusting this as the
section-boundary signal, rather than guessing.

**Two real bugs caught in validation, not shipped blind (same discipline as every other feature in this
project):**
1. The coach-name regex's character class only included the ASCII apostrophe, not the curly ’ (U+2019)
   the actual document uses - silently truncated every name after an apostrophe (e.g. "Kevin O'Connell"
   captured as just "Kevin"). Found by spot-checking a Minnesota entry and tracing the exact codepoint
   before assuming it was a display issue.
2. Quote snippets were being truncated from the START of a multi-topic Discord post (several "on X:"
   sub-quotes per post is the norm) rather than centered on the actual player mention - caught when a
   Brock Bowers snippet showed unrelated Raiders QB-competition text with no mention of Bowers anywhere
   in the visible (truncated) portion. Fixed by splitting each entry's body on its own paragraph
   boundaries and keeping only the paragraph(s) that actually contain the player's name, rather than a
   blanket character-count truncation.

**Player-name matching restricted to a player's own team's coaches** (deliberately, not league-wide) -
avoids false positives from common surnames across different teams, and matches the real relationship
this overlay is meant to surface (a player's own coach talking about them). Requires a real "First Last"
match (suffix-stripped, same convention as paid_data.py's crosswalk) - a bare last name alone isn't
searched for, to avoid spurious hits.

**Verified against real board data, not just unit-tested in isolation**: 1,020 real presser entries
parsed (from ~1,038 raw dated Discord posts - the small gap is boilerplate "pinned a message" system
notices and one one-time formatting-note entry, both correctly filtered), 2,596 player-tagged quote rows
across 475 distinct players, 35 reliability-score annotations covering 16 of 32 teams (the rest show
"insufficient data," consistent with the gauges site - mostly 2026 coaching hires with a short public
track record so far). Spot-checked Tucker Kraft, Brock Bowers, and Jeremiyah Love (all three real,
previously-diagnosed market-gap cases from earlier sessions) and confirmed their surfaced quotes are
genuinely on-topic and recent. Also surfaced an interesting confirmation, not a bug: Kyler Murray's
tagged quotes are about being named MINNESOTA's starting QB over J.J. McCarthy - matches this project's
own earlier-established fact (see the 2026-08-13 FantasyPros-comparison entry) that Murray's Sleeper
`team` already resolves to MIN, i.e. two independent data sources agreeing on the same real trade.

**Wired into `build_draft_rankings.py`** right after the Monte Carlo simulation merge (after VBD/
ranking is fully settled) - picks up the most recent `Coachspeak *.docx` file present by filename sort
(so a future dated drop, e.g. "Coachspeak 9.15.26.docx", is picked up automatically without a code
change) and fails soft (skips with a printed message) if the directory doesn't exist, matching the
OC-CSV pattern. Adds 6 new board columns: `coachspeak_notes` (up to 2 most recent player-tagged quotes,
dated and coach-attributed), `coachspeak_last_date`, and `reliability_injury`/`_depth_chart`/
`_usage_workload`/`_transactions` (the player's team's current 4 scores, broadcast team-wide). Confirmed
end to end on a full regenerated board (both scoring formats, 740 rows each, unchanged row count - no
new NaN-merge duplication): backtest headline numbers identical to pre-coachspeak (QB 0.732959, RB
0.802010, TE 0.825065, WR 0.808578) - confirms this is purely additive/informational, doesn't touch
model training, predictions, or VBD at all, as designed.

**Not yet done, worth knowing**: reliability scores are broadcast at the TEAM level (whichever coach's
scores were most recently annotated for that team), not resolved to the SPECIFIC coach quoted in a given
snippet - fine for now since most teams have one clearly dominant presser-giving coach (HC), but would
need refining if a team has both an HC and OC/GM regularly quoted with materially different reliability
profiles. Also: matching requires an exact "First Last" substring, so a coach referring to a player only
by first name or nickname across a whole entry (rare in the sampled data, but not impossible) would be
missed - not measured, no evidence yet that this is a real gap.

### 2026-08-30 (cont'd) - live refresh, a manual-override mechanism for same-day breaking news, and a
published draft-board artifact

Ran a routine live-data refresh (`refresh-board` skill) right after coachspeak shipped: re-pulled injuries/
Sleeper/rosters/depth-chart, regenerated both boards. Backtest identical to baseline (confirms live-only
refresh doesn't touch training). No new missing-QB1 gaps, no appeared/disappeared players; 66 depth-chart
shifts, all deep-bench churn except a real, verified Najee Harris RB3->RB2 promotion on the Giants (signed
during camp, recovering from a 2025 Achilles tear - confirmed via web search).

**Mid-session, user flagged real breaking news the refresh couldn't have caught**: Josh Jacobs (GB RB, was
#16 overall) placed on the NFL Commissioner's Exempt List the same day (8/30/26), facing misdemeanor battery/
criminal-damage charges, barred from all team activity with no return timeline - confirmed via web search
(ESPN, NFL.com). None of this project's data sources reflected it (`status` still "ACT", Sleeper still "DNR" -
a same-day legal event will always outrun a periodic data pull, this isn't a data-freshness bug to fix, just
an inherent lag).

**Shipped `apply_manual_status_overrides`** (season.py) - a small, hand-maintained, dated table
(`MANUAL_STATUS_OVERRIDES`, keyed by player_id) for exactly this class of event: real news that broke too
recently for any structured source to catch up, with no comparable historical precedent to statistically
calibrate against (unlike every other durability correction in this pipeline). Forces `games_est` (and the
`total_points_pred` that depends on it) to a conservative, explicitly-not-calibrated placeholder, and adds a
visible `manual_override_note` board column so the reason is transparent rather than a silent number change.
Wired in right before `compute_vbd` (so the override propagates into VBD/rank/replacement level) and before
the Monte Carlo sim (so its residual draws center on the corrected baseline). Jacobs: games_est 14.49 -> 2.0
(a deliberately conservative placeholder, not a fabricated timeline), total_points_pred 188.97 -> 26.08,
overall rank 16 -> 425. Meant as a stopgap per player, removed once a real source (roster status, injury
report) reflects the situation structurally - documented in the constant's own docstring.

**Interesting cross-check, not planned**: Jacobs' coachspeak quotes (already tagged before this news broke)
show Packers GM Brian Gutekunst and HC Matt LaFleur fielding direct questions about "if Josh Jacobs is
suspended" on 8/26 and 8/28 - the situation was clearly already brewing in real presser coverage before the
official league placement, and the coachspeak overlay surfaced it automatically without any special-casing.

**Published a sortable/searchable draft-board Artifact** (both scoring formats toggle, click-to-sort every
column, search, position filters, click-to-expand row detail showing coachspeak quotes/coach reliability
bars/simulated season range/boom-bust probability, a visible warning badge+banner for Jacobs). Data embedded
inline as JSON (~1.35MB, well under the artifact size cap) from both regenerated boards - private by default,
not shared. Utilitarian/tool treatment (condensed athletic display face + technical mono/sans pairing, warm-
olive-neutral palette with an amber accent and four semantic position colors), not editorial, matching the
page's actual job (a scannable draft-day reference, not a marketing page).

### 2026-08-31 - composite/consensus board: blends our model with 4 trusted external ranking sources

User asked how to build a composite board combining this project's own model with several paid/online
rankings they trust, then supplied 4 real files into a new `data/paid/ConsensusRankings/` folder (gitignored,
same treatment as every other paid source): Dataroma (PPR, overall rank + tier + position rank + real ADP,
"has a little more juice on it" per the user - their most-trusted source here), Scott Barrett/FantasyPoints
(overall rank only, scoring format NOT stated in the export - ASSUMED PPR since it's the same site/
subscription as the Hansen file below, not confirmed), John Hansen/FantasyPoints (overall rank, top 200,
EXPLICITLY PPR per the export's own "Format" column), and The Coachspeak Index/Greg Brainos (a PDF, POSITIONAL
ONLY - no overall rank at all - half-PPR, tiered, where a blank line between rank groups is a real tier break
per the user).

**Deliberately built as a separate, additive output, not folded into the model's own VBD/training** - matches
this project's long-standing, repeatedly-validated discipline of treating market/consensus opinion as a
diagnostic prompt, not a target to fit (see the many entries throughout this file rejecting market-opinion-
chasing corrections). This is a genuinely different, explicitly-requested use case (a human draft-day
reference blending trusted opinions) from the model's own goal (predicting real outcomes), so it's kept
structurally separate rather than treated as another walk-forward-validated correction.

**Weighting**: EQUAL WEIGHT across all 5 "sources" (our model + the 4 external ones), per the user's explicit
choice - no source gets more say than another.

**Two separate composite numbers, not one blended score** (`src/ffmodel/consensus.py`, `build_composite_
board`) - mixing them would hide real information:
- `consensus_position_pct`: average of each source's own WITHIN-POSITION percentile (position_rank / that
  source's own position pool size, computed on the source's own full list before any matching, so a low match
  rate can't distort a player's true standing). Computable for every source, including CSI - the only number
  CSI feeds into.
- `consensus_overall_rank`: average of each source's raw overall rank, only across the 4 sources that publish
  one (our model via `vbd.rank()` + Dataroma + Barrett + Hansen). CSI is deliberately EXCLUDED here rather than
  inventing an implied overall rank for a positional-only source.

**Anchored to OUR OWN board's player set** (the already-built 740-row draft_rankings CSV) - an external
source's player we don't already have a row for is dropped, not added. Small, known scope limitation (our
board is already very deep), not a real gap in practice.

**CSI PDF parsing was the hard part, and needed real verification before trusting it** (`parse_csi_rankings`):
- The PDF is a 3-column-per-position grid; `pdftotext -layout` scrambles reading order into a row-major mess
  across columns. RAW (non-layout) extraction instead follows the PDF's content stream, which for this file
  happens to match the rank-number sequence directly - verified by checking every position's parsed rank
  sequence was a perfect contiguous 1..N with zero gaps and zero duplicates (RB 101, WR 147, TE 61, QB 42)
  before trusting it, not just eyeballing a sample.
- A blank line between rank groups is a real tier break (per the user) - tracked via a `pending_tier_break`
  flag that only fires on the NEXT real content line, so consecutive blank lines don't double-count and a
  position-header change doesn't create a spurious extra tier at the section boundary.
- Standalone lines containing only stray "ff"/"fi"/"fl" ligature fragments are a page-footer/logo artifact
  (confirmed by inspecting every occurrence), dropped before tier-break detection so they can't be mistaken
  for real content.
- The SAME ligature glyphs are also dropped MID-NAME for a few players (e.g. "Christian McCa rey" for
  "McCaffrey", "Justin Je erson" for "Jefferson") - NOT reconstructed via regex guessing (fragile); instead
  handled generically by `match_to_board`'s fuzzy (difflib) fallback, restricted to the same position to avoid
  cross-position false positives, which is where fuzzy matching's real risk lives.
- One name wraps across a line break with a hyphen ("KeAndre Lambert-" / "Smith") - a line ending in "-" is
  joined directly (no space) to the next line before rank-token parsing.

**Real match rates, reported not assumed** (`uv run scripts/build_composite_board.py`): Dataroma 195/198
(98.5%), Barrett 124/125 (99.2%), Hansen 198/200 (99%), CSI 336/351 (95.7%, including 15 recovered via the
fuzzy ligature fallback). Investigated the unmatched names before accepting them rather than assuming the
matcher was complete: nearly all trace to TWO already-documented, pre-existing gaps in the board itself, not
new bugs - (1) a handful of 2026 UDFA rookies (Carson Beck, Colbie Young, Oscar Delp, De'Zhaun Stribling,
Nicholas Singleton) that ARE on the board by name but have `player_id = NaN` (the "no gsis_id for 2026
rookies" gap documented back on 2026-08-13/08-29) - correctly excluded via the same `dropna(subset=
["player_id"])`-before-merge convention used everywhere else in this pipeline to avoid the NaN-merge-fan-out
bug class; (2) real veterans genuinely absent from our 740-row board entirely (Travis Hunter - a previously-
documented nflreadpy weekly_stats gap; Brandon Aiyuk - not yet diagnosed, flagged for a future look if he
becomes relevant).

Output: `output/draft_rankings/composite_board_{season}_{scoring}.csv` (740 rows, one per board player) - our
own rank/position_rank plus every source's raw rank/tier/position-rank side by side, `consensus_overall_rank`,
`consensus_position_pct`, and `n_sources` (how many of the 5 actually ranked that player - 123 players have
all 5, 403 are ranked only by our own model, i.e. deep-bench players none of the 4 external lists go that
far). Not yet added to the published interactive board Artifact - CSV only for now, offered as a next step if
the user wants it visualized the same way.

### 2026-08-31 (cont'd) - consensus view added to the artifact, plus a draft-day "drafted" tracker

Wired the composite/consensus board into the published draft-board Artifact and added an unrelated but
draft-day-useful feature the user asked for in the same turn: a checkbox to mark a player drafted, which
filters them off the list.

**"Consensus" view, deliberately a SEPARATE toggle from the existing scoring toggle** (user's explicit ask:
"I'd like for it to be a separate button/toggle to not confuse myself with our own VBD ranking") - a
`view-toggle` control (Our Board / Consensus) styled with a dark-ink active state, visually distinct from the
gold-accent scoring toggle, so the two read as different axes (whose ranking vs. which scoring format) rather
than variants of the same control. Consensus view swaps the table's columns to Our Board / Dataroma / Barrett
/ Hansen / CSI (pos+tier) / Consensus / Src, sorted ascending by `consensus_overall_rank` by default (lower
rank = better, opposite of VBD's descending default) - switching views resets sort to that view's own sensible
default rather than keeping a leftover sort key.

**Data pipeline**: new `scripts/build_board_artifact_data.py` merges the model board CSV with the composite
board CSV (on `player_id`) into the single `board_data.json` blob the artifact embeds - regenerate this (then
re-embed, see below) any time the model board OR the composite board is rebuilt. **Caught the same NaN-merge-
fan-out bug class this project has hit repeatedly**: both sides carry the same ~7 known UDFA-rookie rows with
`player_id = NaN` (the gsis_id gap documented since 2026-08-13), and a naive merge fanned 740 rows out to 782
(7x7 cross product on the null key) before catching it via a row-count sanity check and fixing it with
`composite.dropna(subset=["player_id"])` before the merge, the same pattern used everywhere else in this
pipeline.

**Real UI bug found and fixed during testing, not just the two features shipped as designed.** Built a proper
test harness (jsdom, not just eyeballing) since a change this size to a previously-untested artifact warranted
it: loads the actual authored HTML/JS in a real DOM, dispatches real click/change events, asserts on rendered
output. This caught a genuine pre-existing bug (not introduced this session, but made worse by the new drafted-
checkbox feature riding the same pattern): rows with `player_id === null` were all falling back to the SAME
identity key (`r.player_id || ''`, i.e. every null-id row shares `''`) for both the row's own `data-id` AND
the new checkbox's `data-id` - meaning expanding OR drafting any ONE of those ~7 players would spuriously
affect all the others sharing the empty-string key too (confirmed via the test harness: 7 detail rows were
already "expanded" on a fresh page load with zero clicks, before any fix). Fixed with a `rowKey(r)` helper
(`r.player_id || r.player_display_name`) used everywhere identity matters - display name isn't a guaranteed-
unique key in general, but is for this specific small, known population, and is stable across re-renders/sorts
unlike a row-index-based key would be.

**Drafted-tracker**: a checkbox column (leftmost) toggles a player in/out of a `Set` persisted to the viewer's
own `localStorage` (`ff-draft-board-drafted-v1`, wrapped in try/catch per artifact-authoring convention) -
checking a box removes that player from the visible list immediately. A "N drafted · hidden/showing" toggle
button brings drafted players back into view (rendered dimmed + struck-through, checkbox still checked) so a
mis-click can be undone - the only way to un-draft, since a hidden row's checkbox can't be clicked. Drafted
state is global across both the scoring toggle and the view toggle (keyed only by player identity), and is
per-browser/per-viewer only, never shared or synced - explicitly documented in the footer so the user
understands the scope.

**Testing discipline**: `node --check` for syntax, then a real jsdom harness (installed to a scratch temp
directory, not added to the project) exercising 23 assertions end-to-end - view switching, sort direction and
monotonicity in both views, search/position/scoring filters, the drafted checkbox flow (draft -> hide -> show
-> undraft -> re-draft -> localStorage persistence check), row-expand-vs-checkbox-click independence, and the
null-id collision fix. All 23 passed before publishing. Republished to the same Artifact URL (a675377a...,
`consensus-view+draft-tracker` label) rather than creating a new one, so the user's existing link keeps working.

### 2026-08-31 (cont'd) - sticky-header bug fixed for real; composite board join-key bug found and fixed; table redesigned as a frozen-column bounded panel

User reported the sticky header was STILL overlapping row 4 after the previous "fix." Rather than guess again,
verified in a real browser (jsdom, used for the earlier functional tests, does NOT do real CSS layout, so it
could never have caught this) - see `artifact_sticky_header_lesson.md` (rewritten with the full root cause) for
the durable version of this finding. Root cause: `.table-wrap`'s `overflow-x: auto` (needed for horizontal
scroll on narrow viewports) silently became the CSS *containing block* for the sticky `<thead>` cells instead
of the real page viewport - confirmed empirically (`getBoundingClientRect()` before/after toggling the
ancestor's `overflow` to `visible`) rather than reasoned out abstractly, since the CSS spec behavior here is
genuinely non-obvious. Fixed by moving the horizontal-scroll responsibility to `body` (which does NOT have
this side effect - the root/initial containing block is special-cased) - verified pixel-correct via
`getBoundingClientRect()` both at scroll=0 and mid-scroll, then confirmed visually on the live published
Artifact (not just a local test file) before considering it done.

**User's follow-up ask, anticipating a real future problem**: "I will add more sources, should we make the
sources a horizontal scroll so we aren't widening the page? I will be using this on a laptop in a couple of
days." Correctly identified that the just-fixed whole-page horizontal scroll would drag the Player/Team
identity columns off-screen exactly when scrolling right to check source #6+, making the board unusable once
more sources are added. Agreed and rebuilt `.table-wrap` as a genuine bounded-height, dual-axis scroll panel
(`overflow: auto; max-height: calc(100vh - masthead - 24px)`) with the checkbox/#/Player/Team columns frozen
(`position: sticky; left: ...`, explicit px widths so each column's cumulative offset is a known constant) -
the standard "frozen header row + frozen leading columns" data-grid pattern. This ALSO simplified the sticky-
header mechanism itself: `thead th` now sticks at `top: 0` relative to `.table-wrap` directly (no more
`--masthead-h` var needed for the header's own position - that var still exists, just now feeds the panel's
`max-height` instead). `body`'s `overflow-x: auto` from the prior fix was reverted since `.table-wrap` now
owns all scrolling itself. Verified via `scrollLeft`/`scrollTop` manipulation + screenshots in a real browser
(both axes scrolling simultaneously, row-expand still working, checkbox interactions unaffected) since this is
exactly the class of bug (CSS layout, not JS logic) that a jsdom test suite cannot catch.

**Separately, user flagged De'Zhaun Stribling ranking 734th in Consensus (effectively last) despite real ADP
consensus in the top ~120, and named 5 more rookies (Singleton, Young, Royer, Burks, Beck) with no composite
rankings at all.** Root-caused to the SAME already-documented 2026-UDFA-no-gsis_id population (see the
2026-08-13 CLAUDE.md entry) interacting badly with the new composite-board pipeline specifically:
`match_to_board`'s real-name match for these players correctly SUCCEEDED (Dataroma etc. do rank them), but the
matched row still carried `player_id = NaN` (inherited from our own board's crosswalk), and the function's own
`.dropna(subset=["player_id"])` - necessary elsewhere to avoid this project's recurring NaN-merge-fan-out bug
class - discarded the row anyway, silently erasing real external rankings for these specific players. Fixed
with `add_join_key` (`consensus.py`) - a merge key that falls back to normalized display name only when
`player_id` is null, used everywhere `build_composite_board`/`match_to_board` merge, while leaving the real
`player_id` column itself untouched everywhere else in the pipeline (this is a local, composite-board-only
join convenience, not a claim these players now have a real gsis_id). Verified: Stribling's `consensus_
overall_rank` went from missing/last-place to **119.75**, matching the user's own real-world estimate almost
exactly. Match rates improved across the board as a side effect (Dataroma 195→196/198, Barrett 124→125/125 now
100%, Hansen 198→200/200 now 100%, CSI 336→341/351) - confirms this wasn't a Stribling-specific patch, it was
a real, general bug affecting the whole UDFA-rookie population. Regenerated both composite boards and
`board_data.json`, republished the Artifact. One small residual gap left open, not chased: CSI's "Nick
Singleton" doesn't fuzzy-match our board's "Nicholas Singleton" (below the 0.82 cutoff) - a nickname-matching
problem, genuinely different from the null-id bug just fixed (Singleton now DOES have a real consensus rank
via Hansen, just missing CSI's specific contribution) - flagged, not built, since it wasn't what was asked.

### 2026-08-31 (cont'd) - table redesign, round 3: user rejected the boxed scroll panel; landed on split header/body

User's reaction to the bounded-height panel (round 2, same day): "ooh no, i don't like that vertical scroll
bar" / "i'm not a vertical scroll bar within a window kind of guy." Asked (via AskUserQuestion, since this was
a genuine design-taste call, not something to infer) between 3 options - keep the boxed panel but style it
down, drop frozen columns entirely, or rebuild as a split header/body table so the PAGE scrolls normally with
no inner scrollbar. User picked the split option, then asked directly to "test that before you confirm
changes" - a fair, explicit callback given the two prior "fixed it" claims that turned out incomplete.

**Design**: `<thead>` now lives in its own `<table id="head-table">` inside `.thead-shell` (sticky, `top:
var(--masthead-h)`, safe because .thead-shell's own ancestors have no overflow set - nothing hijacks ITS
containing block); `<tbody>` lives in a separate `<table id="board-table">` inside `.tbody-shell`
(`overflow-x: auto`, genuinely scrolls). A `scroll` listener mirrors `tbodyShell.scrollLeft` onto
`theadShell.scrollLeft` so the two independently-rendered tables move together. Both tables need IDENTICAL
column widths (`table-layout: fixed` + explicit `width` px on every th/td) since they're separate elements
computing layout independently - added `width` to every entry in the shared `COLUMNS` config so header and
body can never drift apart. Frozen columns (checkbox/#/Player/Team, `position: sticky; left: ...`) now stick
relative to `.thead-shell`/`.tbody-shell` respectively, each a valid sticky containing block on its own
terms - no conflict with the header's OWN top-stickiness, since that lives in a completely separate element.

**Two more real browser bugs found and fixed during the requested testing pass - both would have been
invisible without an ACTUAL browser (jsdom still can't do CSS layout, and turned out unable to help with the
second one specifically either, see below):**
1. `.tbody-shell`'s `overflow-x: auto` silently promotes `overflow-y` to `auto` too (the same spec rule
   documented in `artifact_sticky_header_lesson.md`) - and even with NO actual vertical overflow to scroll,
   simply HAVING `overflow-y: auto` made the element capture the mouse wheel at that hover position and
   swallow vertical scroll gestures entirely, rather than letting them bubble to scroll the page. Confirmed
   directly: scrolling with the mouse over the masthead moved the page; scrolling at the identical vertical
   position but over the table did nothing. Fixed by setting `overflow-y: hidden` explicitly (harmless -
   nothing ever actually overflows that axis, since `.tbody-shell` has no height constraint).
2. That alone wasn't enough: even with `overflow-y: hidden` explicit, an element that GENUINELY has
   horizontal overflow (i.e. exactly the real-world case - once there are enough source columns to actually
   need scrolling) STILL swallows a vertical wheel gesture at that hover position, discarding it rather than
   scrolling the page OR the table. Confirmed this precisely with a live browser test (not assumed): dispatch
   a real `WheelEvent`, watch `window.scrollY` - stayed exactly 0 every time while hovering the table, moved
   correctly when hovering the masthead. Fixed with a `wheel` listener on `.tbody-shell` that forwards
   vertical-dominant gestures (`abs(deltaY) > abs(deltaX)`) to the page manually (`preventDefault()` +
   `window.scrollBy(0, deltaY)`), letting genuinely horizontal gestures fall through to the table's own
   native scroll untouched.

**Real, honestly-reported limit of this session's testing, not glossed over**: the browser-automation tool
used throughout this session (`claude-in-chrome`'s `computer` scroll action) does NOT dispatch real `'wheel'`
DOM events at all - confirmed by attaching a listener and finding it captured ZERO events during a tool-
driven scroll, even though the SAME tool action correctly moves `window.scrollY` and correctly triggers real
`'scroll'` events elsewhere (used successfully to verify the header-sync mechanism). This means fix #2 above
could NOT be verified end-to-end through this automated tool. What WAS directly verified: (a) the underlying
browser bug is real (proven via the masthead-vs-table hover comparison), and (b) the fix's own logic is
correct in isolation (dispatching a genuine synthetic `WheelEvent` with `deltaY: 400` moved `window.scrollY`
by exactly 400, as designed). Real mouse/trackpad hardware always dispatches genuine `'wheel'` events before
native scroll handling runs (standard web-platform behavior, not something in question) - high confidence
the fix works for real usage, but this specific piece has NOT been confirmed with real hardware input the way
everything else in this session was, and that gap was reported to the user directly rather than claimed as
fully tested. `artifact_sticky_header_lesson.md` updated with the full 3-round history and this residual
verification gap.

Republished to the same Artifact URL (`split-header-no-boxed-scroll` label). Net result across this whole
day's 3 rounds: sticky positioning correct in both axes, page scrolls normally with no inner scrollbar
(satisfying the user's explicit preference), Player/Team frozen while source columns scroll horizontally
(ready for the user's planned additional sources), and two more real, confirmed browser quirks fixed and
documented for future sessions.

### 2026-08-31 (cont'd) - 4 more requests: wider # column, static rank numbers, a SECOND Stribling bug, source weighting

**# column widened.** 3-digit ranks (100+) were getting clipped at the old 34px width - bumped the frozen
rank column to 46px (cascading the other frozen columns' `left` offsets accordingly: player 68->80, team
268->280) and updated the matching width entry in the shared `COLUMNS` config.

**Rank number now stays static across drafting.** Previously `#` was just the row's index in the FINAL
(post-drafted-filter) list, so drafting anyone renumbered everyone below them - annoying mid-draft, since
you lose your reference point for who's still available at their original spot. `currentRows()` now assigns
`_rank` during the position/search/sort pass, BEFORE the separate drafted-hide filter runs, so drafting a
player removes them from the list without shifting anyone else's number (a visible gap instead) - while
switching sort/position/search still legitimately renumbers, since the ranked set itself changes.

**Stribling was STILL broken - a second, distinct instance of the same join-key bug, not a re-occurrence of
the first one.** The `consensus.py` fix from earlier today was real and correct (verified: Stribling's row
in `composite_board_2026_*.csv` now has real data). But `scripts/build_board_artifact_data.py` - the
SEPARATE script that merges the model board with that composite CSV to build the JSON the artifact actually
embeds - still merged on raw `player_id`, so Stribling's composite row (still `player_id=NaN` in the CSV
output, even though its CONTENTS are now correct) got silently dropped at this later, different merge step.
Same fix applied here too: `add_join_key` (imported from `consensus.py`, not reimplemented) on both sides
before merging. Verified directly in `board_data.json`: Stribling now shows `our_overall_rank: 167,
dataroma_overall_rank: 113, ... consensus_overall_rank: 113.0` instead of all-null. Worth remembering: a
join-key fix inside one function doesn't protect a SEPARATE merge elsewhere in the pipeline that reads the
same (still player_id-keyed) CSV output - each merge site needs its own fix, not just the one closest to
where the bug was first noticed.

**Source weighting**: user asked to deweight this board's own model and CSI to half-weight vs. Dataroma/
Barrett/Hansen in the Consensus blend (CSI is one analyst's coarser positional-only tiered read; downweighting
our own model keeps the Consensus view an actual outside check rather than implicitly being half "us").
Added `SOURCE_WEIGHTS` and a `weighted_mean` helper (skips a null value's WEIGHT from the denominator too,
not just its contribution to the numerator - matching `.mean(skipna=True)`'s behavior, generalized) in
`consensus.py`, applied to both `consensus_position_pct` (all 5 sources) and `consensus_overall_rank` (the 4
with a real overall rank). Regenerated both composite boards and `board_data.json`, verified the weighted
values differ from the old equal-weight numbers as expected (e.g. Stribling's PPR consensus_overall_rank
119.75 equal-weight -> 113.0 weighted). Updated the module docstring and the artifact's own footer text
(which still said "equal-weighted" - a real, easy-to-miss staleness trap when the underlying formula changes
but the user-facing copy describing it doesn't get revisited in the same pass).

All 4 changes verified via the same discipline as the rest of this session: jsdom for logic (added a new
static-rank regression test to the suite, all 24 pass), a real browser for anything visual/layout (3-digit
rank rendering, the draft-a-mid-list-player-and-watch-numbers-not-shift check, Stribling's real consensus
numbers now populated). Republished to the same Artifact URL.

### 2026-08-31 (cont'd) - our model deweighted further to quarter-weight; Walker/Waddle flagged for a real investigation

User: "deweight our model by half again" - `SOURCE_WEIGHTS["our"]` 0.5 -> 0.25 (CSI unchanged at 0.5). Real,
specific reasoning given, distinct from CSI's own (coarser/single-analyst) rationale: this project's durability
model is still walk-forward validating, and the user has low confidence in its estimates specifically for
players with a fresh, real opportunity change (new team/role) that a backward-looking games_est can't fully
see yet - Kenneth Walker III (KC, replacing an unproductive incumbent backfield) and Jaylen Waddle (new #1 WR
role after Miami's offseason changes) cited as concrete examples. Verified directionally before publishing:
Walker's own-model rank (61) vs. the external sources (Dataroma 9, Barrett 12, Hansen 19, CSI position-rank
7) is a real, large gap - the reweighted consensus_overall_rank (17.0) now sits much closer to the external
view; Waddle similarly (our 102 vs. external teens/twenties/50s, consensus now ~44).

**User explicitly deferred the actual model investigation ("we don't need to run Walker/Waddle into our model
tonight but I want to look into those situations because they seem very outlier")** - noted here as a live,
concrete open thread for a future session, not resolved tonight. The real underlying question worth testing
then: does this project's durability estimate (`games_est`, GBM-based since 2026-08-28) systematically
under-credit players who've just received a genuinely fresh, real opportunity (new team, vacated role) the
way the already-fixed `apply_role_upgrade_durability_boost`/`apply_unrostered_games_est` mechanisms handle
QBs and unrostered veterans, but with no equivalent yet for a non-QB player who changes teams into a clearly
larger role? Walker (RB, KC) and Waddle (WR, MIA new-role) are exactly the kind of real, named test cases a
future walk-forward investigation should start from - same standing discipline as every other durability
finding in this project: test on real historical data before shipping anything, don't hand-patch two named
players.

Regenerated both composite boards + `board_data.json`, updated the module docstring, `SOURCE_WEIGHTS`'
comment, and the artifact's own footer copy (now reads "quarter"/"half" instead of the prior "half"/"half").
All 25 jsdom tests still pass (no logic touched, only the weighting constant and regenerated data).
Republished to the same Artifact URL.

### 2026-08-31 (cont'd) - last-updated timestamp added to the artifact

User asked for a "last updated" timestamp, right-aligned above the header. Added `generated_at`
(`datetime.now().strftime("%b %d, %Y, %I:%M %p")`) as a top-level key in `board_data.json`
(`build_board_artifact_data.py`) - deliberately reflects when the DATA was last regenerated (i.e. when that
script last ran), not when the Artifact page was last published, since those can diverge (a CSS/layout-only
republish, like several earlier this session, doesn't touch the data). Displayed via a new `.last-updated`
div, right-aligned, placed as the first child inside `.masthead-inner` (above the title row) so it's part of
the already-sticky masthead and stays visible while scrolling, rather than a separate non-sticky element that
would disappear after the first scroll tick. Added a jsdom check that the placeholder dash gets replaced with
a real value; all 26 tests pass. Verified visually in a real browser (both at page-top and after scrolling)
before publishing, matching this session's established discipline for anything layout-related.

### 2026-09-01 - Walker/Waddle durability investigation closed: RB team-change-starter boost shipped

Followed up on the open thread from 2026-08-31 (`walker_waddle_durability_investigation.md`): does
`games_est` under-credit a player who just received a genuinely fresh, real opportunity change (new
team, bigger role), using Kenneth Walker III (RB, KC) and Jaylen Waddle (WR, MIA) as the named test
cases that motivated deweighting our own model in the Consensus blend the night before.

Tested two proxies for "fresh opportunity" before finding one that worked. First, team-level vacated
opportunity (already a validated RATE feature) at the new team, restricted to team_changed=1 players:
a clean null for RB (corr=0.041, p=0.50) and not robust for WR (pooled p=0.14, but the calibrate/
validate split showed it collapsing from p=0.03 to p=0.99 - the exact overfitting shape this project
has learned to distrust). Second, and more direct: contemporaneous week-1/2 historical depth chart
(`nfl.load_depth_charts()`, same methodology already validated for `apply_role_security_discount`/
`apply_qb_backup_games_est`) - does landing a CONFIRMED starter role (rank==1) at the NEW team predict
extra real games_played beyond the GBM's own prediction, isolating the MARGINAL team-change effect
(vs. a same-rank starter with no team change, since starters in general already carry a small,
separate, unaddressed positive bias of their own)?

**RB: real, validated, shipped.** Restricted to non-thin-trailing-history starters (prev_games_played
>= ROLE_UPGRADE_MIN_GAMES, to avoid double-counting with the already-shipped `apply_role_upgrade_
durability_boost`): team-changed starters (n=45) mean games_resid=+1.816 vs. non-team-changed starters
(n=226) mean=+0.597 (diff p=0.055 - borderline on significance alone). The DECISIVE test, matching this
project's established standard of a real out-of-sample accuracy check rather than stopping at a
p-value: calibrated the marginal effect on 2018-2021 (+1.802) and tested on 2022-2025 - held-out MAE
dropped from 3.152 to 2.757, and independently sweeping correction magnitudes on that SAME held-out
data found its own MAE-minimizing shift at 1.75-2.00, essentially confirming the calibration-fit
constant rather than the fix being an overfit artifact of the calibration half. Also checked and ruled
out a contract/job-security confound: team-changed RB starters actually have LOWER average cap_percent
(0.0107) than non-team-changed starters (0.0151) - working against, not for, the hypothesis.

Shipped `apply_rb_team_change_starter_durability_boost` (season.py): adds
`RB_TEAM_CHANGE_STARTER_GAMES_BOOST = 1.22` (the full 2018-2025 pooled marginal mean) to `games_est`
for RB with `team_changed==1` AND current `depth_chart_rank==1` AND normal trailing history, clipped to
17. Layered the same way as `apply_te_elite_usage_durability_boost` - on top of the GBM base
prediction, using live-updatable signals so an in-season trade/promotion updates it automatically.

**WR: tested identically, correctly NOT shipped.** Same isolation test (team-changed WR starters vs.
non-team-changed WR starters) came back not significant (p=0.34), and its own calibrate/validate split
shrank toward zero (marginal 0.369 -> 0.196) rather than holding - the same noise-shape this project
rejected once already this project (the return-from-absence exclusion). Jaylen Waddle's own real
market gap is NOT attributed to this mechanism - left open rather than force-fit just because the
RB version worked.

Regenerated both boards (740 rows each, no new NaN-merge issues; backtest headline numbers unchanged,
QB 0.732959/RB 0.802010/TE 0.825065/WR 0.808578 - a board-build-time fix, not a training-time change).
Verified on the board: Kenneth Walker III's games_est moved up and his overall half-PPR rank improved
61 -> 45. Regenerated both composite boards and `board_data.json`, republished the same Artifact URL
(data-only refresh, no layout/logic changes).

Given this real, validated RB fix now partially addresses the concern that motivated deweighting our
own model in the Consensus blend (`SOURCE_WEIGHTS`), that weighting was NOT touched this round -
revisiting it is a separate, later decision, not an automatic consequence of this fix.

### 2026-09-01 (cont'd) - destination-team-quality hypothesis tested and rejected; Waddle's gap traced to real, unresolvable uncertainty

Direct follow-up to the RB durability fix. User pushed back on the WR null result on two fronts, both
addressed with real numbers rather than reassurance:

**Power check on the WR durability null.** Restricting to the same non-thin-history cohort used for
the RB fix, WR team-changed starters (n=142) vs. non-team-changed (n=453): observed diff=0.202 games,
95% CI=[-0.525, 0.929] - does NOT contain the RB-sized effect (1.219), and the minimum detectable
effect at 80% power (0.983 games) is comfortably SMALLER than the RB effect size. Conclusion: this
was not an underpowered test that missed a real effect - it had enough sensitivity to find an
RB-sized effect and didn't. The WR null holds up.

**Diagnosed Jaylen Waddle's own situation directly** (real, confirmed trade: Miami -> Denver, March
2026, verified via web search) - and found he isn't even in the population the just-shipped RB fix's
WR-equivalent would have covered: Denver's real current depth chart (`current_depth_chart.parquet`,
8/30/26 snapshot) has Courtland Sutton at WR pos_rank 1, Waddle at pos_rank 2 - not a "confirmed
starter" by the same gate used for the RB fix. His actual gap is a RATE issue, not durability: his real
half-PPR PPG has been declining for two years (2021: 12.2 -> 2022: 13.0 -> 2023: 11.6 -> 2024: 8.0 ->
2025: 10.1, verified directly from season_stats) - a real reflection of Miami's offensive decline, not
a data error - so his `wavg_ppg` (9.81) is an accurate summary of real recent form, not a bug. Sutton's
own wavg_ppg (11.12) is genuinely higher purely because HIS recent numbers were better (a real 2025
bounce-back year) - a legitimate, mechanically-explainable reason the model doesn't yet see Waddle as
the bigger receiver. On top of that, the flat `team_changed` coefficient (-1.07 for WR, matching the
already-documented -1.27ish RB pattern) penalizes every team change identically regardless of whether
it's a trade UP (bad situation -> good one) or down.

**Tested the natural hypothesis this suggests: does the DESTINATION team's own recent (lagged,
known-at-prediction-time) offensive quality predict extra signal for team-changed players, beyond what
the flat team_changed flag and each player's own trailing stats already capture?** Built the feature
from `compute_team_offensive_output` (already exists, used for coaching context) lagged by one season,
merged onto the walk-forward Ridge `ppg_resid` for the team_changed=1 population (2018-2025). Clean,
decisive null at every position: QB corr=-0.015 (p=0.84), RB corr=0.022 (p=0.71), WR corr=-0.034
(p=0.48), TE corr=-0.026 (p=0.71), and pooled across all four (z-scored within position/season, n=1095)
corr=-0.032 (p=0.29) - no signal anywhere, not even a borderline one. Not shipped. Matches this
project's repeated finding that team-level context signals (O-line quality, team TE target share,
incoming-competition, team touch-concentration philosophy) wash out once a player's own usage/trailing
performance is already in the model - a good OFFENSE doesn't tell you whether a specific NEW arrival
gets a big share of it, and the model has no way to observe that until it's actually happened.

**Verified the qualitative side directly rather than dismissing it**: web search confirms real, current
reporting (SI.com, Mile High Report, Yahoo Sports, Aug 2026) that Sean Payton has real, publicly-stated
plans for Waddle including "Joker role" talk - but Payton HIMSELF "doesn't have a direct answer on
whether Waddle will be receiver No. 1 or 2." This is genuinely, honestly uncertain even in real-time
reporting, not a case where the model is missing an obvious, settled fact. This is the same class of
gap already named and accepted elsewhere in this project (Bowers, Freiermuth/Tremble): real qualitative
coaching intent that doesn't reduce to a clean statistical correction. The coachspeak overlay (shipped
2026-08-30) already surfaces Waddle's real, positive quotes directly on the board as informational
context - Payton's "real good after the catch... good at separating" comment and OC Davis Webb's "he's
gonna play everywhere" comment are both already tagged and visible - which is the right, already-built
treatment for exactly this situation, not something needing a new numeric fix.

**Net conclusion**: two real, validated null results this round (WR durability power-checked and
confirmed null; destination-team-quality tested and rejected at every position) plus one honestly-named
open limitation (Waddle's real upside case rests on qualitative coaching intent no backward-looking
stat model can validate, already partially surfaced via coachspeak). No code shipped from this
investigation - reported plainly rather than force-fitting a correction for one named player, matching
this project's established discipline.

### 2026-09-01 (cont'd) - live refresh: real roster-cutdown day, plus a Reserve-status bug that reopened the Watson-shaped gap

Routine `refresh-board` skill run. Re-pulled injuries/Sleeper/rosters/current depth chart. This landed
squarely on real 2026 NFL roster-cutdown day (Aug 29 - Sep 1) - the board's player count actually
DROPPED from 740 to 639 on the first rebuild, a much bigger swing than a routine refresh normally
produces, so investigated before trusting it rather than assuming it was fine because the backtest
numbers were unchanged (they don't depend on live data at all, so they couldn't have caught this).

**Real, expected churn**: 69 of the 101 disappeared players are genuinely `CUT` and 2 are `RET` -
correctly excluded, matching real roster cutdown news (spot-checked Bailey Zappe via web search:
confirmed cut by the Jets 8/29, signed to their practice squad 9/1 - practice-squad players correctly
don't appear in nflverse's active-roster table at all, so this is accurate, not a data gap). 24 more
lost their nflverse roster row entirely for the same reason (mostly deep-bench journeymen who didn't
make a 53-man roster and aren't on any active team's practice squad either).

**Real bug found and fixed: `find_players_returning_from_lost_season`'s `active_roster` filter required
status == "ACT" specifically, not just "not RET/CUT."** This directly reopened the exact Deshaun-Watson-
shaped gap that function was built to close on 2026-08-27, for the exact case it was built to handle -
a player recovering from a lost season, sitting on a real Reserve designation (PUP/IR/NFI - RES in
nflverse's status field) at the moment of a preseason roster snapshot. Confirmed directly: Tank Dell
(HOU WR, zero 2025 games, literally cited as this function's own docstring example) disappeared the
instant his 2026 status flipped ACT -> RES in this pull. 6 real players hit this (Tank Dell, Cole
Turner, Johnny Wilson, Chris Collier, Irvin Charles, Skylar Thompson) - a real, current gap, not a
one-off. The main board's own final filter (`EXCLUDED_STATUSES = {"RET", "CUT"}`) already treats
Reserve/PUP/IR as worth ranking; this function's own gate was stricter than that without a stated
reason and directly conflicted with the pipeline's own established philosophy for the one population it
targets. Fixed to use the same RET/CUT-only exclusion (see the function's own docstring in season.py for
the full writeup) - all 6 players correctly reappeared after the fix, board back to 647 rows (740 minus
the 93 real cuts/retirements/practice-squad players).

**Team-PPG-consistency check (the Watson-catching diagnostic): clean.** Every team has a real
depth_chart_rank==1 QB row. 12 teams sit below the 4.06 historical-normal-ratio floor (BUF, KC, BAL,
JAX, NE, LAC, GB, PHI, MIA, CLE, DAL, TB) - this matches the ALREADY-DOCUMENTED, accepted pattern from
2026-08-27 (elite/rushing-QB teams trending below the old baseline, plausibly real league-wide QB-
rushing growth since the ratio's 2010-2025 baseline was set) - not a new finding, not investigated
further.

**Verified the biggest real rank swings via web research rather than assuming the mechanism was
right just because it changed something**: (1) Jadarian Price (SEA rookie RB, real pick 32 overall -
corrected an earlier mistaken assumption that he was Arizona's pick, he was always Seattle's) is now
real-news RB1 there (Spokesman, 9/1/26) with Zach Charbonnet dropped to RB4 - both moves are the
role-security-discount mechanism working exactly as designed on real, confirmed news. (2) Jordyn Tyson
(NO rookie WR, real 8th overall pick) dropped from depth-chart rank 2 to 5 - confirmed via web search
he's on IR with a hamstring injury, out at least 4 games; the drop correctly reflects that, even though
some outlets still list him as a "true" WR1 talent-wise. (3) Keenan Allen showing team=IND, confirmed
real (signed with the Colts 8/19/26) - his rank-3 depth slot there correctly triggers the role-security
discount on a new team. All three checked out as accurate; none needed further action.

Regenerated both boards (647 rows each), both composite boards, and `board_data.json`; republished the
same Artifact URL (data-only refresh).

### 2026-09-01 (cont'd) - Travis Hunter (and 12 others) recovered: a real, general fix for a career-long stat-tracking gap

User flagged Travis Hunter (WR/CB, Jacksonville, real 2025 #2 overall pick) missing from the board.
Confirmed the already-documented root cause (2026-08-31 entry) more precisely: his gsis_id
(00-0040718) IS resolvable and consistent across `draft_picks` and `current_depth_chart` (real WR,
JAX, pos_rank 4) - not a crosswalk bug - but `weekly_stats` has LITERALLY ZERO rows for him across all
145 stat columns (offense and defense), for any week of his career. A genuine upstream gap in
nflreadpy's own stat tracking, plausibly because he's a rare true two-way player the provider's
classification doesn't cleanly bucket.

This meant he fell through EVERY existing path: not the veteran model (needs a `target_season - 1`
season_stats row - he has none, ever), not the 2026 rookie class (`current_picks` only looks at
`draft_picks[season == target_season]` - he was drafted in 2025), and not `find_players_returning_
from_lost_season` either (that function requires real games 2-3 seasons back to distinguish "returning
from injury" from "career over" - a player who's NEVER had an NFL stat row obviously can't clear that
bar, by design).

Checked the real scope before fixing (matching this project's established practice): 13 real,
currently-active players league-wide fit "drafted, zero career stats, active roster" - Hunter is the
only draft-capital-significant, real-usage name in the group; the rest are legitimately thin
(deep-round backup QBs who've never played, a longtime fullback whose real per-play production is too
small to generate a qualifying row, buried TEs) and would be correctly near-worthless even if included.

Shipped `find_players_missing_career_stats` (season.py): finds real, drafted QB/RB/WR/TE picks from
ANY season before the target season with zero career `season_stats` rows who are on an active (not
RET/CUT) target-season roster, and feeds them into the ROOKIE curve (not the veteran model - there's no
trailing performance to condition a Ridge model on, same reasoning as a true rookie) via their real,
if now-stale, draft pick. Wired into `build_draft_rankings.py` right where `current_picks` is built,
concatenated in before `project_rookies`. Team resolution, depth-chart-rank merge, and role-security
discount all apply automatically afterward via the existing pipeline (same as any other rookie/veteran
row) - confirmed Hunter's real, current JAX/WR4 depth-chart slot flows through correctly.

**Honest, stated limitation**: routing a second-year-plus player through the rookie curve is a bounded
approximation, not a precise projection - it will systematically UNDER-credit real usage growth since
being drafted that a curve calibrated on true FIRST-season outcomes has no way to see. Verified this is
better than the alternative (complete invisibility), not that it's exact: Hunter now projects at
overall rank 40 (half-PPR), ppg_pred 10.15, games_est 15.0 - a real, sensible WR4-role number, likely
still conservative relative to his actual expected role given real reporting about Jacksonville's plans
for him, but a defensible floor rather than a missing player.

Regenerated both boards (660 rows each, +13 from the fix), both composite boards, and `board_data.json`;
republished the same Artifact URL.

### 2026-09-01 (cont'd) - collapsible controls row + static rank while searching

Two mobile/UX fixes to the published draft-board Artifact, no data changes. (1) User reported only
seeing ~8 players at a time on a phone - traced to the masthead's `.controls` row (search/scoring/
view/position/drafted toggles) wrapping across multiple lines at narrow widths, which the already-
sticky masthead+table-header mechanism (see `artifact_sticky_header_lesson.md`) then permanently
reserves at the top of the viewport. Added a "Filters" toggle button that collapses the whole controls
row via `.hidden` (which the platform's own injected `[hidden]{display:none!important}` reset makes
authoritative over `.controls`'s own `display:flex` - confirmed this ONLY works because of that
platform-supplied rule, not something a bare local HTML file would get for free, after a first local
test without it gave a false "doesn't visually hide" result). Defaults collapsed on a narrow first-time
viewport (`matchMedia('(max-width: 640px)')`), remembers an explicit user choice in localStorage from
then on either way. Calls the existing `syncMastheadHeight()` on toggle so the sticky table header
immediately follows the new, shorter masthead height - verified via a real browser (not just jsdom,
which can't compute CSS layout): collapsing saved 79px of masthead height even at a wide desktop
viewport where the controls fit on one line already; the real win is larger still at mobile widths
where they'd otherwise wrap across 2-3 lines.

(2) User reported the `#` rank column changing while typing into search - a real regression of the
same static-rank property already shipped for drafting (2026-08-31): `currentRows()` was still
filtering by the search query BEFORE assigning `_rank`, so narrowing the search re-numbered the
remaining rows from 1. Fixed by moving the search filter to run AFTER rank assignment, same pattern
already used for the drafted-hide filter - search and drafting both now just narrow which of the
already-numbered rows are visible, neither renumbers anyone. Position filter still legitimately
renumbers (unchanged) - it's a real, different ranked pool, not a display narrowing.

Verified with an extended jsdom regression suite (21 assertions: filters-toggle collapse/expand/
persistence, rank-stability across search, position-filter renumbering, draft-and-keep-others'-rank,
view-toggle round trip) plus the real-browser check above for the one thing jsdom can't verify (actual
CSS layout/hidden behavior). Republished the same Artifact URL, data unchanged.

### 2026-09-01 (cont'd) - Smyth/Winks added as consensus sources; consensus columns simplified; checkbox fix

User added Joel Smyth's and Hayden Winks's redraft rankings (both half-PPR and full-PPR .docx exports)
to `data/paid/ConsensusRankings/`, same weight as Dataroma/Barrett/Hansen (1.0, vs. CSI's 0.5 and our
own model's 0.25 - see `SOURCE_WEIGHTS`). Both files share an identical, simple structure (a 4-column
Rank/Player/Position/Team Word table, one player per row) - confirmed before writing one shared
`load_docx_rankings` loader instead of two near-duplicate ones. Parsed via the same zipfile+XML
approach already used for `coachspeak.py`'s Discord export (not imported from there - kept local to
consensus.py, since that helper is private to a module with a different job) - no new dependency.
Match rates: Smyth 150/150 (perfect - a shallower, higher-confidence list); Winks 259/304, with the 45
unmatched confirmed as entirely K/DST (positions this project doesn't track) plus 3 real players
(Phil Mafah, Jarquez Hunter, Emari Demercado) correctly showing team="FA" - free agents post-cutdown,
not on our board for the same reason they're not on anyone else's roster right now.

`build_composite_board` now blends 7 sources total (our model + 6 external). Composite CSVs
(`composite_board_2026_*.csv`) still carry every source's own rank in full, for any future spot-check -
only the ARTIFACT's embedded payload changed.

**User's second request, implemented in the same pass: stop showing one column per external source in
the Consensus view - just show the blended Consensus number - and add our own projected PPG as a
column.** With 7 sources now, one-column-per-source was heading toward genuinely unusable clutter on
top of the general decluttering the user asked for. New Consensus columns: `#`, Player, Team, PPG (our
own `ppg_pred`), Consensus, Src. `COMPOSITE_COLS` in `build_board_artifact_data.py` trimmed to just
`player_id, player_display_name, consensus_overall_rank, consensus_position_pct, n_sources` - the
per-source rank columns are no longer embedded in the artifact's JSON at all (board_data.json actually
SHRANK, 1651KB -> 1293KB, despite adding 2 more sources, purely from no longer carrying their per-source
detail). Removed the now-dead `csiCell` helper and trimmed `ASCENDING_DEFAULT` to match, rather than
leaving unused references around.

**Real bug caught by the jsdom regression suite before publishing, not after**: the row-render code
unconditionally read `cols[4]/cols[5]/cols[6].width` for every row regardless of view, which threw
`Cannot read properties of undefined` the instant Consensus view (now only 6 columns, indices 0-5) was
selected - a direct consequence of shrinking the column array without checking every place that indexed
into it by a hardcoded position. Fixed by guarding those lookups (`cols[4] ? ... : ''`). Also hardened
the test harness itself while catching this: it was reporting a clean "26 passed, 0 failed" even with
this exact runtime exception firing (only console.error, not a failed assertion) - added an explicit
window `error` listener that fails the suite on any uncaught exception, not just on assertion mismatches,
so a real bug like this can't hide behind a green test run again.

**User's third report, fixed in the same pass: a stray dot rendering in the lower-right corner of every
checkbox on mobile.** Root cause: a bare native `<input type="checkbox">` sized down to 15x15px with
only `accent-color` set - a known rendering inconsistency on some mobile browsers at small custom
sizes. Replaced with a fully custom-drawn checkbox (`appearance: none` + a CSS `::after` checkmark),
which removes native rendering entirely rather than trying to patch around its quirks - verified
end-to-end in a real browser (not just jsdom, which can't render CSS): unchecked state is a clean
square with no artifact, and clicking still correctly drafts/hides a player and updates the drafted
count, confirming the interaction logic wasn't affected by the visual rewrite.

Verified with an extended jsdom suite (26 assertions, including 5 new ones for the simplified consensus
columns and the no-uncaught-errors check) plus the real-browser checkbox/consensus-column check above.
Regenerated both composite boards, `board_data.json`, and republished the same Artifact URL.

### 2026-09-01 (cont'd) - prev_ppg + team-change/rookie flag added; row rendering refactored; Clear-all added

User asked for three more Artifact changes: rename PPG to make clear it's the 2026 PREDICTION, add a
real 2025 PPG for comparison, add a column flagging a rookie or real team change, and (separately,
urgently) a way to clear all checked draft boxes after finishing a real draft with 164 checked.

**Real 2025 PPG added as an actual board column, not just an artifact-side lookup.** The board
previously had no raw single-season PPG retained anywhere (only `wavg_ppg`, the model's own recency-
weighted multi-season blend, which isn't the same number and isn't on the board CSV either). Added
`prev_ppg` to `build_draft_rankings.py`: a direct merge of `season_stats[season == draft_season - 1]`'s
real `ppg` onto `vet_board`, correctly NaN for true rookies and for the small "missing career stats"
population (Travis Hunter et al. - see the earlier 2026-09-01 entry) since neither has a real 2025 row
to pull from. This is a genuine board column now (in both CSVs), not an artifact-only hack - available
for any future use beyond just this display.

**Artifact columns**: renamed `PPG` -> `2026 PPG` and added `2025 PPG` (both views), plus a `New?`
column (checkmark, hover shows "Rookie" or "New team") derived once at data-load time as
`is_rookie || team_changed` for both scoring formats. `team_changed` had to be added to
`MODEL_COLS` in `build_board_artifact_data.py` (it already existed on the board CSV, just wasn't
embedded in the artifact's JSON before).

**Refactored row rendering to eliminate an entire class of bug, not just re-fixed the same one again.**
The prior column-index scheme (`w3`/`w4`/`w5`/`w6` + `cols[n].width` inline lookups, guarded ad hoc
after the Smyth/Winks round broke it once already) would have needed a FOURTH guard variable the
moment Our Board and Consensus diverged to 5 vs. 4 non-frozen columns this round - the same fragile
shape, just with one more patch on top. Replaced entirely with `nonFrozenCellHtml(r, col)`, a function
that switches on each column's own `sort` key rather than its position in the array - adding, removing,
or reordering a column in `COLUMNS` can no longer produce an out-of-bounds read, since there's no
positional index left to go out of bounds. Also hardened the test harness's own confidence in this:
the jsdom suite already added a "no uncaught window errors" check in the previous round, which cleanly
caught nothing needed fixing this time (34/34 passed, including 8 new assertions for the new columns
and the Clear-all button) - direct evidence the earlier hardening was worth doing, not just a rerun.

**Clear-all button**: a small button next to the drafted-toggle, hidden when nothing's drafted, using a
double-click-to-confirm pattern (first click arms a "Sure? Click again" state for 4 seconds, second
click within that window actually clears) rather than a native `confirm()` dialog, which would look
out of place against this artifact's own theme and can't be styled. Verified end to end in a real
browser: drafting, arming, and clearing all worked correctly and matched the jsdom assertions.

Regenerated both boards, `board_data.json` (composite boards untouched - prev_ppg/team_changed don't
touch the consensus blend), and republished the same Artifact URL.

### 2026-09-01 (cont'd) - 2026 PPG column removed; real RB rate-model bug found while investigating (not yet fixed)

User: our top skill-position 2026 PPG prediction (Gibbs, 18.42 full-PPR) looks too conservative - real
2025 PPG for at least 7-8 other skill players beat that. Verified before reacting either way: exactly
true on the current board - 10 other skill players' real 2025 PPG exceed Gibbs's own 18.42 (McCaffrey
24.5, Nacua 23.4, Robinson 21.8, Taylor 21.3, Smith-Njigba 21.2, Achane 20.2, Chase 19.6, St. Brown
19.1, Rice 18.8, McBride 18.6).

**Investigated why, rather than assuming it's just expected Ridge shrinkage (the already-documented
QB pattern - Mahomes/Burrow/Daniels/Lamar - see the 2026-08-27/08-28 entries) and found something more
specific and likely fixable.** Decomposed Gibbs's own RB Ridge prediction feature-by-feature: his
`wavg_ppg` (20.53, already diluted below his real 2025 21.58 by the 3-year recency blend) contributes
+13.6 via the model's 0.66 coefficient - the expected shrinkage pattern. But `wavg_cushion` (an NGS
coverage-distance metric) contributes **-16.2 points on its own** - a bigger swing than wavg_ppg's own
contribution, nearly canceling it out. Checked the coefficient's real basis before trusting it:
`wavg_cushion` has a non-null (real, non-imputed) value for only **5 of 1,624 RB training rows (0.3%
coverage)** - matching and extending the already-documented finding from 2026-08-09 that "NGS's
receiving tracking barely covers RBs at all" (there measured at ~0.07% for a related NGS field). A
coefficient fit on effectively 5 real data points is not a trustworthy signal regardless of its value,
and Gibbs happens to be one of the rare RBs with genuine coverage there, so he eats it at close to full
force. This is a plausible, evidenced, DIFFERENT mechanism than the already-accepted QB shrinkage
story - not just "the model is conservative for elite players," a specific, thinly-covered feature
likely doing real damage to a small set of RBs with real NGS receiving data.

**Not fixed yet - flagged for the user's go-ahead before touching the RB model**, matching this
project's standing discipline (test/validate before shipping, get explicit sign-off before a rate-model
change given how much downstream ranking depends on it). The natural next step, if the user wants it:
walk-forward test dropping (or requiring a much higher coverage threshold for) `wavg_cushion` in the RB
feature set, the same way sparse NGS fields have been gated before elsewhere in this project.

**Shipped what was explicitly asked in the meantime**: removed the `2026 PPG` (our own `ppg_pred`)
column from both Artifact views. `2025 PPG` (real, actual - unaffected by this concern), `New?`,
Games/Total/VBD stay. Footer updated to note VBD/rank/Total are still internally driven by the same
rate prediction even though it's no longer shown as its own column - hiding the column doesn't change
the underlying ranking, just what's visible per-player. Verified with the jsdom suite (33/33, updated
to expect the column gone) and republished the same Artifact URL. No board/CSV/model changes in this
round - purely a display change pending the user's decision on the wavg_cushion investigation.

**Follow-up, same day: ran the walk-forward test and shipped a real fix - but an honest result, not the
one originally expected.** Walk-forward compared the RB Ridge rate model with vs. without
`wavg_cushion` (2018-2025, 8 test seasons): aggregate MAE/Spearman are statistically indistinguishable
either way (MAE 2.6739 vs 2.6742, Spearman 0.7414 vs 0.7414, paired t-test p=0.19) - expected, since the
feature is a near-constant (median-imputed) value for 99.7% of RB rows regardless of who's being
predicted. Dug into WHY it's so sparse and found something decisive: all 5 non-null RB training rows
EVER belong to the exact same single player - Cordarrelle Patterson (2017-2021), a unique hybrid WR/RB/
returner NGS happens to track as a receiver. The fitted coefficient is not a generalizable RB signal at
all, it's effectively a description of one unusual player's own career trajectory. Shipped: dropped
`wavg_cushion` from `RB_VET_FEATURES` (kept for WR/TE, where real coverage is much richer - ~41%/26% -
and drawn from many different players, not one). Verified no regression: half-PPR backtest RB Spearman
0.802010 -> 0.801859 (noise-level), QB/TE/WR byte-identical (untouched, as expected).

**Honest correction to the original diagnosis, reported plainly rather than glossed over**: rebuilding
the board after the fix found Gibbs's own `ppg_pred` barely moved (18.42 -> 18.41, full-PPR) - the
`wavg_cushion` fix does NOT explain his specific low number after all. Re-examining why: since the
feature sits at the same imputed (constant) value for virtually every RB, Ridge's own joint fitting
absorbs its "contribution" almost entirely into the intercept term for imputed rows - removing the
feature just re-absorbs that same amount back into the intercept, netting out to nearly the same
prediction. The fix is still real and worth keeping (it removes a genuine, demonstrated risk - a
single-player-derived coefficient that WOULD matter for any future RB who gets real, non-imputed NGS
coverage that differs meaningfully from Patterson's own numbers - with zero aggregate cost either way),
but it is a cleanup, not the explanation for Gibbs. The real, still-standing explanation for his specific
case remains the already-documented, already-investigated-and-accepted general pattern (Ridge shrinkage
on `wavg_ppg` itself - his 20.53 recency-weighted rate only translates to a 0.66x coefficient
contribution) - the same limitation this project has repeatedly tested corrections for and rejected
(age x elite interaction, QB streaming multiplier) because they didn't generalize on real data. No
further fix attempted this round without new evidence, matching that standing discipline.

Regenerated both boards, composite boards, and `board_data.json`.

### 2026-09-01 (cont'd) - New? column spacing tightened

User: the New?/2025 PPG columns "look oddly far apart." Root cause: the New? column's HEADER text was
left-aligned (no alignment class) while its BODY cells centered the checkmark (`td.center`) - that
header/body mismatch, plus a wider-than-needed 55px column mostly sitting empty (~95% of rows have no
checkmark), read as a gap rather than a column. Centered both header and body (`th.center` added
alongside the existing `td.center`), narrowed the column to 46px (matching the `#` column), and
tightened its padding specifically (`td.new-col`) rather than inheriting the generic 10px cell padding
built for wider numeric columns. Verified visually in a real browser before publishing (not just
jsdom, which can't render CSS layout) - the column now reads as a clean, proportional checkmark slot
between Team and 2025 PPG. Republished the same Artifact URL alongside the wavg_cushion board refresh.

### 2026-09-01 (cont'd) - row-detail simplified to sim range only; footer cleaned up, weighting no longer public

User: remove coachspeak quotes and coach reliability from the row-detail panel (keep only simulated
season range + bust/boom probability); clean up the footer; don't disclose how sources are weighted in
the Consensus blend.

**Row detail**: removed the "Recent coachspeak" and "Coach reliability" sections from `detailHtml`
entirely - only the simulated-season-range block (p10/median/p90, bust/boom/full-season probability)
remains, alongside the existing manual-override warning banner. Removed the now-unused `relBar` helper
rather than leave it as dead code. The `.detail` panel was a 2-column CSS grid built specifically to
place coachspeak beside reliability+sim - with only one block left, switched it to a plain single-column
panel (dropped the grid properties and the narrow-screen override that existed only to collapse that
grid, both now moot). Verified in a real browser: the panel reads as one clean block, no leftover empty
grid space. Also trimmed `MODEL_COLS` in `build_board_artifact_data.py` (dropped `coachspeak_notes`,
`coachspeak_last_date`, `reliability_injury`, `reliability_depth_chart`, `reliability_usage_workload`,
`reliability_transactions`) - the page no longer displays them, so no reason to embed them;
`board_data.json` shrank from 1346KB to 695KB as a direct result. The coachspeak overlay itself
(`coachspeak.py`, the merge in `build_draft_rankings.py`) is untouched - still computed and still on the
CSV outputs, just no longer surfaced in the Artifact.

**Footer**: rewritten shorter and, per the explicit request, no longer states the exact per-source
weighting (previously: "counts a QUARTER as much, and CSI HALF as much, as the other 5 sources") - now
just names the 6 external sources blended into "Consensus" without the formula. Also dropped the now-
stale coachspeak/reliability disclaimer sentence and the "documented in CLAUDE.md" internal cross-
reference, both of which no longer apply now that PPG isn't shown as a column and coachspeak isn't
shown in detail.

Verified with the jsdom suite (38/38, including 4 new assertions confirming the detail panel shows sim
content but no coachspeak/reliability text) plus a real-browser check of both the detail panel and the
final footer text. Republished the same Artifact URL. No board/CSV/model changes in this round - display
and payload-trimming only.

### 2026-08-31 (cont'd) - Dataroma half-PPR export wired in

Previously the half-PPR composite board silently reused Dataroma's PPR export (only one file existed) - user
grabbed and dropped in a real half-PPR export (`ff-dataroma-redraft-rankings-half-ppr.csv`). `load_dataroma`
itself needed no changes (format-identical CSV, just different underlying numbers); `build_composite_board.py`
now picks the file via a `DATAROMA_FILES = {"ppr": ..., "half_ppr": ...}` dict keyed on `--scoring`, falling
back to the PPR file if a scoring-specific one isn't present (fails soft, same pattern as the OC-CSV loader,
rather than erroring over an optional per-format refinement). Verified the two formats now genuinely diverge,
not just theoretically capable of it: De'Von Achane's Dataroma rank 17 (PPR) vs 18 (half-PPR), Christian
McCaffrey 6 vs 5 - small, real, directionally-sensible shifts (receiving-dependent backs lose a little ground
in half-PPR). Regenerated both composite boards + `board_data.json`, all 26 tests still pass, republished.
Barrett and Hansen still have only one (assumed-PPR / confirmed-PPR) export each - same treatment as before,
not changed this round.

### 2026-09-02 - 3 more consensus sources (10 total), a standalone K/DST consensus, Consensus as default view

User asked to add 3 more people's ranks "to get to 10" (our model + 9 external): Jeff Bell and Sigmund Bloom
(PPR-only `.xlsx` exports, reused for both scoring formats - same fallback precedent as Dataroma), and Josh
Norris (same 4-column docx format as Smyth/Winks, both scoring formats provided). `load_tiered_xlsx_rankings`
(consensus.py, new) parses Bell/Bloom's shared format: a "Rank" column that's either a real overall-rank
integer or a "Tier N" label row (no player of its own), "Player" combining name+team ("Ja'Marr Chase CIN" -
team is always the trailing token, verified against a real suffix case, "Stetson Bennett IV LAR"), and "Pos"
combining position+position-rank ("WR1", "PK28", "TD32" - this source's own kicker/defense labels, remapped
to this project's "K"/"DST"). Deliberately reads the rank column POSITIONALLY (`row.iloc[0]`), not via
`raw["Rank"]`, since the file also has a differently-purposed "Rank\nvs ADP" column that collides on the name
"Rank" once a header's embedded newline is stripped - a real gotcha caught before it silently pulled the
wrong column. `load_norris` reuses `load_docx_rankings` directly (identical format to Smyth/Winks). All three
added to `SOURCE_WEIGHTS` at 1.0 (matching Dataroma/Barrett/Hansen/Smyth/Winks) and wired into
`build_composite_board`'s QB/RB/WR/TE composite (bringing every skill-position player's `n_sources` to 10).

**User separately noted all these sources also carry K/DST and asked to aggregate those too, with filter
buttons.** This project's own model has never projected kickers or defenses (out of scope from the start -
see the Data Sources section) - checked which of the 9 external sources actually cover K/DST before building
anything: Dataroma/Barrett/Hansen/CSI don't (confirmed by inspecting each export's own position list); Bell/
Bloom have full coverage (32/32 K, 32/32 DST each); Winks has partial (18 K/24 DST); Norris has 1 each
(negligible but real, since his own list runs to ~300 overall and happens to include exactly one K/DST at the
tail). Built `build_kdst_consensus_board` (consensus.py, new) as a SEPARATE function from Bell/Bloom/Winks/
Norris only - not anchored to our board's player set the way the main composite is (there's no board to
anchor to), instead a union of every K/DST player ANY of the 4 sources ranks.

**Two real data-quality bugs found and fixed before trusting the K/DST merge, not shipped broken:**
1. DST identity varies by source format ("Miami Dolphins" from Bell/Bloom vs. bare "MIA" from Winks/Norris) -
   canonicalized to TEAM CODE instead of name text, reusing `data.TEAM_CODE_FIXES` plus a locally-added
   `"JAC": "JAX"` fix (Jacksonville is coded differently across these specific exports - not covered by the
   existing project-wide map, which normalizes a different, unrelated set of sources). Verified this actually
   fixed real duplicates (Jacksonville/Rams DST rows collapsed from 2 rows each to 1, `n_sources` 2->4).
2. A genuine mojibake byte in Bell's own export ("Eddy Piñeiro" -> "Eddy Pi�eiro") was scattering the same
   real kicker across 2 unmatched rows even after accent-stripping fixed the JOIN (`_strip_accents`, via
   `unicodedata` - confirmed real: entity-key dedup succeeded, `n_sources` correctly showed 4, only the
   DISPLAY name was broken). Fixed by preferring a source's clean spelling over a mojibake one when building
   the master player list (a stable sort on a `_mojibake` flag before `drop_duplicates`), rather than always
   trusting whichever source happens to load first.

Output: `output/draft_rankings/composite_board_kdst_{season}_{scoring}.csv` (66 rows: 34 K, 32 DST) - wired
into `board_data.json` via a new `build_kdst_rows` helper in `build_board_artifact_data.py` that gives every
MODEL_COLS field (ppg_pred, games_est, vbd, sim_*, etc.) an explicit null, since K/DST rows share the exact
same JSON row shape the artifact's JS already expects rather than needing special-case handling there.

**Artifact changes**: added K/DST theme colors (`--k`/`--dst` CSS vars, light+dark) and two new filter chips
next to QB/RB/WR/TE. Since "Our Board" view is entirely empty dashes for K/DST (no model prediction exists),
clicking K or DST from that view auto-switches to Consensus (the only view with real data for them) rather
than showing a useless all-dash table - doesn't fire the other direction, only steers away from a view that
would show nothing.

**Separately shipped, same session: the long-open "reorganize columns so 2025 PPG doesn't blend into 2026-
projected ones" TODO** (flagged 2026-09-01, deferred pending the user's specific layout preference - see the
now-resolved `artifact_column_cleanup_todo` memory). User picked "reorder + vertical divider" from 3 mocked
options. `2025 PPG` was already positioned right after Player/Team/New? from a prior session; added a
`divider: true` flag on the first projected/consensus column in each view's `COLUMNS` config (`games_est` for
Our Board, `consensus_overall_rank` for Consensus), rendered as a `.col-divider` left-rule class on both the
header `<th>` and every body `<td>` in that column (so the rule runs unbroken down the table, not just across
the header row). Also added a small "actual" sub-label under the `2025 PPG` header (a `note` field rendered
via `<br><span class="col-note">`) to make the real-vs-projected split explicit rather than only implied by
position.

**User then asked to default the page to Consensus view instead of Our Board** - `state.view`/`state.sortKey`/
`state.sortDir` defaults swapped to match `VIEWS.consensus`, and the HTML markup's own hardcoded `active`
class on the view-toggle buttons moved from "Our Board" to "Consensus" so the two don't drift apart on first
paint (a real, easy-to-miss class of bug if only the JS state were changed).

**User caught a real wording issue after this shipped**: the subtitle said "Consensus-ranked (9 sources)" -
technically referring to the 9 EXTERNAL sources, but reading as if this board's own model weren't part of the
blend at all. Fixed `VIEWS.consensus.label` to "(10 sources)" and reworded the footer to lead with "10
sources... this board's own model plus 9 trusted external sources" rather than "9 trusted external sources"
first - both now correctly frame the model as one of the 10, not separate from them.

**A real, transient publish issue hit twice this session, diagnosed rather than assumed-broken**: two
consecutive republishes of the live Artifact rendered completely blank in the real browser for 15-25+
seconds (one even triggered a CDP screenshot timeout, "renderer frozen"). Verified the HTML/JS itself was NOT
the cause before concluding anything: served the exact same file from a local `python -m http.server` and it
rendered instantly and worked perfectly (K/DST filters, divider, Consensus default, accent-fixed kicker name,
all correct) - then published a brand-new, differently-ID'd artifact with the identical content and it ALSO
initially rendered blank, then came up fine after ~15s. Confirmed via `read_network_requests` that the
platform's own telemetry/tracking endpoints were returning 503 during this window. Conclusion: a real,
transient platform-side delay, not a code bug - waiting longer resolved every case. Worth remembering: don't
assume a blank/frozen Artifact render means the published HTML is broken - verify locally first (a plain
static file server sidesteps the platform's own frame-runtime wrapper entirely) before spending time
debugging code that already tested clean.

Added `openpyxl` as a new dependency (Bell/Bloom's `.xlsx` exports) - `uv add openpyxl`, no other packages
needed. Regenerated both composite boards, both K/DST boards, and `board_data.json`; republished the same
Artifact URL (`a675377a-...`) three times this session (10-sources+K/DST, default-view swap, source-count
wording fix) - all three verified live in a real browser before considering the round done. Also created one
extra, unintentionally-duplicate Artifact (`0cdf3e5d-...`, from a diagnostic "is it just this one that's
broken" test) - not used, no action taken on it (no delete capability in the tool), the main URL is still the
one with the durable link.

### 2026-09-04 - live VBD + position-scarcity banner in the Artifact; a real preseason-market-consensus
feature shipped for RB/WR/TE (Brock Bowers investigation, reopened and closed)

**Live VBD (Artifact-only, no model change).** User asked what else could improve the VBD model; separately
noted they've been drafting off the Consensus view because they don't fully trust our own VBD yet - a real,
useful signal about where to invest next. Scoped two features together (user picked "both" over a
clarifying question): a view-agnostic position-scarcity banner (compact pills under the title, e.g. "RB
27/30", tracking how many startable players remain before replacement level at each position - useful no
matter which ranking you're actually drafting from), and live VBD recompute on the Our Board view itself
(replacement level shifts as players are checked off drafted, instead of staying frozen at the pre-draft
snapshot).

Required deriving per-position `replacement_points`/`replacement_rank` at artifact-build time
(`build_replacement_constants` in `build_board_artifact_data.py` - recovered directly from any player's own
row, `points - vbd`, then counting how many players sit at/above it) and embedding them in `board_data.json`
under a new `replacement` key. **First implementation was mathematically clean but backwards in a way that
would have been actively confusing, caught by a jsdom test before publish**: a "remaining demand" framing
(reduce the replacement RANK by how many players are already drafted at that position) made VBD *shrink* for
remaining players as bench-tier guys got drafted - the opposite of "a positional run makes what's left look
scarcer." Fixed to a simpler, more intuitive definition: always take the Nth-best player among whoever's
still undrafted, N held FIXED (not demand-adjusted) - this correctly raises remaining players' VBD when
anyone AT-OR-ABOVE the current replacement line gets drafted (a real run), and correctly leaves it unchanged
when a deep-bench player gets drafted (no real change in scarcity). Verified both mathematically (worked the
index algebra by hand for small examples before trusting it) and in a real browser: drafting the top RB
raised every other RB's live VBD exactly as designed. 23/23 jsdom tests, real-browser spot-check before each
publish.

Separately added a **read-only "2026 VBD" column to the Consensus view** (between 2025 PPG and Consensus, per
the user's explicit placement ask) - a frozen snapshot of the pre-draft VBD (`r.vbd_static`, captured once at
data-load time before the live-recompute logic ever runs), deliberately decoupled from Our Board's live
value so the Consensus view's own external-source comparison isn't a moving target while drafting. Confirmed
the two are genuinely independent via a test that drafts players and checks Consensus's own VBD number stays
fixed while Our Board's version visibly moves for the same player.

**Bowers/TE-market-gap investigation: reopened and actually closed this time, not just re-explained.** User
pushed back on "known limitation, use your own judgment" and asked directly: how do we get the MODEL to act
on this, not leave it to manual judgment. Deliberately avoided re-treading already-rejected angles (routes x
YPRR matching market opinion, within-season trend features, depth-chart-rank bias, incoming-competition - all
tested and honestly rejected in earlier sessions) and looked for something genuinely new: does REAL
HISTORICAL preseason market consensus predict REAL FUTURE OUTCOMES beyond what this project's own stat-based
features already capture - a fundamentally different, legitimate test from "does matching the market's
CURRENT opinion look better," which this project has correctly and repeatedly rejected (the market is a
diagnostic prompt, not a target to fit).

**Found a real, usable historical data source, previously undiscovered by this project**: dynastyprocess/
data's GitHub repo carries `db_fpecr.parquet` - NOT the same as the `_latest`-suffixed file this project has
used before for a single current snapshot - a real ACCUMULATED archive of daily FantasyPros ECR scrapes since
Dec 2019 (1.83M rows), including `redraft-{qb,rb,wr,te}` pages with real preseason (Aug-Sep) snapshots for
every season 2021-2026. The nflreadpy downloader and the github.com/.../raw redirect both hit the same
transient connection resets already documented elsewhere in this project for other dynastyprocess files -
worked around by hitting `raw.githubusercontent.com` directly (confirmed reliable via both curl and Python's
own `requests`, unlike the redirect chain).

**Rigorously walk-forward tested before building anything into the pipeline**, same standard as every other
feature in this project: for RB/WR/TE (2022-2025, the seasons with real training-data-worthy ECR history),
built `preseason_ecr_log` (log of the real historical preseason position rank - same treatment
`fit_rookie_curve` already gives draft pick, another real market-set ordinal) and trained Ridge with vs.
without it. Aggregate effect was real but modest (TE Spearman roughly flat, RB/WR both improved). The
decisive test was **the cohort that actually matters**: rows where the baseline model's own implied rank and
the real ECR rank diverge by a lot (>=8 spots) - the exact Brock Bowers shape (a young/recently-injured
talent the market rates far above what trailing box-score stats alone suggest). On that cohort, MAE improved
in **all 12 tested folds (RB/WR/TE x 4 seasons), never once reversed** - RB pooled improvement +0.084, WR
+0.047, TE positive every season. The "convergent" cohort (model and market already agree) showed no
consistent benefit, exactly as expected - a real, well-targeted, non-blanket signal, not a coincidence of
pooling. **QB tested separately and came back weaker/mixed** (smaller samples, QB's own well-documented extra
volatility - one of four divergent-cohort folds went the wrong direction, aggregate MAE was flat-to-slightly-
worse) - deliberately excluded, matching this project's standing "don't blanket, check by position" rule.

**Shipped for real**: `data.load_market_ecr_history` (new loader, cached via `pull_data.py` to
`market_ecr_history.parquet`, added to the `--refresh-live` set since the CURRENT season's own preseason ECR
keeps accumulating new scrape dates through early September); `season.compute_preseason_market_rank` (reduces
the archive to one row per player-season: the latest Aug1-Sep10 snapshot, crosswalked to `player_id` via the
same per-season normalized-name join pattern `paid_data.build_name_crosswalk` already established) and
`add_preseason_market_features` (left-merge, NaN/median-imputed for seasons/players with no resolvable
snapshot - pre-2021 seasons have no real August coverage at all). `preseason_ecr_log` added to
`SKILL_VET_FEATURES` (flows to WR/TE directly and to RB via its existing derivation from SKILL_VET_FEATURES),
NOT to `QB_VET_FEATURES`. Wired into both `build_season_training_table` and `build_prediction_features` (a
real, one-line bug caught before running anything: the CURRENT season's own crosswalk needs the in-progress
prediction TABLE's player/season identity, not `season_stats`, which has no row yet for a season that hasn't
been played - `build_prediction_features` was fixed to crosswalk against its own `table`).

**Verified on the real board, not just the isolated test**: 2025 holdout backtest improved for RB (0.802 ->
0.806) and WR (0.809 -> 0.815), essentially flat for TE (0.825 -> 0.825, matching the isolated test's modest
aggregate effect there), unaffected for QB (0.733 -> 0.740, small movement attributable to routine roster/
live-data drift between runs, not this feature, since QB never received it) - Half-PPR. **Brock Bowers
specifically: TE3 (rank 58, VBD 15.72) -> TE2 (rank 44, VBD 26.15), now ahead of Kittle** - McBride also
gained (VBD 41.01 -> 55.76), both real, market-informed moves rather than name-targeted patches (the fix
applies to every RB/WR/TE, not just these two). Regenerated both scoring formats' boards, both composite
boards, and `board_data.json`; republished the same Artifact URL (data-only refresh, no layout/logic changes
needed for this piece).

Net: closed the loop the user specifically asked for - "how do we get the model to act on this instead of
leaving it to my own judgment" - with a real, validated, generalizable fix rather than a philosophical
explanation, using a genuinely new data source and a test methodology (real future outcomes, not market
opinion) consistent with this project's standing discipline throughout.

### 2026-09-04 (cont'd) - rookie curve gets the same preseason-market-consensus feature; a real, large,
league-wide role-security bug found (flagged, not yet fixed) - Matthew Golden/KC Concepcion/Makai Lemon/
De'Zhaun Stribling investigation

User pushed further on the rookie-WR gap: "we've had a previous focus on how rookie RBs do so well, but for
rookie WRs you only have a high VBD for [Carnell] Tate. There are also second year WRs with bad VBD that are
in better situations such as Matthew Golden" - asked to look at Golden, KC Concepcion, Makai Lemon (later
also De'Zhaun Stribling). Two genuinely separate findings came out of this, one shipped, one deliberately not.

**Real bug fixed first, mechanical, no judgment call**: Stribling's `draft_picks.parquet` cache had a stale
`gsis_id` (NaN) despite the already-existing pfr_id crosswalk fix (2026-08-13) working fine on a FRESH pull -
nflreadpy's own `load_players()` ID-sync source had simply caught up to his ID since the cache was last
built. Re-pulled `draft_picks.parquet` (`--force`) and it resolved (`00-0041035`) - confirmed as a real,
current 2nd-round pick (#33 overall, SF) via web search, not the UDFA/no-gsis_id population his old board
entry looked like. Honest note: fixing the crosswalk alone made his OWN VBD look WORSE (-51 -> -67), because
it exposed him to the role-security discount below for the first time - not a regression, just correctly
applying an existing (probably miscalibrated for his specific role-type) rule that a bug had been
accidentally shielding him from.

**Rookie curve extended with preseason_ecr_log (RB/WR/TE), shipped.** Direct extension of the veteran feature
shipped earlier the same day - the natural next step already flagged in that entry. `fit_rookie_curve`
(season.py) now fits `ppg ~ a + b*log(pick) + c*preseason_ecr_log` (2-feature OLS via sklearn
`LinearRegression`, replacing the old 1D `np.polyfit`) for RB/WR/TE - the rookie's OWN real historical
preseason ECR in their draft year (confirmed the market DOES rank true rookies in these boards from week one,
not just after an established track record - Concepcion/Lemon/Stribling all resolve in the real Aug-Sep 2026
`redraft-wr` snapshots). QB kept on the pure pick-only curve (`ppg_ecr_coef` forced to 0) - walk-forward
tested separately and came back the wrong direction (pooled MAE 4.47 -> 4.72, Spearman 0.523 -> 0.491,
divergent-cohort -0.25), the same weaker/mixed QB result already found for the veteran version of this
feature, now independently confirmed for rookies too. `ROOKIE_MARKET_FEATURE_POSITIONS = {RB, WR, TE}`
records this.

Walk-forward validated 2021-2025 (same methodology as the veteran feature - the ECR archive has no real
August coverage before 2021): real, consistent gains at all three included positions - pooled MAE improved
(RB 2.94->2.93, WR 2.28->2.25, TE 1.76->1.64), Spearman improved (RB 0.469->0.511, WR 0.592->0.611, TE
0.593->0.627), and WR specifically improved in EVERY SINGLE test-season fold's Spearman (2022-2025), the
cleanest result of any feature tested this project. The divergent cohort (pick-only prediction and real
market rank disagree by >=8 spots - exactly the Concepcion/Lemon shape) improved for all three (RB +0.08 n=98,
WR +0.03 n=158, TE +0.10 n=69) - real signal concentrated exactly where it's supposed to be, not an artifact
of pooling.

`project_rookies` reworked to match: renames gsis_id->player_id EARLY now (previously done only at the very
end) so the current draft class's own row-level preseason_ecr_log can be merged in before applying the curve,
via a new `_with_display_name_fallback` helper (draft_picks-derived tables carry `pfr_player_name`, not
`player_display_name` - compute_preseason_market_rank's crosswalk needs the latter, fallback only where
missing). `compute_rookie_walk_forward_residuals` (feeds the Monte Carlo rookie residual pool) updated to
match - caught and fixed a real duplicate-column bug while wiring this in: it called `fit_rookie_curve`
(which does its own internal ECR merge) on `train`, but had ALSO pre-merged the same ECR data onto the full
table before the loop - two merges of the same column collide into `_x`/`_y` suffixes. Fixed by only merging
onto `test` outside the function, letting `fit_rookie_curve` handle `train`'s own merge internally.

Verified on the real board: Concepcion (CLE, pick 24) ppg_pred 7.04->7.75, VBD -34.87->-25.76; Lemon (PHI,
pick 20) ppg_pred 5.83->6.35, VBD -47.18->-40.22; Stribling (SF, pick 33) ppg_pred 4.90->5.42, VBD
-61.02 (after both fixes, from an original -51.07 before either); Tate (TEN, pick ~10) VBD 44.42->55.94 -
real, meaningful, market-informed movement for every real rookie WR on the board, not name-targeted patches.
RB sanity check (Love/Price, the case this whole rookie-curve architecture was originally built around)
unaffected as expected - Love stays RB1-tier, Price stays near replacement. Golden (GB) barely moved from
today's earlier veteran-model fix alone, since he's a 2nd-year player on the VETERAN path, not the rookie
curve - his suppression is the role-security issue below, not something this fix touches.

**Found, but NOT fixed - a real, large, league-wide role-security miscalibration, flagged for a dedicated
future investigation.** All three flagged WRs (Golden, Lemon, Stribling) share an identical signature on the
CURRENT live depth chart (`current_depth_chart.parquet`): `pos_rank=3`, `pos_slot=8`. Checked what that slot
means across the WHOLE league (every team's `pos_slot=8`/`pos_rank=3` player) and it's consistently the
**starting slot receiver** - a real starter in a true 3-WR-starter offense, not genuine bench depth. The
naive `apply_role_security_discount` WR gate (`depth_chart_rank>=3`, 0.78x) can't tell "3rd starter in a
3-starter system" apart from "genuine 3rd-stringer," because `pos_rank` is just a flattened 1-7 enumeration
across THREE separate depth tracks (X/Z/slot, each with its own starter+backup), not a true "how good is this
player" ladder. Scope check: **32 players league-wide currently show this exact pattern** (one on almost
every team), including real, established starters - Cooper Kupp, Keenan Allen, Calvin Ridley, Jakobi Meyers,
Jauan Jennings - all getting the same discount as an actual bench player. Cross-checked Golden's real-world
role via web search: Jordan Love named him the starting X receiver for 2026 ("locked in... expecting big
things"), directly contradicting the bench-tier treatment the naive rank implies.

**Why this wasn't fixed today, deliberately**: the HISTORICAL depth chart source used to originally calibrate
the 0.78x WR discount (`nfl.load_depth_charts()`, week-1/2 snapshots) has a fundamentally CRUDER schema than
the current live pull - `depth_team` (starter=1/backup=2, with multiple players legitimately TIED at
depth_team=1 for a 3-WR set) and `formation`, not the current live pull's `pos_slot`/`pos_rank`. There is no
clean, already-available way to reproduce the same X/Z/slot distinction historically without real additional
engineering (and it's not obvious the tie structure even supports cleanly identifying WHICH of the tied
players is specifically "the slot guy" retroactively). Shipping a refined gate without walk-forward validating
it against real historical outcomes would repeat exactly the kind of mistake this project has caught and
reverted before (the age x elite interaction, the QB streaming multiplier) - a plausible-sounding, real-looking
pattern that still needs to earn its place with real evidence, not just a compelling live-data anecdote.
Flagged here as the clear next priority, with a concrete starting point: reconstruct an equivalent "tied at
the top depth_team, not real bench" signal from the historical schema (treating ALL players sharing the
top depth_team as real starters regardless of how many, rather than an artificial 1/2/3 ladder) and re-run
the SAME contemporaneous week-1/2-vs-real-outcomes test `apply_role_security_discount`'s docstring already
documents, split by whether that reproduces a materially different (smaller) bias for the "tied-starter"
population than genuine depth_team>=2 bench players.

Regenerated both scoring formats' boards, both composite boards, and `board_data.json`; republished the same
Artifact URL.

### 2026-09-04 (cont'd) - slot-track-starter role-security fix: walk-forward validated, then shipped

User: "start on both" - the rookie-curve market-consensus extension (done above) and the flagged-but-not-
fixed WR role-security bug. Did the validation this entry's predecessor explicitly said was needed before
shipping anything.

**Built the historical equivalent of the live pos_slot/pos_rank distinction.** `nfl.load_depth_charts()`'s
historical schema (no pos_slot at all) uses `depth_team` (starter=1/backup=2/deeper=3+), where multiple real
players legitimately TIE at depth_team==1 for a real 3-WR personnel set - confirmed at scale: 212 real team-
seasons (2018-2025) show a 3-way tie there, 212 show a clean 2-way tie, RB/TE show only 1-2 instances total
(3-way-tied co-starters is essentially a WR-only phenomenon - real football sense, teams don't run 3-RB or
3-TE personnel as a base package). This is the direct historical analog of "starter of your own depth-chart
track" - the schema doesn't know WHICH track (X/Z/slot) each tied player belongs to, but doesn't need to for
this test: the question is just whether being tied at the top (regardless of count) predicts a different bias
than genuine bench.

**Merged against this project's own real walk-forward veteran-model residuals** (`compute_walk_forward_
residuals`, same real-outcomes standard as every other feature test here - not a new ad-hoc model). Result,
WR only (RB/TE had too few 3-way-tied instances to test): a 3-way-tied starter shows essentially ZERO bias
(mean resid -0.02 ppg, n=290, p=0.93) - statistically indistinguishable from a clean, uncontested WR1/WR2
(+0.27 ppg, p=0.15, also not significant) - while genuine bench (depth_team>=2) shows a real, highly
significant overprediction bias (-0.50 ppg, n=449, p<0.0001). The direct tied-starter-vs-bench comparison is
itself significant (mean diff +0.48 ppg, p=0.026) - real, decisive evidence these are two different
populations currently getting the identical treatment, not just a compelling live-data anecdote.

**Shipped `compute_slot_track_starters`** (season.py): for the LIVE current-season depth chart (which DOES
have `pos_slot`), flags any WR who is the minimum `pos_rank` within their own team+pos_slot group - i.e. the
starter of their own track, regardless of what their flattened overall `depth_chart_rank` says. Wired into
`apply_role_security_discount`: a WR exempted this way skips the 0.78x discount even if `depth_chart_rank>=3`.
Merged in `build_draft_rankings.py` right alongside the existing `depth_chart_rank` merge. RB/TE/QB gates
untouched (no real evidence there, and no real 3-way-co-starter population to have tested in the first place).

Worth noting: this directly reverses a documented judgment call from an earlier, unvalidated pass at the same
merge site ("pos_slot instead distinguishes different depth-chart columns... and isn't what we want here") -
that comment predates this walk-forward test; today's evidence says pos_slot IS exactly the right signal for
this specific purpose, just not for computing `depth_chart_rank` itself (which still correctly uses the
flattened pos_rank everywhere else).

**Verified on the real board (both scoring formats), real and substantial movement, not oversold**: Golden
VBD -60.3 -> -41.98 (rank 185->158), Lemon -40.22 -> -16.23 (rank 148->120, the single biggest mover),
Stribling -61.02 -> -42.89 (rank 186->159), Jakobi Meyers -9-ish -> **+13.97 (now above replacement)**,
Jauan Jennings -> -9.19 (nearly at replacement), Cooper Kupp -18.06, Calvin Ridley -41.58. Explicitly checked
the fix doesn't over-fire: genuine deep-bench WRs (depth_chart_rank>=5 - Tank Dell, Ricky Pearsall, Christian
Kirk, Jayden Higgins) remain heavily discounted as before (VBD -47 to -77), and 28 WRs still sit at
depth_chart_rank==3 with a real, large negative VBD even after the exemption fires - the fix removes ONE
specific wrongly-applied bias, it doesn't force every exempted player to look good; several genuinely have a
weak underlying rate/opportunity prediction for other, separately-evidenced reasons (Golden and Stribling
both still negative, for instance - the exemption helped, it didn't fully resolve either case, which is the
honest, expected outcome of fixing one specific bias rather than force-fitting a bigger number).

Backtest headline numbers unchanged (board-build-time fix, not a training-time change - same as every other
role-transition correction in this pipeline). Regenerated both scoring formats' boards, both composite
boards, and `board_data.json`; republished the same Artifact URL. Closes out both halves of "start on both"
from this session - the rookie-curve extension and this fix were pursued as two genuinely separate
investigations (different populations, different data sources, different validation), not bundled together
just because they were requested in the same breath.

### 2026-09-04 (cont'd) - Monte Carlo to 10k sims, a real box plot in the Artifact, boom widened to top-10 -
and a real, live-published data-corruption bug found and fixed

User asked to (1) run more Monte Carlo, (2) get an explanation of what boom/bust mean, and (3) replace the
Artifact's single-point sim indicator with a real box plot. `sim_p25`/`sim_p75` were already computed by
`simulate_season_outcomes` but never exposed past the CSV - added to `MODEL_COLS`/`KDST_MODEL_COL_DEFAULTS`
in `build_board_artifact_data.py`. `n_sims` default bumped 2000 -> 10000 in both `simulate_season_outcomes`
and `simulate_roster_outcomes` (full pipeline run time went ~1min -> ~2min, still fine). Artifact's detail
panel rewritten from a single dot-on-a-line to a real box-and-whisker plot (two whisker segments p10-p25/
p75-p90, a filled IQR box p25-p75, a median tick) - verified pixel-correct in a real browser.

Boom/bust definitions, as implemented (`simulate_season_outcomes`): **bust_prob** = P(simulated total <
that position's own replacement level) - "how often does this pick fail to outscore the wire." **boom_prob**
= P(simulated total >= that position's own current top-N average total_points_pred), a bar recomputed from
the board itself each run (not hardcoded). Widened N from 5 to 10 per user request - top-5 made "boom" too
rare a bar to be a useful decision signal outside true elite-tier players; top-10 gives real players (not
just the top handful) a differentiated, meaningful probability (spot-checked: Bijan Robinson went from a
rarer top-5 bar to 60%+ boom probability under top-10, a genuinely more useful number).

**Separately, a real, serious bug was found and fixed - it had already been published live.** The Artifact's
data-splice step (embedding the fresh `board_data.json` into `draft_board_source.html`) has always worked by
running a small Python script that does `lines[N] = new_line` with N a hardcoded line number remembered from
an earlier `grep -n` in the SAME session. This round, CSS and JS edits (for the box plot) were made to the
file BEFORE the next splice, shifting every line number after them - the splice script still used the OLD
line number, so it overwrote a line of real footer HTML (`Stored only in your own browser.<br>`) instead of
the actual data-blob line, injecting the fresh JSON in the middle of the `<footer>` paragraph and leaving the
ORIGINAL (stale) data blob orphaned later in the file with its own `</script>` still intact. Net effect: two
`<script id="board-data">` tags in one document (invalid HTML), a truncated footer sentence, and - because
`document.getElementById` silently uses the first match regardless, the jsdom test suite only exercises JS
logic (never validates surrounding HTML), and a real-browser visual check happened to focus on the box plot
rather than scrolling to read the footer character-by-character - **this was published live and went
unnoticed for one full publish cycle.**

Caught it by explicitly re-reading the live published artifact (`Artifact action:"read"`) and grep-counting
`<script id="board-data"` in the saved output - found 2, not 1. Traced the exact damage with string search
(not line numbers): the real footer text and the correctly-positioned original data blob were both still
intact, just with one line destroyed and a stray copy injected earlier. Fixed properly with a Python script
keyed entirely on the literal marker `<script id="board-data"` (never a line number) - found both
occurrences via `.find()`, kept the real intervening footer content byte-for-byte (captured from the file
itself, not retyped by hand - an initial hand-retyped reconstruction attempt was caught by an assertion
mismatch before it could ship a SECOND, differently-wrong version), removed the misplaced blob, restored the
truncated "browser.<br>" text, and replaced the correctly-positioned blob's JSON with fresh data. Verified
by re-reading the republished artifact: exactly 1 occurrence of the marker, footer text reads correctly in
full ("Stored only in your own browser."), file size back down from 1.7MB to the expected ~950KB (no more
duplicate payload).

Saved as a persistent memory (`artifact_data_splice_lesson.md`) - the fix going forward: never hardcode a
line number for this splice; always re-derive the insertion point fresh from the unique string marker, assert
exactly one occurrence before AND after, and separately grep-check a real content anchor near the boundary
(not just run the JS test suite, which cannot catch this class of bug) before considering a publish verified.

### 2026-09-04 (cont'd) - "buy the recovering star" tested and REJECTED: high-role players coming off a real
injury underperform the model's OWN prediction, not the reverse (Tucker Kraft motivating case)

User asked to test a specific, real-world-motivated hypothesis: does the model correctly value a player who
was in (or heading into) a genuinely high target/snap role before a real injury cut their season short -
Tucker Kraft (GB TE) as the concrete example. Verified his real situation first: a torn ACL in November 2025
(after a real breakout - TE2 in scoring behind only McBride at the time), activated off PUP Aug 1 2026,
participated in full 11-on-11 drills Aug 16, multiple real reports confirming he's "on track for Week 1" -
a clean, on-schedule recovery, not a lingering/uncertain one. Real market gap confirmed: all 9 external
consensus sources have him TE5-7 (consensus_overall_rank ~68), our own board has him TE17-20 (rank ~116-123)
- a large, real divergence, the same shape that's motivated several other real fixes this session (Golden,
Lemon, Stribling, Bowers).

**Built a proper walk-forward test rather than assuming the market-gap intuition was right** (the standing
discipline this whole project has followed - "the market is a diagnostic prompt, not a target to fit"). Used
this project's own real walk-forward veteran residuals (`compute_walk_forward_residuals` - already reflects
the CURRENT full pipeline: GBM durability, the TE elite-usage durability boost, AND the preseason market-
consensus feature shipped earlier this same session) and compared real (actual - predicted) ppg error for a
"high role, recent real injury" cohort (top-quartile `wavg_target_share` within position AND
`prev_games_played < 10`) against a "high role, stayed healthy" comparison group, TE/RB/WR, 2018-2025.

**Result: the opposite of what the market-gap intuition would predict.** High-role players coming off a
recent injury systematically UNDERPERFORM the model's own already-durability-adjusted prediction - they do
not exceed it:
- TE: high-role+injured mean ppg_resid = **-0.99** (n=23, p=0.029, real) vs. high-role+healthy +0.07 (no
  bias, p=0.72). Direct comparison significant (p=0.030).
- WR: high-role+injured mean ppg_resid = **-1.64** (n=45, p=0.0023, real) vs. high-role+healthy +0.04 (no
  bias). Direct comparison significant (p=0.0027) - and this HELD UP out-of-sample on a genuine calibrate
  (2018-2021)/validate (2022-2025) split, validation period -2.58 ppg, p=0.0019 (not just a pooled artifact).
- RB: no real signal either direction (n=18, p=0.58 - too few real instances to say anything).

**Refined further to rule out a mixed-population confound**, since a blunt "played fewer than 10 games" gate
mixes real acute injuries (Kraft's ACL-tear shape) with benched/committee/unclear-cause absences: restricted
to players with a DOCUMENTED severe injury-report designation (Out/Doubtful) in their own prior season - the
pattern held, and for TE actually got STRONGER (-1.24 ppg, n=14, p=0.0094) - not an artifact of averaging in
non-injury low-games players.

**Conclusion, and why nothing was shipped**: this is a real, validated, out-of-sample-confirmed finding that
runs directly counter to the "buy the recovering star, the market knows something we don't" theory that
motivated the investigation - the honest, disciplined outcome per this project's standing practice (see the
McCaffrey old-injury pattern, the Bo Nix/Burrow durability tests, and multiple other rejected-corrections
this session alone) of following the evidence even when it contradicts the motivating anecdote. Plausible,
real-world-sensible mechanism: not every "clean" ACL recovery is actually 100% by Week 1 in practice - lost
explosiveness, a team managing snap counts/routes early in the return, or a subtler decline the box score
doesn't immediately show could all produce exactly this pattern, and durability corrections (which address
AVAILABILITY) structurally can't capture a RATE effect like this.

**Direct read on Kraft specifically**: his current suppression (ppg_pred 7.72 vs. his own real 2025 rate of
12.65) is NOT shown by this test to be a bug worth correcting upward - if anything, the real historical
record for players in his exact situation argues for real caution, not optimism, regardless of how strongly
the market currently feels otherwise. His games_est (13.52) is already fairly generous (~0.8 games behind a
fully healthy TE1, reflecting the already-shipped TE elite-usage durability boost correctly firing for him -
his `wavg_target_share` of 0.149 clears that boost's 0.125 gate) - the gap is concentrated in the RATE
estimate, which this test suggests is more defensible than the market-gap alone would imply. This does not
rule out that OTHER, already-documented mechanisms (the Ridge-shrinkage-for-elite-profiles pattern, and
multi-year wavg_ppg dilution from a weaker rookie/sophomore season) are still contributing to his specific
number - those remain open, separately-diagnosed, accepted limitations, not resolved or reopened by this
result.

Standing reference for future sessions: if a similar "recovering star the market loves" case comes up again
(high role + real recent injury), this test is the answer, already run and validated - don't re-litigate the
market-gap intuition from scratch; the real, out-of-sample evidence says caution is warranted, not a boost.

### 2026-09-04 (cont'd) - Monte Carlo phase 3 (partial): same-team RB teammate coupling shipped for the
roster tool, QB-drags-pass-catchers tested and correctly left unbuilt

User asked to pick up phase 3 of the Monte Carlo roadmap (correlated cross-player simulation - scoped since
phase 1/2 shipped, deliberately deferred until then: "a bad QB week dragging his own receivers down together,
dynamic vacated-opportunity on injury"). Tested both pieces against real walk-forward residuals before
building anything, same discipline as every other feature this project has shipped.

**QB-drags-pass-catchers: tested, real but too weak to build.** Correlation between a team's QB ppg_resid and
that same team's WR/TE mean ppg_resid, same season, 2018-2025 (n=477 team-seasons): Spearman rho=0.119
(p=0.009, real) but Pearson r=0.067 (p=0.147, NOT significant) - a real but small, marginal effect. Not built.

**Same-team RB teammate coupling ("dynamic vacated opportunity"): real, validated in direction, shipped for
the roster-simulation tool specifically.** Tested whether a player's own ppg_resid correlates with a
TEAMMATE's games_resid (same team, same position, same season) - i.e. does one RB's unexpected absence show
up as a real opportunity bump for the other RB on the roster, dynamically, not just as the already-existing
static prior-season vacated_opportunity feature. Real, clearly significant negative correlation for RB
(r=-0.080, p=0.00006, n=2,536 pairs) - much weaker for WR (r=-0.025, p=0.042) and not significant for TE
(r=-0.032, p=0.186, real football sense - TE rooms rarely run a true committee). Scoped to RB only per user
choice, matching where the real signal actually is.

Fit the actual regression coefficient (not just the correlation) via OLS: `ppg_resid ~ slope * sum(teammates'
games_resid)`, aggregating properly across teams with 3+ RBs (not just pairwise, which double-counts).
Calibrate (2018-2021) slope=-0.051 (p=0.040), validate (2022-2025) slope=-0.096 (p=0.00011) - the effect held
up and even GREW out of sample, a good sign it's real. **But the decisive practical test - applying the
calibration-period slope to predict the validation period's ppg_resid - did NOT reduce MAE** (2.4645 ->
2.4667, flat/slightly worse): the effect is real and reproducible in SIGN, but too noisy in exact MAGNITUDE
to sharpen any single player's point estimate. This is the same shape of result that's killed several other
corrections in this project (real correlation, unstable magnitude, no accuracy gain) - the difference this
time is the INTENDED USE isn't a point-estimate correction at all.

**Shipped `_apply_rb_teammate_coupling` in `simulate_roster_outcomes` only** (NOT `simulate_season_outcomes`,
which simulates single players across the whole board, not roster construction) - `RB_TEAMMATE_COUPLING_SLOPE
= -0.0751` (the full 2018-2025 pooled fit). Within each simulated universe, for same-team RB pairs/groups on
the drafted roster, a teammate's own games_resid draw (how far above/below their games_est they landed in
THAT universe) shifts a player's simulated ppg in the opposite direction before re-multiplying by that
player's own unchanged games draw - means stay essentially unbiased (the adjustment averages to ~0 across
many draws), only the JOINT/correlation structure changes. Verified directly on a real committee backfield
(Jadarian Price/Zach Charbonnet, SEA): raw correlation between their simulated season totals went from
+0.004 (independent, as before) to **-0.076 after coupling** - matching the real, empirically-measured
relationship almost exactly. Confirmed non-RB players (a QB in the same test roster) and RBs with no roster
teammate are completely unaffected. Also bumped `scripts/simulate_roster.py`'s own `--n-sims` CLI default
from 2000 to 10000, matching the board-wide simulation's default bumped earlier this session.

Net: phase 3 is now partially built - the one piece (RB opportunity-sharing) that cleared real, validated
evidence shipped for the roster tool specifically (where joint realism is the actual goal, not point
accuracy); the other piece (QB-drags-catchers) was tested honestly and correctly left unbuilt given how weak
the real signal turned out to be. `simulate_season_outcomes` (phase 1, single-player board view) is
unaffected either way - this is scoped to roster-level simulation only, matching what was asked.



### 2026-09-11 - weekly-projections page shipped; a real, large bias found and fixed in project_weekly_points

Moved into the "weekly projections phase of the season" per the user's request - reconstructed real,
bias-free Week 1 projections (using the last pre-kickoff data pull, 2026-09-04, since a same-day live
refresh had already overwritten the raw data with post-Week-1 information - honestly caveated as NOT a
literal Wed-6pm snapshot, the closest available one) and built durable infrastructure for this going
forward: `scripts/build_weekly_projections.py` locks a week's opponent-adjusted projections into a
COMMITTED csv (`data/weekly_locks/week{N}_2026_{scoring}.csv`) before that week's games are played -
unlike everything else in this pipeline, a weekly projection can't be honestly regenerated after the fact
(re-running later would silently bake in real hindsight: updated depth charts, in-game injuries). Also
restructured the published Artifact into two pages under a real site-nav header (Draft Board / Weekly
Rankings), reusing the existing split-table/frozen-column/sticky-offset mechanics rather than duplicating
them - verified with a 24-assertion jsdom suite plus real-browser pixel checks (sticky offsets measured via
getBoundingClientRect, page switching, sort/search/filter) before publishing.

**User's follow-up, comparing against ESPN's own numbers, caught a real bug**: Jahmyr Gibbs projected at
15.4 weekly points (PPR) vs. ESPN's implied ~21-22 ppg (369.07 season points / ~17 games). Diagnosed before
assuming anything: the season-long `ppg_pred` (20.99) was actually already close to ESPN's own rate - the
gap was entirely in `project_weekly_points`' redistribution formula, which multiplied every single week by
`games_est / 17` (Gibbs: 13.97/17 = 0.82). That term was a SEASON-level durability discount (spread evenly
across all 17 weeks because there's no signal for which specific weeks a player sits) being silently applied
to a SINGLE upcoming week's point estimate too - conflating "how many games will this player miss somewhere
this season" with "will he play THIS specific game," which are different questions once you're locking one
week at a time right before it happens.

**Walk-forward tested before shipping anything** (matching this project's standing discipline) - real
historical weekly actuals, 2019-2025 (~33k player-weeks the player actually suited up for), comparing the
current formula (`ppg_pred * matchup_factor * games_est/17`) against dropping the discount entirely
(`ppg_pred * matchup_factor`, i.e. assume they play). Result: the discount produces a real, large,
position-general NEGATIVE bias (pooled -2.02 ppg; QB -4.84, RB -2.26, WR -1.44, TE -1.35) - the model was
systematically under-predicting real single-game output at every position, exactly matching the user's "too
conservative" read. Dropping the discount is close to unbiased everywhere (pooled -0.08; QB -0.89, RB -0.18,
WR +0.17, TE +0.00) and QB even improves on raw MAE too (6.73 vs 7.58). RB/WR/TE take a small, honestly-
reported MAE cost from dropping the discount (worse by ~0.05-0.85 ppg depending on position, tested against
a floor/sqrt/half-discount middle ground too - none beat "no discount" on bias while none beat "current" on
MAE by enough to justify the added complexity) - a real bias-vs-MAE trade-off, not a clean win on every
metric, but the bias is what directly explains the user's complaint and what matters for a single week's
point estimate.

**Shipped**: `project_weekly_points` no longer multiplies by `games_est/17` at all. Instead, added
`WEEKLY_DEFINITE_OUT_STATUSES` (Out/IR/PUP/NFI/Suspended/Exempt/Doubtful) - a player carrying one of those
CONTEMPORANEOUS statuses (from `current_injury_status`, real and live at lock time - exactly the per-week-
specific signal the old season-average discount was crudely standing in for) or an active
`manual_override_note` gets that week zeroed directly, instead of every player getting a fractional discount
regardless of whether there's any real reason to expect them out. Bye weeks still zero as before. Re-locked
Week 1 with the corrected formula, same pre-kickoff snapshot (so the bias-free property is unchanged) -
Gibbs' PPR Week 1 number moved 15.37 -> 19.80, and the RB1 tier as a whole now reads as a real RB1 tier
(Taylor 19.84, Gibbs 19.80, Achane 18.45, Barkley 18.40) instead of being uniformly suppressed.

**Weekly Monte Carlo, scoped but not yet built** (user asked "are we considering a monte carlo sim" for the
weekly page - currently there is none; the season-level sim only operates at the season grain). Real plan,
built on the same walk-forward infrastructure already validated above: the residual pool for a weekly sim
should be REAL SINGLE-WEEK prediction errors (actual - `ppg_pred * matchup_factor`, the now-corrected
formula), not the season-level residual pool `simulate_season_outcomes` already uses - a season average
smooths out week-to-week variance a single week doesn't have, so reusing the season pool would understate
weekly boom/bust range. Same shape as the already-shipped season sim (10k draws, p10/p25/median/p75/p90,
bust/boom probabilities) but at the player-week grain; a definite-out week doesn't need simulating (it's a
deterministic 0). Worth checking whether the residual distribution should be conditioned on `matchup_factor`
or `games_est` bucket (does a tougher matchup or a less secure role also mean more VARIANCE, not just a lower
mean) before shipping - not tested yet, flagged as the next real step if the user wants to proceed.



### 2026-09-11 (cont'd) - weekly Monte Carlo shipped; matchup-difficulty research (snap share, personnel
packages) tested and found not to add anything real

User asked to build the weekly Monte Carlo sim, specifically requesting real research into matchup
difficulty first: how it affects snap share by team, and what defenses struggle against specific personnel
packages, by position. Investigated each as a real, separate hypothesis before building anything - three of
four tested ideas came back clean, honest nulls; the fourth (weekly sim itself) shipped.

**Personnel-package defense weakness - real persistence, but decisively rejected on incremental value.**
Pulled nflreadpy's full `load_participation()` schema (2018-2025, not the reduced 3-column version this
project caches - `offense_personnel`/`defense_personnel`/`defenders_in_box`/coverage-type are all real,
available fields never pulled before). Parsed real personnel groupings (11/12/21/etc from RB/TE/WR counts).
Same-game correlation between opponent's personnel mix and points allowed is real but LARGELY MECHANICAL
(WR points allowed correlates with opponent's own 11-personnel rate, r=0.149, p<0.0001 - but that's mostly
just "an offense using more 3-WR sets naturally produces more WR opportunity," not a defensive weakness).
Isolated the DEFENSE-SPECIFIC signal properly: regressed points-allowed on the population-level personnel-mix
effect, took residuals, and found real year-over-year persistence for a defense's OWN personnel-specific
residual (WR-vs-11-personnel r=0.216 p=0.0012; RB-vs-21-personnel r=0.294 p<0.0001, n=222 team-seasons) -
a real, stable, replicable pattern on its own. **But the decisive test - does it add anything BEYOND the
already-existing `defense_strength`/`matchup_factor`? - came back a clean, honest null**: correlating the
personnel-specific residual with the EXISTING model's own prediction residual gave r=0.020 (WR) and r=-0.006
(RB), both statistically indistinguishable from zero, and adding it to the model moved MAE by less than
0.02 points either direction. A defense that looks personnel-specific-weak, once you dig in, is just a
defense that's generally weak against that position - matchup_factor already knows this. Not shipped -
matches this project's repeated finding (O-line quality, team TE target share, incoming competition) that a
real, even statistically persistent signal can still be fully redundant with what's already in the model.

**Matchup difficulty -> snap-share reallocation - clean null, no game-script effect detected.** Tested
whether a tougher matchup at a position (lower matchup_factor) predicts real team-level snap-share shifts
that game (real snap_share.parquet data, REG season, 2013-2025) - both same-position ("does a tough RB
matchup reduce RB snap share") and cross-position spillover ("does it shift snaps toward WR/TE instead").
Every correlation came back negligible: |r| < 0.05 in all 9 combinations tested (RB/WR/TE snap share vs.
RB/WR/TE matchup_factor), several technically "significant" only because of the large sample size (n~6500+)
inflating power, not because of a real effect size. Real NFL teams do not appear to meaningfully change their
RB/WR/TE personnel usage in direct response to pre-game matchup difficulty at this level of analysis - not
shipped, a genuine null result.

**Matchup difficulty -> weekly VARIANCE (the one that actually determines the sim's design) - also a clean
null, which simplified the build.** Bucketed real single-week residuals (2019-2025 walk-forward, same pool
used for the bias fix earlier this session) into matchup_factor quartiles and compared std within each
bucket, by position: QB 7.95-8.45, RB 6.31-6.81, WR 5.70-6.11, TE 4.47-4.85 - noise-level spread across
quartiles at every position, and if anything the EASIEST-matchup quartile trends slightly HIGHER variance
than the toughest (not the intuitive direction, but a small enough effect it's not worth chasing). Confirmed
with a second cut: correlating matchup extremity (|matchup_factor - 1|) against absolute residual gives
r=0.02-0.05 across positions - real but tiny. Conclusion: the weekly sim's residual pool only needs to be
conditioned on POSITION, not matchup difficulty - a much simpler design than initially planned, and one the
data actually supports rather than one assumed for "more realism."

**Shipped: `compute_weekly_walk_forward_residuals` + `simulate_weekly_outcomes`** (season.py) - the weekly
analog of the season-level Monte Carlo, using a SEPARATE residual pool (real single-week actual-minus-
predicted errors, not the season-level pool, since a season average smooths out variance a single week
doesn't have). 10k draws per player-week, reports p10/p25/median/p75/p90 plus sim_bust_prob (P(sim < 3.0
points) - a low, fixed "did this contribute anything" bar, since a replacement-level concept doesn't
translate cleanly to one week) and sim_boom_prob (P(sim >= that week's own top-10 average at the position),
matching the season sim's dynamic-bar convention). A bye or definite-out week (already zeroed by
project_weekly_points) isn't simulated - deterministic 0, no real variance question left once we know
they're not playing. Wired into `build_weekly_projections.py` (computes the residual pool once per scoring
format per lock run) and the artifact's Weekly Rankings page (click any row for the same box-plot UI already
used on the draft board - reused directly, not reimplemented). Re-locked Week 1 with the sim included;
verified Jalen Hurts (top overall week 1) shows a sensible p10=14.97/median=24.84/p90=36.38, 73% boom prob.

Net: one real, validated feature shipped (the weekly sim itself, deliberately simple - position-only pooling,
no matchup conditioning, because the data didn't support anything fancier), three real, honestly-tested
hypotheses rejected with evidence rather than assumed either way. All four investigations used real
historical data before any code was written, matching this project's standing discipline throughout.



### 2026-09-11 (cont'd) - implied-team-total tested at weekly grain (null, worse on validation); real
kickoff-time scheduling gap found and fixed; two real season-ending injuries caught and overridden

User asked to (1) test implied team total (real Vegas spread/total, not a season average) as a weekly
signal, and (2) look at Kenneth Walker III's Week 1 number specifically.

**Kenneth Walker check surfaced a real scheduling assumption error, not a model bug.** His Week 1 number
(9.89 PPR, RB31, tough 0.77 matchup at Denver) checked out fine on its own - Denver really is last season's
#2 run defense (91.1 yds/game allowed), confirmed via web search. But verifying his game's actual date
surfaced something bigger: **KC@DEN is Monday Night Football, 9/14 - not yet played as of this session
(9/11)**. Pulled the real full Week 1 schedule and found only 2 of 16 games (NE@SEA Wed 9/9, SF@LA Thu 9/10)
had actually been played - the other 14 (13 on Sunday 9/13, 1 on Monday 9/14) were still upcoming. The
existing Week 1 lock had been treating the WHOLE week as "already happened" and using one uniform stale
(9/4) pre-kickoff snapshot for every game - unnecessarily conservative for the 14 not-yet-played games, which
could legitimately use the freshest live data without any hindsight-bias risk at all (they hadn't happened
yet).

**Shipped a real kickoff-time split, not just a one-off patch.** `build_weekly_projections.py` now takes
`--played-teams` + `--historical-board-csv`: the (fresh, default) board is the base, and only the teams whose
game has ALREADY happened get their rows swapped in from a saved historical snapshot instead. Re-locked Week
1 as a hybrid: NE/SEA/SF/LA (83 players) from the 9/4 pre-kickoff snapshot, everyone else (28 teams) from
today's live data.

**Real, current pre-game injury news found via web search (not in-game - the user specifically asked to
distinguish these) for three players, all in not-yet-played games:**
- **Brock Bowers** (LV TE, LV@MIA is Sunday 9/13) - meniscus trim 9/9, officially a non-participant on LV's
  own Week 1 injury report (ESPN/NFL Network/the Raiders' own site all confirm), expected to miss "a game or
  two." A short, WEEK-SPECIFIC absence, not season-long - the right mechanism is a per-week override, not a
  season-level one. Added `MANUAL_WEEKLY_OUT` (build_weekly_projections.py) - a (player_id, week) -> note dict,
  distinct from season.py's MANUAL_STATUS_OVERRIDES, that patches `current_injury_status` to "Out" for exactly
  that one locked week (checked by project_weekly_points' existing WEEKLY_DEFINITE_OUT_STATUSES logic) without
  touching his season-long board ranking at all.
- **Ricky Pearsall** (SF WR) and **Jayden Higgins** (HOU WR) - both real, confirmed SEASON-ENDING injuries
  (Pearsall: PCL surgery, placed on IR 8/1/26, 6-12 month recovery pointing to spring 2027; Higgins: torn ACL
  in an 8/26 joint practice, per ESPN/NFL Network). Both already showed `status=="RES"` on the board (correct)
  but the GBM durability model was still predicting a normal games_est (12-14 games) for both, since nothing
  in its feature set knows "this specific player is confirmed out for the entire remaining season" - that's a
  single real-world fact, not a learnable pattern. Added both to `MANUAL_STATUS_OVERRIDES` (season.py,
  games_est=0.0 - unlike Jacobs' placeholder, there's no realistic in-season return here).

**Real bug caught and fixed while wiring the hybrid lock together, not shipped broken**: a player swapped in
from the OLDER historical snapshot was built by whatever season.py code existed AT SNAPSHOT TIME - so
Pearsall's row (his game already happened, SF@LA Thu 9/10, so he came from the 9/4 snapshot) came back with a
real nonzero Week 1 number (7.2 pts) even after adding the override above, since the 9/4 snapshot predates
the override existing in code at all. This is NOT a hindsight problem (Pearsall's Aug 1 IR placement was real
and public well before 9/4), so re-applying the CURRENT `apply_manual_status_overrides` to the assembled
hybrid board (regardless of which source board a row came from) is the correct fix, not a bias risk - verified
Pearsall/Higgins/Bowers all correctly zero out after this fix.

**Implied team total (real Vegas spread/total for that SPECIFIC week, not a season average) - tested properly
at the weekly grain, a clean null that's actually slightly harmful once validated.** This project tested
`implied_team_total` once before (2026-08-09) but only as a season-level feature, where it showed "no
change" - untested until now at the grain where it should matter most (a specific week's real line). Built
real per-team-game implied totals from schedules' own `spread_line`/`total_line` (2019-2025, genuine
historical lines, not derived from results) and tested against real walk-forward weekly residuals (the
already-corrected `ppg_pred * matchup_factor` formula). Same-game correlation is real but tiny for RB/WR/TE
(r=0.036-0.051, p<0.001; QB r=-0.006, not significant) - and the DECISIVE test (calibrate on 2019-2022,
validate on 2023-2025, out-of-sample MAE) shows adding it as a linear correction makes MAE WORSE at every
single position (QB 6.80->6.86, RB 4.70->4.77, WR 4.35->4.39, TE 3.25->3.27) - the same-sample correlation
didn't survive a genuine holdout, a classic overfitting-to-noise pattern this project has caught many times
before. Not shipped - confirms and extends the 2026-08-09 finding rather than contradicting it.

Regenerated both boards, both composite boards, board_data.json, and republished the Weekly Rankings page
with the corrected Week 1 lock (Bowers/Pearsall/Higgins all now show 0, Walker's real number is unaffected
and unchanged at 9.89). Backtest headline numbers unchanged throughout (all board-build-time fixes, not
training-time changes).



### 2026-09-11 (cont'd) - weekly refresh automated: GitHub remote created, scheduled cloud routine ships
the artifact every Tuesday with no manual step

User asked for the weekly artifact refresh (previously a manual "run the pipeline, verify, publish" sequence
each week) to happen automatically - "week 1 is done monday night, refresh week 2 projections tuesday
morning" without having to ask for it each time.

**Real infrastructure constraint discovered, not assumed**: a Claude Code scheduled cloud routine runs in an
isolated sandbox with NO access to this machine's local files - it can only work from a git clone. This
project had no GitHub remote before today. Also ruled out `CronCreate` (session-only, dies with this
conversation, 7-day hard cap regardless) as genuinely durable automation for a full NFL season - only a cloud
routine (`RemoteTrigger`/the `schedule` skill) persists independently.

**Pushed to a new repo**: `gh` CLI isn't installed on this machine, so the user created
`https://github.com/jordohff/ffcc` by hand on github.com and this session added it as `origin` and pushed
(Git Credential Manager, already configured globally, handled auth with no prompt needed). **Real, repeated
friction getting the cloud routine access to it** - two rounds of "connect GitHub"/403 "no repo access"
errors, tried and failed: (1) github.com/settings/installations showed no installed app to configure, only
an "Authorized GitHub Apps" entry (OAuth-level authorization, not the same as an app INSTALLATION with real
per-repo access control); (2) starting a routine directly from claude.ai/code/routines' own repo-picker also
couldn't find the repo. **What actually worked: making the repo public.** A public repo doesn't need the
per-repo installation grant that was the whole blocker - the routine created successfully on the very next
attempt with no other change. Net effect: `ffcc` is now public (confirmed no secrets are committed - all
data is re-pulled fresh by the pipeline itself, nothing sensitive ever lived in the repo).

**Built `scripts/build_weekly_artifact_patch.py` specifically for the cloud environment**, tested in this
session before trusting it in an unattended context: `data/paid/` (FantasyPoints, Coachspeak, the hand-
compiled consensus-rankings CSVs) is gitignored - licensed third-party data this project has never
redistributed even into a private clone, so a fresh cloud checkout will NEVER have it. That means
`build_composite_board.py`/`build_board_artifact_data.py` (both need it) cannot run in that environment.
The new script sidesteps this by reading the CURRENTLY PUBLISHED artifact's board_data.json (via `Artifact
action:"read"`) and patching ONLY the `weekly`/`weekly_meta` keys with a freshly-locked week, leaving
`half_ppr`/`ppr`/`replacement`/`generated_at` (the composite-dependent main board) exactly as a human
session last published them. Verified end to end this session: ran it against the real, current
board_data.json and confirmed the main board's row count/replacement constants/generated_at were byte-
identical while the weekly section refreshed correctly.

**Shipped a real routine** (`trig_01UBH5nGYoBnkhFetPGXnZ5g`, "FF weekly projections refresh"), cron `7 13 * *
2` (Tuesday ~8:07am America/Chicago, an off-the-hour minute deliberately - first fire 2026-09-15), Sonnet 5,
tools Bash/Read/Write/Edit/Glob/Grep/Artifact/WebSearch. The prompt (fully self-contained, since a cloud
routine starts with zero conversation context) encodes the same real discipline this project has followed
manually all session:
- Determines the target week FROM THE SCHEDULE (min/max `gameday` per week in schedules.parquet vs. what's
  already locked under data/weekly_locks/), not just "last locked + 1" - self-correcting if a run is ever
  missed, and explicitly told to proceed honestly (noting it in the lock's own --note) rather than block if
  it ever finds itself catching up on a week that's already partly underway.
- Sanity-checks the rebuilt backtest numbers before trusting them (stop and report rather than publish if a
  position's Spearman craters - a real regression signal, not a real week-to-week swing).
- Runs a SMALL, conservative, sourced real-news check (the same bar established manually this session for
  Bowers/Pearsall/Higgins: only act on multi-source or official-injury-report confirmation of a season-ending
  or definite this-week absence; explicitly told to leave Questionable/Doubtful/rumor-tier signals alone) and
  applies MANUAL_STATUS_OVERRIDES (season-long) or MANUAL_WEEKLY_OUT (single-week) using the exact same
  mechanisms and file locations already shipped in code today, rather than inventing a new one.
- Uses the marker-based, assert-before-and-after HTML splice procedure this project has relied on since the
  2026-09-04 data-splice bug (verify the `<script id="board-data"` marker count and the literal footer text
  survive the edit; stop rather than publish if either check fails) - given directly in the prompt rather than
  left to the fresh agent to reinvent (or worse, re-discover the same bug that already bit this project once).
- Commits and pushes the new lock files (and any override edits) back to `origin master`, but treats a push
  failure as non-fatal to the run - the live artifact publish is the part that actually matters to the user
  day to day.

**Explicit tradeoff, stated plainly to the user rather than glossed over**: this runs and publishes with NO
human review, per the user's own choice when asked. That means the routine could, in principle, publish
something wrong in a week where a genuinely novel situation doesn't fit any of the guardrails written into
its prompt - the same category of real issue this session repeatedly caught by hand (the Wednesday-vs-Monday
kickoff-timing gap, Sleeper's live feed lagging a real meniscus surgery). The prompt's conservative-by-default
posture (skip and report rather than guess) is the mitigation, not a guarantee. Flagged to the user that the
routine can be switched to "do the work, hold for approval" instead if this ever feels too hands-off in
practice - not done today since the user explicitly chose full automation.



### 2026-09-11 (cont'd) - Weekly Rankings set as the default page; lock note moved to the footer

Two small artifact UX changes, requested directly: (1) Weekly Rankings (not Draft Board) is now what loads
first when the page opens - swapped which `<div class="page">` starts `hidden` and which page-tab starts
`active`, no JS logic changes needed since page visibility was already driven purely by the `hidden`
attribute. (2) The per-week provenance note (e.g. the "Hybrid lock: NE/SEA/SF/LA already played..." text) no
longer sits under the week-selector controls - it now lives in the footer, labeled "This week's lock note:",
still updating per selected week via the same `#weekNote` element id (only its position in the markup
changed, `renderWeekSelect()` needed no edits).

While moving it, also fixed a real, stale inconsistency in that same footer: its formula description still
read `ppg_pred × matchup_factor × (games_est ÷ 17)`, describing the OLD discount this session already
removed earlier today - updated to the current `ppg_pred × matchup_factor` formula and the definite-out
zeroing behavior, and removed the now-unused `.week-note` CSS rule. Verified via the jsdom suite (33/33,
updated for the new default-page assertions) and a real-browser check (footer note renders correctly at the
bottom, Weekly Rankings loads by default) before publishing.

### 2026-09-16 - first real routine failure: Sleeper API blocked in the cloud sandbox; Week 2 locked
manually; a committed fallback snapshot fixes it for future weeks

The Tuesday (9/15) scheduled routine fired on time and got through steps 1-2 before hitting a real,
confirmed blocker: `fetch_sleeper_players()` → `api.sleeper.app` returned a 403 from the sandbox's own
egress proxy (`"kind": "connect_rejected", "detail": "gateway answered 403 to CONNECT (policy denial or
upstream failure)"`). The proxy's own README is explicit that this class of denial should be reported, not
retried or routed around - the routine correctly did that (no retry, no partial commit/publish) and sent a
push notification rather than publishing something broken. Confirmed via `RemoteTrigger action:"get_run_log"`
that every OTHER source (all nflreadpy/nflverse-backed - injuries.parquet pulled fine, 85,931 rows,
immediately before the Sleeper call) works from that same sandbox - this is specific to Sleeper's own API
host, not a general network outage.

**No data was actually lost**: Week 2 games don't start until 9/17, so a same-day manual run (this session's
own unrestricted network access) still produced a genuine pre-kickoff snapshot. Ran the full manual workflow
(refresh live data, rebuild both boards - backtest normal range at every position - real-news check, lock
week 2, splice+publish the artifact, commit+push). Real-news check found Sam Darnold (SEA, Out) and A.J.
Brown (NE, IR) already correctly reflected via `current_injury_status` (auto-zeroed for the week via the
existing `WEEKLY_DEFINITE_OUT_STATUSES` check, no manual override needed) and Jordan Love (GB) as only
Questionable (left alone, matching the project's standing "don't act on soft signals" rule). One search
result initially conflated Christian McCaffrey's 2024 Achilles/calf IR stint with 2026 - a second, more
specific search correctly ruled this out; he's healthy for 2026.

**Root-caused whether this was fixable and, since no environment-network-policy tool is exposed to fix it
directly, made the PIPELINE resilient instead of leaving the weekly routine dependent on a human catch every
time.** Added a committed (not gitignored) fallback snapshot, `data/fallback/sleeper_players_snapshot.parquet`
(see that directory's own README) - `scripts/pull_data.py`'s new `_pull_sleeper_players` tries the live API
first and, only on a `requests.exceptions.RequestException`, falls back to copying this snapshot instead of
crashing the whole pipeline (previously a hard, unguarded dependency with no fallback at all - the same
failure mode already documented once before, in the 2026-09-15 routine run, as "no fallback, hard stop").
Every SUCCESSFUL live pull also refreshes the committed snapshot, so it self-maintains at "as fresh as the
last time someone with real network access ran this" without a dedicated upkeep step. Verified both paths
directly: a real `--force` pull (fresh sleeper_players.parquet, 12,227 rows, fallback snapshot refreshed to
match) and a simulated failure (monkeypatched `fetch_sleeper_players` to raise `ConnectionError`, confirmed
it falls back to the committed snapshot rather than raising).

**Known, accepted limitation of the fallback path specifically** (not the nflverse-backed sources, which
always pull live and fresh regardless): if the cloud routine ever has to use the fallback, `current_injury_
status` (Sleeper-only - no other source in this pipeline carries it) and the Sleeper-preferred `team`
override will be however stale the last human refresh left them, for that one run. The routine's own Step 5
(a small, targeted real-news web search) is the intended safety net for exactly this gap - already designed
to independently verify and apply `MANUAL_WEEKLY_OUT`/`MANUAL_STATUS_OVERRIDES` regardless of what the
structured data shows. Given this session runs `pull_data.py` with real network access reasonably often, the
fallback should rarely be more than a few days stale in practice - worth revisiting only if the sandbox's
policy is ever found to have started blocking other hosts this pipeline depends on too.


### 2026-12-22 - weekly projections: injured players zeroed properly, and Josh Jacobs un-zeroed

Injured stars were getting full weekly projections (the Week 15 lock had Jeremiyah Love, on IR, at 14.8).
Fixes, all in `season.py` and `build_weekly_projections.py`:

- **Reserve counts as out.** nflverse roster `status == "RES"` now zeroes a player. It doesn't need Sleeper.
- **Sleeper players with no `gsis_id` are matched** by name + position + team (`fill_missing_sleeper_ids`).
  Sleeper leaves the ID blank for 692 of 854 rostered skill players. Flagged-out players went from 38 to 175.
- **A manual note zeroes a week only if its `games_est` is 0.** Jacobs kept a note after being reinstated
  (`games_est` 9) and was locked at 0 in every week checked from Week 7 on, while playing. For someone out
  now but expected back, also add a `MANUAL_WEEKLY_OUT` entry for each week he misses.

**"Out" still zeroes, tested not assumed.** The worry was that a Tuesday lock sees last week's tag. Of
2018-2025 regulars ruled Out and not on reserve the next week, only 35% played the next game (n=1,289). For
those averaging 8+ ppg (n=483), projecting 0 missed by 3.2 points on average vs. 10.6 for a full projection.
The weekly script prints the notable "Out" players it zeroed; restore a confirmed return with
`MANUAL_WEEKLY_CLEAR_OUT`, which also clears reserve status.

Limits: a player who just changed teams may not match to Sleeper, and a reserve player due back that week
stays at 0 until the roster data updates or someone clears him. The Week 7-15 locks were left as they were.


### 2027-01-01 - game predictions added for the NFL and college (scores and betting picks)

User wants three things from this repo: NFL games, college games, and NFL fantasy. No college fantasy.
`src/ffmodel/games/` turns both leagues into one game table, rates teams adjusted for opponent, projects the
score, and simulates 10,000 games. Run `scripts/predict_games.py`. College needs a slate CSV (`data/slates/`);
the NFL uses nflverse's own lines. Fantasy files were left where they are because the Tuesday routine calls
them by name.

**It does not beat the betting line.** Tested on games it had not seen, average miss on the margin:
college 12.6 vs. the line's 12.2 (1,474 games), NFL 10.2 vs. 9.7 (1,300 games). Its side won 50.6% and 48.7%
against the spread; 52.4% is needed at -110. So the final projection is mostly the line (weight on our own
margin: 0.09 college, 0.00 NFL).

**Bets the simulator priced as profitable LOST money** on 900 past games per league (NFL moneylines -8% per $1,
NFL spreads -3%, college spreads -5%), and it overrates big underdogs. "BET" labels were removed for this reason.
"pick" only means the side our ratings prefer. Don't bring value labels back without a passing backtest.

Not modeled: injuries, quarterback changes, weather, rest, motivation, opt-outs. Those are the next things to
test. Grading the log in `data/bet_log/` is not built yet.

### 2027-01-01 (cont'd) - tried to beat the line: only an NFL wind rule held up

Practice seasons were 2010-22 (NFL) and 2014-22 (college); 2023-26 was held back as a final exam. Tried 210
versions: six rating types, how fast old games fade, last season's results, quarterback changes, rest, weather,
ridge and boosted trees. One per market was chosen in practice, then graded once on its strongest picks:

- NFL totals with weather: 54% in practice, 49.2% in the exam. Failed.
- College spreads 51.6%, college totals 50.0%. Failed.
- NFL spreads (boosted trees): 55.6% (89-71), but only 51% in practice and the range is 48-63%. Most likely
  luck. Not shipped; track it on new games before believing it.
- **NFL unders with 10+ mph recorded wind, outdoors: 458-354 (56.4%) in practice, 98-79 (55.4%) in the exam.**
  Shipped as the "wind rule". The exam's own range is 48-62.5%, so it is promising, not certain.

The wind rule was tested on wind RECORDED at the game, but is used with a National Weather Service FORECAST.
Whether the two agree is unchecked (Open-Meteo's free daily limit was used up). Check that next.

**2023-26 is now used up as an exam.** Don't tune against it again; judge new ideas on picks logged from here on.


### 2027-01-01 (cont'd) - college basketball and NHL models, and pick grading

- **Neither beats the line.** Basketball (settings chosen on 2019-23, graded on 2025-27): spreads 3,409-3,426
  (49.9%), and 376-402 where we disagreed by 5+ points; totals 1,023-1,053 (2026-27 only). NHL (learned on
  2021-24, graded on 2025-27, 1,585 games): moneylines we liked lost 0.7% per $1 in one version and 7.7% in
  another, totals lost 4.6%. So win chances are centered on the market and "pick" only means the side we prefer.
  2025-27 is used up as an exam: judge new ideas on picks logged from here on.
- **The learned numbers are constants in `cbb.py` and `nhl.py`.** The backtest code was a one-off and is not here.
- **MoneyPuck files are downloaded by hand** into `data/raw/moneypuck/`. Their site asks automated tools not to
  scrape without a license. Don't script it, don't work around it, and don't commit the files.
- **Don't pull thousands of ESPN game pages in a burst.** It started refusing us. One scoreboard call is fine.
- ESPN's 2021-24 NHL moneylines are regulation-only prices, so they can't be used to measure profit.
- **The Jan 1 basketball and NHL logs were written that night, after the games,** by rerunning the model on the
  prices and stats saved before they started (`logged_at` is when those were saved). Day one: 22-10 on all picks.
- `main_leans.csv` is the hand-kept list of bets actually recommended, 6-1 on day one. It includes Iowa +10.5,
  which was left out of the scorecards given that day. Add new recommendations there before the game starts.
- Coaching changes, injuries and rain are not modeled. Check the news before recommending a side.
