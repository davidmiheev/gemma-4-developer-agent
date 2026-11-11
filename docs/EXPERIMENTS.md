# Experiment log

One row per leaderboard submission and one per local evaluation run. Paste the `zip_sha256`
and `git_commit` from `dist/<name>/manifest.json` so every score can be traced to exact files.

GPU quota: 30 h/week, L4x4 billed at 2x, so 15 L4x4-hours per week. Resets Saturdays 00:00 UTC.

## Leaderboard submissions

| Date (UTC) | Submission dir | Git commit | Zip sha256 (first 12) | Model / adapter | Cap (min) / calls | Runtime (h) | Public score | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-10 23:46 | `baseline_31b` | `dc6b101` | `466baebd9f10` | 31B / none | 4.5 / 40 | under 12 (queue + run; exact runtime not exposed) | 0.15 | Kaggle ref 58217293. First submission; ran and scored without a pre-check. About 9 of ~58 public tasks |

## Local evaluations

| Date | Submission dir | Git commit | Task split | Resolved | Non-empty patch | Gold-file hit | Median min/task | Timeouts | L4x4-hours | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | | | | |

## Decisions

Record what was adopted or dropped, with the paired comparison that justified it.
