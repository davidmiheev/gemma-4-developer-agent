# Reference bundles

Third-party submission bundles kept unchanged, as fixed points for paired comparisons in the
evaluation kernel. They are not our submissions and `gda pack` is not meant to be run on them.

| Directory | Source | Licence | Why it is here |
| --- | --- | --- | --- |
| `budget_fit/` | "Gemma 4 Agent: Budget-Fit Single Agent" by verracodeguacas, as embedded in the notebook [Gemma 4 Agent: Run Your Agent Locally](https://www.kaggle.com/code/zbigniewkirchner/gemma-4-agent-run-your-agent-locally) (version 4) | Apache-2.0 | Publicly known configuration behind many 0.22-0.24 leaderboard scores |

`budget_fit` uses an 8 minute cap with 28 tool calls, so its worst case is over the 12 hour run
limit; it relies on tasks ending early.
