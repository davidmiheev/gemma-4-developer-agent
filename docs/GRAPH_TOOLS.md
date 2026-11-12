# Graph tools: what they are and how to get more out of them

## What we measured (30 dev tasks, `scripts/graph_probe.py`)

- A graph has about 2,000 nodes (functions, methods, classes with their source text) and only
  `calls` edges. Embeddings are 256-dimensional, one per node.
- All three tools take symbol names (`Class.method`, `function_name`, suffixes are resolved).
  None takes free text. An unknown name returns an empty result with status ok.
- 10 of 30 issues contain no code-like identifier at all.
- With identifiers taken from the issue, `search_similar_code` returns a node from a
  reference-patch file in 13 of 30 tasks, `get_code_neighbors` in 8, a plain name match in 8.
- One `search_similar_code` result costs about 3,000 characters; the budget is 5,000 per call,
  split across the returned snippets.
- Budget-Fit declares all three and the model never called one in 38 runs.

The built-in tools cannot be changed. Everything below is about how they are called, or about
our own scripts next to them.

## Ideas, in the order I would test them

1. **Sibling lookup after localisation** (in `submissions/v4_graph`, on the leaderboard run of
   2026-11-12). One `search_similar_code` call with `k=3` on the function about to be edited.
   Targets fixes of the kind "do what the neighbouring function already does". Measure: how
   often the call is made, how often the result is non-empty, and the wrong-fix count against
   the same prompt without the tool.
2. **Caller check before submitting.** `get_code_neighbors` on the edited function lists its
   callers and callees. Use: after a signature or return-value change, look at each caller
   once. Targets the multi-file tasks where the agent's patch is a fraction of the reference
   (4 lines against 29, 3 against 31). Cost: one call; the result is a list of names, cheap.
3. **Test discovery through the graph.** Test functions are nodes too (`tests.test_x.test_y`).
   `get_code_neighbors` on the edited function with callers that start with `tests.` names the
   existing tests that exercise it, which is the right file for the check step. Today the agent
   greps for this and often runs an unrelated test file.
4. **Make an empty result informative.** Because a wrong name returns "ok" with nothing, the
   prompt has to say what an empty result means and what to do next (retry once with the bare
   function name, then fall back to grep). Without this the model reads silence as "no
   siblings".
5. **Smaller results.** `k=3` instead of the default 10 keeps each snippet at about 1,600
   characters instead of 500, which is enough to see how a sibling handles a case.
6. **Free-text entry point as our own skill.** The gap in the built-ins is the first hop: from
   issue prose to a symbol. `skills/locate` (BM25 over function sources) does that hop; its
   output is exactly the symbol names the graph tools need. Offline it ranks a reference file
   first in 16 of 30 tasks and in the top 5 in 22. In the one agent run so far the skill arm
   did worst (0 of 7), so this needs a repeat before it is combined with anything.
7. **Precomputed hints instead of tools.** We cannot ship per-task data (the hidden
   repositories are unknown), so nothing can be precomputed. Listed only to close the question.
8. **A sub-agent that owns the graph.** An analyzer agent with only the three graph tools and
   `read_file`, called once with the issue, returning five lines: file, function, siblings,
   callers, tests. Keeps 3,000-character results out of the main context. Costs extra model
   time on the same server, so it is last.

## What would make me drop them

If the leaderboard run and the next local comparison show the sibling call is skipped, empty,
or does not move the wrong-fix count, the graph tools go back to undeclared and the effort
moves to the locate script and to training.
