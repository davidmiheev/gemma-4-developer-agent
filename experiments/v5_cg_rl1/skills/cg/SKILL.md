---
name: cg
description: Code-graph questions about the repository in /workspace. Ranks functions for words from the issue, shows a function with its callers, callees and tests, lists who a change can break, finds same-named methods in related classes.
---

# cg

Call run_skill_script with skill_name cg, file_path scripts/cg.py and args as a list holding one string: the command followed by its words.

- ["locate word word ..."] ranks functions and classes for 5 to 15 words from the issue: identifiers, parameter names, error words. Start here.
- ["show NAME"] prints the source of a function or class with line numbers, then what uses it, what it uses and its tests. NAME is a function name, Class.method, or path.py:LINE.
- ["callers NAME"] lists what uses NAME, two levels up.
- ["siblings NAME"] prints same-named methods in related classes, or look-alike functions.
- ["outline path/to/file.py"] prints a file as signatures only.

Write only plain words in args: letters, digits, dots, underscores, slashes and colons. Never a square bracket or a quote character. An unknown NAME prints the closest names instead of an error.
