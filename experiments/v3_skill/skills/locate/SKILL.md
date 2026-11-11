---
name: locate
description: Ranks the source files and functions of the repository in /workspace by relevance to keywords from the issue. Run it once at the start to find where to edit.
---

# locate

Run the script once, before any other search, with 5 to 15 keywords taken from the issue: identifiers, parameter names, error words, feature words.

run_skill_script with skill_name locate, file_path scripts/locate.py and args as a list of keywords, for example ["Prompt", "ask", "choices", "case_sensitive"].

The output lists the most relevant source files, and under each file the best matching functions and classes with their line numbers. Read the top function with read_file at that line. If the top results look unrelated, search with grep instead; do not run the script a second time.
