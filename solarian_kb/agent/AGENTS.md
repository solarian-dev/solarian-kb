### solarian-kb

- Provides: `KnowledgeBase`, a source of function tools for the agentic controller: `search_knowledge(query)` over the markdown files in `conf/kb.yaml`, answered in the planner's turn. A new FAQ or document is one more markdown file, not new code.
- Import: `from solarian_kb import KnowledgeBase`, then `knowledge = KnowledgeBase(config="kb.yaml")` and `function_tools = [knowledge]` on the controller, next to `tools`.
- Config: `conf/kb.yaml` holds `documents:` (globs relative to the project, `knowledge/*.md`), `tool_name`, `about` (what the documents cover; the planner reads it to know when to search), `top_k`, `max_chars` and `mention_coverage`.
- Write documents as markdown headings: each heading's text is one entry, titled by the headings above it. In a FAQ, make each question a `##` heading with its answer below; one fact per heading searches better than a long page.
- For a fast answer, call `knowledge.mentioned(sentence)` and attach what it returns to the message sent to the agent, so the planner answers without a tool call. The index is built when the agent starts: before that, and after editing a file until the next start, it returns stale or no entries.
- Search is lexical (BM25, accents and common speech-recognition misspellings folded). It finds the documents' own words; tell the planner to search again with other words before saying it does not know.
