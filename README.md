# solarian-kb

A knowledge base for Solarian's agentic controller. FAQs, store policies,
manuals: markdown files in the project, which the agent searches with one
function tool, answered in the planner's turn while skills keep moving the
robot.

## Installation

```bash
pip install -e .
solarian install kb      # from the project: seeds conf/kb.yaml
```

## Usage

```python
# controller.py
from solarian_kb import KnowledgeBase

class MyController(Controller):
    tools = {...}
    knowledge = KnowledgeBase(config="kb.yaml")
    function_tools = [knowledge]
```

```yaml
# conf/kb.yaml
documents: [knowledge/*.md]     # relative to the project
tool_name: search_knowledge
about: the store's opening hours, payment methods and services
top_k: 3
```

```markdown
<!-- knowledge/faqs.md -->
# Preguntas frecuentes

## ¿A qué hora abren?
Todos los días de 8 a 22.

## ¿Qué medios de pago aceptan?
Efectivo, débito, crédito y Club Card.
```

Each file is split at its headings, and each heading's text is one entry,
titled by the headings above it ("Envíos > Costos"). The agent calls
`search_knowledge(query)` and gets the best entries as JSON (`title`, `text`,
`source`), or `[]`.

### Skipping the tool call

A planner call costs seconds. `KnowledgeBase.mentioned(sentence)` returns,
with no model involved, the entries whose own heading a whole sentence mostly
contains. A controller can attach them to the message it sends the agent, so
the planner answers in its first call:

```python
entries = self.knowledge.mentioned(heard)
if entries:
    message += f"\n\n(The knowledge base, for this question: {json.dumps(entries, ensure_ascii=False)})"
self.agent.send_user_message(message)
```

The agent's harness builds the index when the agent starts, so `mentioned`
returns nothing before then, and picks up edited files on the next start.

### Search

BM25 over words and their letter trigrams, with accents, plurals and the
letters Spanish speech recognition confuses (b/v, s/z/c, ll/y, a silent h)
folded together. It runs in microseconds, so the size of the FAQ does not
matter; questions phrased far from the documents' words are what it misses.

## Development

```bash
pip install -e ".[dev]"
pytest
```
