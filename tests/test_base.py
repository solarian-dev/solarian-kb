import json

import pytest

from solarian_kb import KnowledgeBase, split_markdown

FAQS = """\
# Preguntas frecuentes

## ¿A qué hora abren?
Todos los días de 8 a 22.

## ¿Qué medios de pago aceptan?
Efectivo, débito, crédito y Club Card.

## ¿Hacen envíos a domicilio?
Sí, con compras en la web desde 1.500 pesos.
"""

POLICIES = """\
Lo que vale para todas las sucursales.

# Devoluciones

## Plazos
Tenés 30 días para devolver un producto con su ticket.

```
# esto no es un título
```
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    conf = tmp_path / "conf"
    conf.mkdir()
    (tmp_path / "knowledge").mkdir()
    (tmp_path / "knowledge" / "faqs.md").write_text(FAQS)
    (tmp_path / "knowledge" / "policies.md").write_text(POLICIES)
    (conf / "kb.yaml").write_text("documents: [knowledge/*.md]\nabout: the store's FAQ\n")
    monkeypatch.setenv("SOLARIAN_CONF_PATH", str(conf))
    monkeypatch.setenv("SOLARIAN_PROJECT_PATH", str(tmp_path))
    return tmp_path


@pytest.fixture
def kb(project):
    kb = KnowledgeBase()
    kb.start()
    return kb


def titles(entries):
    return [entry["title"] if isinstance(entry, dict) else entry.title for entry in entries]


def test_a_faq_is_one_entry_per_question():
    entries = split_markdown(FAQS, "faqs.md", "faqs")

    assert titles(entries) == [
        "Preguntas frecuentes > ¿A qué hora abren?",
        "Preguntas frecuentes > ¿Qué medios de pago aceptan?",
        "Preguntas frecuentes > ¿Hacen envíos a domicilio?",
    ]
    assert entries[0].heading == "¿A qué hora abren?"
    assert entries[0].text == "Todos los días de 8 a 22."


def test_a_document_is_one_entry_per_section_and_code_is_not_a_heading():
    entries = split_markdown(POLICIES, "policies.md", "policies")

    assert titles(entries) == ["policies", "Devoluciones > Plazos"]
    assert "# esto no es un título" in entries[1].text


def test_comments_are_not_entries():
    entries = split_markdown("<!--\nHow to edit this file.\n-->\n\n## ¿Dónde pago?\nEn las cajas.\n", "f.md", "f")

    assert [(e.title, e.text) for e in entries] == [("¿Dónde pago?", "En las cajas.")]


def test_the_tool_is_named_and_described_from_the_config(kb):
    [tool] = kb.list_tools()

    assert tool.name == "search_knowledge"
    assert tool.description.startswith("Search the store's FAQ.")
    assert tool.parameters["required"] == ["query"]


def test_a_search_answers_with_the_best_entries_first(kb):
    found = json.loads(kb.call("search_knowledge", {"query": "medios de pago"}, timeout_s=1.0))

    assert found[0] == {
        "title": "Preguntas frecuentes > ¿Qué medios de pago aceptan?",
        "text": "Efectivo, débito, crédito y Club Card.",
        "source": "knowledge/faqs.md",
    }


def test_accents_plurals_and_misheard_letters_still_match(kb):
    assert titles(kb.search("embio a domisilio"))[0] == "Preguntas frecuentes > ¿Hacen envíos a domicilio?"
    assert titles(kb.search("devolución"))[0] == "Devoluciones > Plazos"


def test_nothing_in_common_finds_nothing(kb):
    assert kb.search("xilofón") == []
    assert kb.search("yerba canarias") == []


def test_a_sentence_mentions_the_question_it_asks(kb):
    assert titles(kb.mentioned("Che, ¿hasta qué hora abren hoy?")) == ["Preguntas frecuentes > ¿A qué hora abren?"]


def test_a_sentence_about_something_else_mentions_nothing(kb):
    assert kb.mentioned("¿Tienen yerba Canarias?") == []
    assert kb.mentioned("hola, ¿cómo andás?") == []


def test_nothing_is_found_before_start(project):
    kb = KnowledgeBase()

    assert kb.search("pago") == []
    assert kb.mentioned("¿a qué hora abren?") == []


def test_long_entries_are_cut(project):
    (project / "conf" / "kb.yaml").write_text("documents: [knowledge/*.md]\nmax_chars: 10\n")
    kb = KnowledgeBase()
    kb.start()

    [entry] = json.loads(kb.call("search_knowledge", {"query": "plazos devolver"}, timeout_s=1.0))[:1]
    assert entry["text"] == "Tenés 30 d [...]"


def test_a_glob_that_matches_nothing_fails_start(project):
    (project / "conf" / "kb.yaml").write_text("documents: [knowledge/*.md, missing/*.md]\n")

    with pytest.raises(FileNotFoundError, match="missing/"):
        KnowledgeBase().start()


def test_edited_documents_are_read_again_on_start(project, kb):
    (project / "knowledge" / "faqs.md").write_text("## ¿Dónde está el baño?\nAl fondo, a la derecha.\n")
    kb.start()

    assert titles(kb.search("baño"))[0] == "¿Dónde está el baño?"
