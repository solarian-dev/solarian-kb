"""A knowledge base of markdown files, searched as one of the agent's function tools.

Each file in ``conf/kb.yaml`` is split at its headings, and each heading's text
is one entry, titled by the headings above it ("Envíos > Costos"). A FAQ is a
file of ``## Question`` headings, each followed by its answer; any other
document works the same way, a section at a time.

Search is lexical: BM25 over words and their letter trigrams, with accents
and the letters Spanish speech recognition confuses folded together, so a
misheard "embío" still finds "envío". The index is built in :meth:`start` and
a search takes microseconds, so a large FAQ costs the planner nothing to
consult.
"""

from __future__ import annotations

import glob
import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict
from solarian.core.ai.agent.function_tools import FunctionToolSource
from solarian.core.ai.agent.model import ToolDef
from solarian.core.conf_paths import conf_dir, project_dir, project_path
from solarian.utils.configs import load_config_yaml


class KbConfig(BaseModel):
    """``conf/kb.yaml``: the documents the agent looks things up in."""

    model_config = ConfigDict(extra="forbid")

    #: Globs of markdown files, relative to the project (``knowledge/*.md``).
    documents: list[str]
    #: Name of the tool the agent calls; two bases in one project need two.
    tool_name: str = "search_knowledge"
    #: What the documents cover, for the tool's description ("the store's
    #: opening hours, payment methods and services"). Tells the planner when to call it.
    about: str = "the knowledge base"
    #: Entries one search returns, best first.
    top_k: int = 3
    #: Characters of an entry's text returned; the rest is cut.
    max_chars: int = 1500
    #: Share of the letter trigrams of an entry's own heading a sentence must
    #: contain for :meth:`KnowledgeBase.mentioned` to return it.
    mention_coverage: float = 0.5


# Applied in order, after accents are removed. Spanish speech recognition
# swaps b/v, s/z/c and ll/y and drops h; queries and documents fold alike.
FOLDS: tuple[tuple[str, str], ...] = (
    ("h", ""), ("v", "b"), ("z", "s"), ("ce", "se"), ("ci", "si"), ("ll", "y"),
)

#: Words that carry no meaning of their own in a question, before folding.
STOPWORDS_RAW = """
a al algo algun alguna como con cual cuales cuando cuanto cuanta cuantos cuantas de del donde el ella
en es esta estan estas este esto hay la las le les lo los me mi mis no o para pero por puedo puede que
queda quedan se si sin son su sus te tenes tienen tiene ti tu un una unos unas usted ustedes y ya yo
vos hola che
an and are at be can do does for how i in is it me my of on or the to what when where which who
with you your
"""

GRAM_WEIGHT = 0.3
#: An entry sharing no whole word with the query is found only when it holds
#: this share of the query's trigrams: a misspelling, not a few letters in common.
MIN_GRAM_SHARE = 0.5
TITLE_WEIGHT = 2
K1 = 1.2
B = 0.75

HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    for a, b in FOLDS:
        text = text.replace(a, b)
    return text


STOPWORDS = frozenset(fold(word) for word in STOPWORDS_RAW.split())


def words(text: str) -> list[str]:
    """The content words of ``text``, folded, plurals reduced to the singular's spelling."""
    found = []
    for word in re.findall(r"[a-z0-9]+", fold(text)):
        if word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s"):
            word = word[:-1]
        found.append(word)
    return found


def grams(word_list: list[str]) -> list[str]:
    found = []
    for word in word_list:
        padded = f" {word} "
        found.extend(padded[i:i + 3] for i in range(len(padded) - 2))
    return found


@dataclass
class Entry:
    """One heading of one document and the text under it."""

    #: The entry's own heading: the question, in a FAQ.
    heading: str
    #: The headings above it and its own, joined by " > ".
    title: str
    text: str
    #: The file, relative to the project when it is inside it.
    source: str
    words: Counter = field(default_factory=Counter)
    grams: Counter = field(default_factory=Counter)
    heading_grams: frozenset = frozenset()

    def as_dict(self, max_chars: int) -> dict[str, str]:
        text = self.text if len(self.text) <= max_chars else self.text[:max_chars] + " [...]"
        return {"title": self.title, "text": text, "source": self.source}


def split_markdown(text: str, source: str, default_title: str) -> list[Entry]:
    """``text`` as one entry per heading; text before the first heading is titled ``default_title``.

    A heading with no text of its own before the next one (a chapter heading
    above its sections) is not an entry, but titles the sections below it.
    HTML comments are notes for whoever edits the file, so they are dropped.
    """
    text = COMMENT.sub("", text)
    entries: list[Entry] = []
    path: list[tuple[int, str]] = []
    body: list[str] = []
    in_fence = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            heading = path[-1][1] if path else default_title
            title = " > ".join(h for _, h in path) or default_title
            entries.append(Entry(heading, title, content, source))
        body.clear()

    for line in text.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else HEADING.match(line)
        if match is None:
            body.append(line)
            continue
        flush()
        level = len(match.group(1))
        while path and path[-1][0] >= level:
            path.pop()
        path.append((level, match.group(2)))
    flush()
    return entries


class Bm25:
    """BM25 over one bag of terms per entry."""

    def __init__(self, bags: list[Counter]):
        self.bags = bags
        self.lengths = [sum(bag.values()) for bag in bags]
        self.average = (sum(self.lengths) / len(bags)) if bags else 0.0
        frequency = Counter(term for bag in bags for term in bag)
        n = len(bags)
        self.idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in frequency.items()}

    def scores(self, query: list[str]) -> list[float]:
        terms = [term for term in set(query) if term in self.idf]
        out = []
        for bag, length in zip(self.bags, self.lengths):
            norm = K1 * (1 - B + B * length / self.average) if self.average else K1
            out.append(sum(self.idf[t] * bag[t] * (K1 + 1) / (bag[t] + norm) for t in terms if t in bag))
        return out


class KnowledgeBase(FunctionToolSource):
    """The markdown documents of ``conf/<config>``, searched by the agent."""

    def __init__(self, config: str = "kb.yaml"):
        self.config = config
        self.cfg: KbConfig | None = None
        self.entries: list[Entry] = []
        self._words = Bm25([])
        self._grams = Bm25([])

    def start(self) -> None:
        path = conf_dir() / self.config
        cfg = load_config_yaml(str(path), KbConfig)
        entries = []
        for pattern in cfg.documents:
            files = sorted(glob.glob(str(project_path(pattern)), recursive=True))
            if not files:
                raise FileNotFoundError(f"{path}: no document matches {pattern!r}")
            for name in files:
                file = Path(name)
                entries.extend(split_markdown(file.read_text(encoding="utf-8"), relative(file), file.stem))
        for entry in entries:
            title_words = words(entry.title)
            body_words = words(entry.text)
            entry.words = Counter(title_words * TITLE_WEIGHT + body_words)
            entry.grams = Counter(grams(title_words) * TITLE_WEIGHT + grams(body_words))
            entry.heading_grams = frozenset(grams(words(entry.heading)))
        self._words = Bm25([entry.words for entry in entries])
        self._grams = Bm25([entry.grams for entry in entries])
        self.cfg = cfg
        self.entries = entries

    def list_tools(self) -> list[ToolDef]:
        cfg = self.cfg
        return [ToolDef(
            cfg.tool_name,
            f"Search {cfg.about}. Returns up to {cfg.top_k} entries, best match first, each with its title"
            " (the headings above it), its text and the file it is in. Answer only from what comes back: an"
            " empty list means the documents do not say, so say you do not know rather than guess.",
            {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": 'What to look up, in a few words: "horario del domingo", "devolver un producto".',
                    },
                },
                "required": ["query"],
            },
        )]

    def call(self, name: str, arguments: dict[str, Any], timeout_s: float) -> str:
        found = self.search(str(arguments.get("query") or ""))
        return json.dumps([entry.as_dict(self.cfg.max_chars) for entry in found], ensure_ascii=False)

    def search(self, query: str, limit: int | None = None) -> list[Entry]:
        """The entries ``query`` finds, best first; none before :meth:`start`."""
        if not self.entries:
            return []
        limit = self.cfg.top_k if limit is None else limit
        query_words = words(query)
        query_grams = set(grams(query_words))
        word_scores = self._words.scores(query_words)
        gram_scores = self._grams.scores(list(query_grams))
        ranked = []
        for i, (word_score, gram_score) in enumerate(zip(word_scores, gram_scores)):
            shared = len(query_grams & self.entries[i].grams.keys())
            if word_score > 0 or (query_grams and shared >= MIN_GRAM_SHARE * len(query_grams)):
                ranked.append((word_score + GRAM_WEIGHT * gram_score, i))
        ranked.sort(reverse=True)
        return [self.entries[i] for _, i in ranked[:limit]]

    def mentioned(self, text: str, limit: int = 2) -> list[dict[str, str]]:
        """The entries a whole sentence asks about, best first, as the tool returns them.

        Takes what a person said, greetings and all, and keeps the search's
        results whose own heading the sentence mostly contains: "¿hasta qué
        hora abren hoy?" asks about "¿A qué hora abren?", "¿tienen yerba?"
        about none.
        """
        if not self.entries:
            return []
        heard = set(grams(words(text)))
        coverage = self.cfg.mention_coverage
        return [
            entry.as_dict(self.cfg.max_chars)
            for entry in self.search(text, limit=self.cfg.top_k)
            if entry.heading_grams and len(entry.heading_grams & heard) >= coverage * len(entry.heading_grams)
        ][:limit]


def relative(file: Path) -> str:
    try:
        return file.resolve().relative_to(project_dir().resolve()).as_posix()
    except ValueError:
        return str(file)
