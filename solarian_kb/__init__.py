"""
solarian-kb

A knowledge base for Solarian's agentic controller: FAQs and documents in
markdown, searched as a function tool and matched against what people say.
"""

from solarian_kb.base import Entry, KbConfig, KnowledgeBase, split_markdown

__version__ = "0.1.0"

__all__ = ["Entry", "KbConfig", "KnowledgeBase", "split_markdown"]
