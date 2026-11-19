"""Lightweight persistent Knowledge Graph (adjacency-list) for PDF documents."""

from __future__ import annotations

import hashlib
import re
from typing import Literal

from pydantic import BaseModel, Field

NodeType = Literal[
    "concept",
    "algorithm",
    "method",
    "definition",
    "equation",
    "code_example",
    "application",
    "exercise",
    "section",
]

RelType = Literal[
    "PREREQUISITE_OF",
    "PART_OF",
    "EXPLAINS",
    "IMPLEMENTS",
    "USES",
    "EXAMPLE_OF",
    "COMPARED_WITH",
    "APPLIED_TO",
]

_NORM_RE = re.compile(r"\s+")
_DEF_RE = re.compile(r"\b([A-Z][a-zA-Z0-9 _-]{2,35})\s+(?:is defined as|refers to|is a|means)\b")
_ALGO_RE = re.compile(r"\b([A-Z][a-zA-Z0-9_-]{2,25}\s+(?:Algorithm|Sort|Search|Regression|Clustering|PCA|Descent|Tree|Forest|Network))\b")
_CMP_RE = re.compile(r"\b([A-Z][a-zA-Z0-9_-]{2,24})\s+(?:vs\.?|versus|compared to|unlike)\s+([A-Z][a-zA-Z0-9_-]{2,24})\b")
_EQ_RE = re.compile(r"(?m)^[ \t]*([a-zA-Z_][a-zA-Z0-9_]*\s*=\s*[^=\n]{3,50})$")


class GraphEdge(BaseModel):
    type: RelType
    target: str
    evidence_chunk_id: str | None = None
    inferred: bool = False


class GraphNode(BaseModel):
    id: str
    type: NodeType
    name: str
    description: str = ""
    source: dict = Field(default_factory=dict)
    difficulty: Literal["beginner", "intermediate", "advanced"] = "intermediate"
    relationships: list[GraphEdge] = Field(default_factory=list)


class KnowledgeGraph(BaseModel):
    document_id: str
    document_hash: str
    nodes: dict[str, GraphNode] = Field(default_factory=dict)
    name_index: dict[str, str] = Field(default_factory=dict)

    @staticmethod
    def normalize_name(name: str) -> str:
        return _NORM_RE.sub(" ", name.strip().lower())

    def upsert_node(
        self,
        *,
        node_type: NodeType,
        name: str,
        description: str = "",
        document_id: str,
        chapter: int | str = 1,
        pages: list[int] | None = None,
        chunk_ids: list[str] | None = None,
        difficulty: Literal["beginner", "intermediate", "advanced"] = "intermediate",
    ) -> GraphNode:
        norm = self.normalize_name(name)
        if norm in self.name_index:
            existing = self.nodes[self.name_index[norm]]
            src = existing.source
            merged_pages = sorted(set(src.get("pages", [])) | set(pages or []))
            merged_chunks = list(dict.fromkeys([*src.get("chunk_ids", []), *(chunk_ids or [])]))
            src["pages"] = merged_pages
            src["chunk_ids"] = merged_chunks
            if description and len(description) > len(existing.description):
                existing.description = description
            return existing

        nid = f"{node_type}_{hashlib.sha1(norm.encode('utf-8')).hexdigest()[:8]}"
        node = GraphNode(
            id=nid,
            type=node_type,
            name=name.strip(),
            description=description.strip(),
            source={
                "document_id": document_id,
                "chapter": chapter,
                "pages": sorted(set(pages or [])),
                "chunk_ids": list(dict.fromkeys(chunk_ids or [])),
            },
            difficulty=difficulty,
        )
        self.nodes[nid] = node
        self.name_index[norm] = nid
        return node

    def add_edge(
        self,
        source_id: str,
        rel_type: RelType,
        target_id: str,
        *,
        evidence_chunk_id: str | None = None,
        inferred: bool = False,
    ):
        if source_id not in self.nodes or target_id not in self.nodes or source_id == target_id:
            return
        src_node = self.nodes[source_id]
        for edge in src_node.relationships:
            if edge.type == rel_type and edge.target == target_id:
                return
        src_node.relationships.append(
            GraphEdge(
                type=rel_type,
                target=target_id,
                evidence_chunk_id=evidence_chunk_id,
                inferred=inferred,
            )
        )

    def neighbors(self, node_id: str, rel_type: RelType | None = None) -> list[tuple[GraphEdge, GraphNode]]:
        node = self.nodes.get(node_id)
        if not node:
            return []
        out = []
        for edge in node.relationships:
            if rel_type and edge.type != rel_type:
                continue
            target = self.nodes.get(edge.target)
            if target:
                out.append((edge, target))
        return out

    def query_concepts(self, query_terms: list[str], limit: int = 8) -> list[GraphNode]:
        q_lower = [t.strip().lower() for t in query_terms if t.strip()]
        scored: list[tuple[int, GraphNode]] = []
        for node in self.nodes.values():
            text = f"{node.name} {node.description}".lower()
            score = sum(2 if t in node.name.lower() else (1 if t in text else 0) for t in q_lower)
            if score > 0 or not q_lower:
                scored.append((score, node))
        scored.sort(key=lambda pair: (-pair[0], pair[1].id))
        return [n for _, n in scored[:limit]]

    def summary(self) -> dict:
        edges = sum(len(n.relationships) for n in self.nodes.values())
        return {
            "status": "complete" if self.nodes else "empty",
            "nodes": len(self.nodes),
            "edges": edges,
        }


def build_knowledge_graph(manifest: dict, chunks: list[dict]) -> KnowledgeGraph:
    """Construct a KnowledgeGraph incrementally from manifest sections and chunks."""
    doc_id = manifest["id"]
    doc_hash = manifest["hash"]
    kg = KnowledgeGraph(document_id=doc_id, document_hash=doc_hash)

    # 1. Section / chapter nodes
    section_nodes: dict[str, GraphNode] = {}
    for idx, sec in enumerate(manifest.get("sections", []), start=1):
        heading = sec["heading"]
        pages = list(range(sec.get("page_start", 1), sec.get("page_end", 1) + 1))
        snode = kg.upsert_node(
            node_type="section",
            name=heading,
            description=f"Document section covering pages {sec.get('page_start')}-{sec.get('page_end')}",
            document_id=doc_id,
            chapter=idx,
            pages=pages,
        )
        section_nodes[heading] = snode

    # 2. Concept inventory nodes
    for term in manifest.get("concepts", [])[:35]:
        kg.upsert_node(
            node_type="concept",
            name=term,
            document_id=doc_id,
            chapter=1,
        )

    # 3. Incremental chunk-level extraction (algorithms, definitions, code, equations, comparisons)
    prev_concept_id: str | None = None
    for chunk in chunks:
        cid = chunk["chunk_id"]
        pages = list(range(chunk.get("page_start", 1), chunk.get("page_end", 1) + 1))
        sec_name = chunk.get("section", "Front Matter")
        sec_node = section_nodes.get(sec_name)
        text = chunk.get("text", "")

        for match in _ALGO_RE.findall(text)[:3]:
            anode = kg.upsert_node(
                node_type="algorithm",
                name=match,
                document_id=doc_id,
                chapter=sec_name,
                pages=pages,
                chunk_ids=[cid],
                difficulty="intermediate",
            )
            if sec_node:
                kg.add_edge(anode.id, "PART_OF", sec_node.id, evidence_chunk_id=cid)

        for match in _DEF_RE.findall(text)[:3]:
            dnode = kg.upsert_node(
                node_type="definition",
                name=match,
                document_id=doc_id,
                chapter=sec_name,
                pages=pages,
                chunk_ids=[cid],
                difficulty="beginner",
            )
            if sec_node:
                kg.add_edge(dnode.id, "PART_OF", sec_node.id, evidence_chunk_id=cid)

        if chunk.get("has_code"):
            cnode = kg.upsert_node(
                node_type="code_example",
                name=f"Code in {sec_name} ({cid})",
                description=text[:140],
                document_id=doc_id,
                chapter=sec_name,
                pages=pages,
                chunk_ids=[cid],
                difficulty="intermediate",
            )
            if sec_node:
                kg.add_edge(cnode.id, "PART_OF", sec_node.id, evidence_chunk_id=cid)

        if chunk.get("has_math"):
            eqs = _EQ_RE.findall(text)
            if eqs:
                enode = kg.upsert_node(
                    node_type="equation",
                    name=eqs[0][:50],
                    description=f"Equation from {sec_name}",
                    document_id=doc_id,
                    chapter=sec_name,
                    pages=pages,
                    chunk_ids=[cid],
                    difficulty="advanced",
                )
                if sec_node:
                    kg.add_edge(enode.id, "PART_OF", sec_node.id, evidence_chunk_id=cid)

        for a_name, b_name in _CMP_RE.findall(text)[:2]:
            na = kg.upsert_node(node_type="concept", name=a_name, document_id=doc_id, chapter=sec_name, pages=pages, chunk_ids=[cid])
            nb = kg.upsert_node(node_type="concept", name=b_name, document_id=doc_id, chapter=sec_name, pages=pages, chunk_ids=[cid])
            kg.add_edge(na.id, "COMPARED_WITH", nb.id, evidence_chunk_id=cid)

        # Link concepts mentioned in this chunk to the section & mark sequential prerequisite (inferred)
        for node in list(kg.nodes.values()):
            if node.type == "concept" and node.name.lower() in text.lower():
                kg.upsert_node(
                    node_type="concept",
                    name=node.name,
                    document_id=doc_id,
                    chapter=sec_name,
                    pages=pages,
                    chunk_ids=[cid],
                )
                if sec_node:
                    kg.add_edge(node.id, "PART_OF", sec_node.id, evidence_chunk_id=cid)
                if prev_concept_id and prev_concept_id != node.id:
                    kg.add_edge(prev_concept_id, "PREREQUISITE_OF", node.id, inferred=True)
                prev_concept_id = node.id

    return kg
