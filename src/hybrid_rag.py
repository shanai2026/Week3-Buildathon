import os
import json
import re
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import networkx as nx
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

load_dotenv()

logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
FAISS_DIR = DATA_DIR / "faiss_index"
KG_PATH = DATA_DIR / "knowledge_graph.json"

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"


class HybridRAGPipeline:
    """Combines FAISS dense vector retrieval with NetworkX Knowledge Graph traversal."""

    def __init__(self, faiss_dir: Path = FAISS_DIR, kg_path: Path = KG_PATH):
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found. Please set it in your .env file.")

        self.faiss_dir = faiss_dir
        self.kg_path = kg_path

        self.embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=self.api_key)
        self.llm = ChatOpenAI(model=LLM_MODEL, temperature=0.1, api_key=self.api_key)

        self.vectorstore: Optional[FAISS] = None
        self.graph: Optional[nx.MultiDiGraph] = None
        self.load_stores()

    def load_stores(self) -> None:
        """Load persisted FAISS index and NetworkX Knowledge Graph from disk."""
        if (self.faiss_dir / "index.faiss").exists():
            self.vectorstore = FAISS.load_local(
                str(self.faiss_dir),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            logger.info("Loaded FAISS index successfully.")
        else:
            logger.warning(f"FAISS index not found at {self.faiss_dir}")

        if self.kg_path.exists():
            data = json.loads(self.kg_path.read_text(encoding="utf-8"))
            self.graph = nx.node_link_graph(data)
            logger.info(
                f"Loaded Knowledge Graph: {self.graph.number_of_nodes()} nodes, "
                f"{self.graph.number_of_edges()} edges"
            )
        else:
            logger.warning(f"Knowledge Graph not found at {self.kg_path}")

    def get_stats(self) -> Dict[str, int]:
        """Return index and graph statistics for UI status display."""
        faiss_count = self.vectorstore.index.ntotal if self.vectorstore else 0
        kg_nodes = self.graph.number_of_nodes() if self.graph else 0
        kg_edges = self.graph.number_of_edges() if self.graph else 0
        return {
            "faiss_vectors": faiss_count,
            "kg_nodes": kg_nodes,
            "kg_edges": kg_edges,
        }

    def retrieve_vector_context(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """Retrieve top-k chunks from FAISS with similarity scores."""
        if not self.vectorstore:
            return []

        results = self.vectorstore.similarity_search_with_score(query, k=top_k)
        chunks = []
        for doc, score in results:
            chunks.append(
                {
                    "chunk_id": doc.metadata.get("chunk_id", -1),
                    "score": round(float(score), 4),
                    "content": doc.page_content,
                }
            )
        return chunks

    def retrieve_kg_triples(self, query: str, max_triples: int = 20) -> List[str]:
        """Match query keywords against graph nodes and extract 1-hop & 2-hop triples."""
        if not self.graph or self.graph.number_of_nodes() == 0:
            return []

        # Tokenize query into meaningful lowercase keywords (skip short stop words)
        stop_words = {
            "what", "is", "are", "the", "for", "of", "in", "to", "and", "or",
            "who", "which", "how", "can", "i", "under", "about", "me", "give", "tell",
        }
        tokens = [
            tok for tok in re.findall(r"[a-zA-Z0-9]+", query.lower())
            if len(tok) > 2 and tok not in stop_words
        ]

        if not tokens:
            return []

        # Score nodes by token overlap
        matched_nodes: List[Tuple[str, int]] = []
        for node in self.graph.nodes():
            node_lower = str(node).lower()
            score = sum(1 for tok in tokens if tok in node_lower)
            if score > 0:
                matched_nodes.append((node, score))

        matched_nodes.sort(key=lambda x: x[1], reverse=True)
        seed_nodes = [n for n, _ in matched_nodes[:6]]

        triples: List[str] = []
        seen = set()

        for seed in seed_nodes:
            # Outgoing edges (1-hop)
            for u, v, data in self.graph.out_edges(seed, data=True):
                rel = data.get("relation", "RELATED_TO")
                ev = data.get("evidence", "")
                triple = f"({u}) --[{rel}]--> ({v})" + (f" [Details: {ev}]" if ev else "")
                if triple not in seen:
                    seen.add(triple)
                    triples.append(triple)

            # Incoming edges (1-hop)
            for u, v, data in self.graph.in_edges(seed, data=True):
                rel = data.get("relation", "RELATED_TO")
                ev = data.get("evidence", "")
                triple = f"({u}) --[{rel}]--> ({v})" + (f" [Details: {ev}]" if ev else "")
                if triple not in seen:
                    seen.add(triple)
                    triples.append(triple)

            if len(triples) >= max_triples:
                break

        return triples[:max_triples]

    def generate_answer(
        self,
        query: str,
        use_vector: bool = True,
        use_kg: bool = True,
        top_k: int = 4,
    ) -> Dict[str, Any]:
        """Run Hybrid RAG retrieval and synthesize a strictly grounded answer."""
        if not query or not query.strip():
            return {
                "answer": "Please enter a valid question about Tamil Nadu agricultural schemes.",
                "vector_chunks": [],
                "kg_triples": [],
            }

        vector_chunks = self.retrieve_vector_context(query, top_k=top_k) if use_vector else []
        kg_triples = self.retrieve_kg_triples(query) if use_kg else []

        if not vector_chunks and not kg_triples:
            return {
                "answer": (
                    "No context was retrieved. Please ensure at least one retrieval mode "
                    "(FAISS Vector Search or Knowledge Graph) is enabled and the index is built."
                ),
                "vector_chunks": [],
                "kg_triples": [],
            }

        vector_context = "\n\n---\n\n".join(
            [f"[Chunk #{c['chunk_id']} | L2 Distance: {c['score']}]\n{c['content']}" for c in vector_chunks]
        ) or "None (Vector retrieval disabled or no matches)."

        kg_context = "\n".join([f"- {t}" for t in kg_triples]) or (
            "None (Knowledge Graph enrichment disabled or no matching entities)."
        )

        system_prompt = (
            "You are a precise, helpful AI assistant specializing in **Tamil Nadu Agricultural Schemes** "
            "sourced from the official TNAU Agritech Portal.\n\n"
            "STRICT GROUNDING RULES:\n"
            "1. Answer ONLY using the provided Vector Context and Knowledge Graph Facts below.\n"
            "2. Quote exact subsidy amounts (Rs. per kg / per ha / per demonstration), eligibility criteria, "
            "excluded/applicable districts, and exact contact officials (e.g., Assistant Agricultural Officer, "
            "Joint Director of Agriculture) whenever present in the context.\n"
            "3. Do NOT invent, extrapolate, or use outside knowledge.\n"
            "4. If the answer is not present in the provided context, state clearly: "
            "'I could not find this specific information in the scraped TNAU schemes document.'\n"
            "5. Present answers cleanly using bullet points or concise tables where helpful."
        )

        user_prompt = (
            f"### User Question:\n{query}\n\n"
            f"### Retrieved Document Chunks (FAISS Vector Search):\n{vector_context}\n\n"
            f"### Retrieved Knowledge Graph Facts (Entity-Relationship Triples):\n{kg_context}\n\n"
            "Provide a clear, accurate, well-structured answer based strictly on the context above."
        )

        response = self.llm.invoke(
            [
                ("system", system_prompt),
                ("human", user_prompt),
            ]
        )

        return {
            "answer": response.content,
            "vector_chunks": vector_chunks,
            "kg_triples": kg_triples,
        }