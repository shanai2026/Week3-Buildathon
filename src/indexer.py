import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any

import networkx as nx
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
MD_PATH = DATA_DIR / "tn_agri_schemes.md"
FAISS_DIR = DATA_DIR / "faiss_index"
KG_PATH = DATA_DIR / "knowledge_graph.json"

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"


# --- Pydantic schema for structured KG extraction ---
class Entity(BaseModel):
    name: str = Field(..., description="Normalized name of the entity")
    type: str = Field(
        ...,
        description="One of: Scheme, Component, Subsidy_or_Incentive, Eligibility_Rule, District_or_Region, Contact_Official",
    )


class Relationship(BaseModel):
    source: str = Field(..., description="Source entity name")
    relation: str = Field(
        ...,
        description="One of: HAS_COMPONENT, OFFERS_SUBSIDY, REQUIRES_ELIGIBILITY, APPLICABLE_IN, EXCLUDES_DISTRICT, CONTACT_OFFICER",
    )
    target: str = Field(..., description="Target entity name")
    evidence: str = Field(..., description="Short phrase/amount from text supporting this relation")


class GraphExtraction(BaseModel):
    entities: List[Entity] = Field(default_factory=list)
    relationships: List[Relationship] = Field(default_factory=list)


def load_and_chunk_markdown(md_path: Path = MD_PATH) -> List[Any]:
    """Load Markdown file and split preserving section headers and table context."""
    if not md_path.exists():
        raise FileNotFoundError(f"Markdown file not found at {md_path}. Run scraper.py first.")

    raw_text = md_path.read_text(encoding="utf-8")

    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on, strip_headers=False
    )
    md_docs = md_splitter.split_text(raw_text)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n|", "\n", " "],
    )
    chunks = text_splitter.split_documents(md_docs)

    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx
        chunk.metadata["source"] = str(md_path)

    logger.info(f"Created {len(chunks)} chunks from {md_path}")
    return chunks


def build_faiss_index(chunks: List[Any], save_dir: Path = FAISS_DIR) -> FAISS:
    """Build and persist FAISS vector index using OpenAI embeddings."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing in environment variables.")

    logger.info(f"Building FAISS index with {EMBEDDING_MODEL}...")
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    save_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(save_dir))
    logger.info(f"FAISS index saved to {save_dir}")
    return vectorstore


def build_knowledge_graph(chunks: List[Any], save_path: Path = KG_PATH) -> nx.MultiDiGraph:
    """Extract entities and relationships from chunks using gpt-4o-mini and save NetworkX graph."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing in environment variables.")

    logger.info(f"Extracting Knowledge Graph triples with {LLM_MODEL}...")
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0, api_key=api_key)
    structured_llm = llm.with_structured_output(GraphExtraction)

    graph = nx.MultiDiGraph()

    system_prompt = (
        "You are an expert agricultural knowledge graph extractor. "
        "Extract ONLY factual entities and relationships explicitly stated in the Tamil Nadu "
        "Agricultural Schemes text below. Capture exact subsidy amounts (e.g., Rs. per kg / ha / demo), "
        "eligibility conditions, applicable/excluded districts, and exact contact officials."
    )

    for idx, chunk in enumerate(chunks):
        content = chunk.page_content.strip()
        if len(content) < 40:
            continue

        try:
            extraction: GraphExtraction = structured_llm.invoke(
                [
                    ("system", system_prompt),
                    ("human", f"Text chunk #{idx}:\n\n{content}"),
                ]
            )
            for entity in extraction.entities:
                node_id = entity.name.strip()
                if node_id:
                    graph.add_node(node_id, type=entity.type)

            for rel in extraction.relationships:
                src = rel.source.strip()
                tgt = rel.target.strip()
                if src and tgt:
                    graph.add_edge(
                        src,
                        tgt,
                        relation=rel.relation,
                        evidence=rel.evidence,
                        chunk_id=idx,
                    )
        except Exception as exc:
            logger.warning(f"Skipping KG extraction for chunk #{idx} due to error: {exc}")

    # Persist NetworkX graph as JSON (node-link format)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    graph_data: Dict[str, Any] = nx.node_link_data(graph)
    save_path.write_text(json.dumps(graph_data, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        f"Knowledge Graph saved to {save_path} "
        f"({graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges)"
    )
    return graph


def run_indexing_pipeline() -> Dict[str, int]:
    """Run full chunking, FAISS indexing, and Knowledge Graph extraction."""
    chunks = load_and_chunk_markdown(MD_PATH)
    build_faiss_index(chunks, FAISS_DIR)
    graph = build_knowledge_graph(chunks, KG_PATH)
    return {
        "chunks": len(chunks),
        "kg_nodes": graph.number_of_nodes(),
        "kg_edges": graph.number_of_edges(),
    }


if __name__ == "__main__":
    stats = run_indexing_pipeline()
    print(f"Indexing completed: {stats}")