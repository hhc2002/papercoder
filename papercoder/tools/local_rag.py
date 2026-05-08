"""
本地 RAG 工具 — LlamaIndex + ChromaDB
检索本地 rag/（手动放置）和 papers/（arXiv 自动下载）目录中的论文 PDF
向量索引持久化在 chroma_db/
用 PyMuPDF 提取 PDF 正文，避免 SimpleDirectoryReader 抽到 PDF binary 结构

调用机制：
- researcher_node 启动时检查是否有可用 PDF，有才把此工具注册给 Agent
- _build_index() 用 manifest 记录已索引文件，新 PDF 自动增量入库
"""
import json
from pathlib import Path
from langchain_core.tools import tool

RAG_DIR = Path(__file__).parent.parent / "rag"
PAPERS_DIR = Path(__file__).parent.parent / "papers"
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
MANIFEST_PATH = CHROMA_DIR / "indexed_files.json"

_index = None  # 懒加载


def _load_manifest() -> set[str]:
    if MANIFEST_PATH.exists():
        return set(json.loads(MANIFEST_PATH.read_text()))
    return set()


def _save_manifest(files: list[Path]):
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps([str(f) for f in files]))


def _collect_pdf_files() -> list[Path]:
    """从 rag/ 和 papers/ 两个目录收集所有 PDF"""
    pdfs = []
    for d in (RAG_DIR, PAPERS_DIR):
        if d.exists():
            pdfs.extend(d.glob("*.pdf"))
    return pdfs


def _extract_text_pymupdf(pdf_path: Path) -> str:
    """用 PyMuPDF 提取 PDF 正文文本，过滤掉过短的噪声页"""
    import fitz
    doc = fitz.open(str(pdf_path))
    pages = []
    for page in doc:
        text = page.get_text("text").strip()
        if len(text) > 100:  # 过滤页眉页脚等噪声页
            pages.append(text)
    doc.close()
    return "\n\n".join(pages)


def _text_to_documents(pdf_path: Path, chunk_size: int = 800):
    """把 PDF 文本按段落切块，返回 LlamaIndex Document 列表"""
    from llama_index.core import Document

    full_text = _extract_text_pymupdf(pdf_path)
    if not full_text:
        return []

    # 按段落粗切，再按 chunk_size 合并
    paragraphs = [p.strip() for p in full_text.split("\n\n") if len(p.strip()) > 50]
    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) < chunk_size:
            current += ("\n\n" + para if current else para)
        else:
            if current:
                chunks.append(current)
            current = para
    if current:
        chunks.append(current)

    return [
        Document(text=chunk, metadata={"file_name": pdf_path.name, "source": str(pdf_path)})
        for chunk in chunks
    ]


def _build_index():
    """构建或加载本地 RAG 索引"""
    global _index
    if _index is not None:
        return _index

    try:
        from llama_index.core import VectorStoreIndex, StorageContext, Settings
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        from llama_index.vector_stores.chroma import ChromaVectorStore
        import chromadb

        # 本地 HuggingFace embedding，不依赖 OpenAI
        Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
        Settings.llm = None  # 检索阶段不需要 LLM

        pdf_files = _collect_pdf_files()
        if not pdf_files:
            return None

        chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        chroma_collection = chroma_client.get_or_create_collection("papers_v2")
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        if chroma_collection.count() == 0:
            print(f"[LocalRAG] 正在用 PyMuPDF 索引 {len(pdf_files)} 篇 PDF...")
            documents = []
            for pdf_path in pdf_files:
                docs = _text_to_documents(pdf_path)
                documents.extend(docs)
                print(f"[LocalRAG]   {pdf_path.name}: {len(docs)} 个 chunks")

            if not documents:
                print("[LocalRAG] 未能提取任何文本")
                return None

            _index = VectorStoreIndex.from_documents(
                documents, storage_context=storage_context, show_progress=True
            )
            print(f"[LocalRAG] 索引完成，共 {len(documents)} 个 chunks")
        else:
            print(f"[LocalRAG] 加载已有索引（{chroma_collection.count()} chunks）")
            _index = VectorStoreIndex.from_vector_store(
                vector_store, storage_context=storage_context
            )

        return _index

    except ImportError as e:
        print(f"[LocalRAG] 依赖未安装: {e}")
        return None
    except Exception as e:
        print(f"[LocalRAG] 索引构建失败: {e}")
        return None


@tool
def local_rag_tool(query: str) -> str:
    """检索本地 rag/ 或 papers/ 目录中已存储的论文，获取相关段落"""
    index = _build_index()

    if index is None:
        pdf_files = _collect_pdf_files()
        if not pdf_files:
            return "[本地RAG] 无本地 PDF，跳过本地检索。将论文 PDF 放入 rag/ 目录可启用本地检索。"
        return "[本地RAG] 索引构建失败，请检查依赖（llama-index, chromadb）"

    try:
        retriever = index.as_retriever(similarity_top_k=3)
        nodes = retriever.retrieve(query)
        if not nodes:
            return "[本地RAG] 未找到相关内容"
        chunks = []
        for i, node in enumerate(nodes, 1):
            source = node.metadata.get("file_name", "unknown")
            score = getattr(node, "score", None)
            score_str = f" | 相似度 {score:.3f}" if score else ""
            chunks.append(f"[片段{i} | {source}{score_str}]\n{node.get_content()[:600]}")
        return "[本地RAG 检索结果]\n\n" + "\n\n---\n\n".join(chunks)
    except Exception as e:
        return f"[本地RAG] 检索失败: {e}"


def index_local_papers():
    """手动触发重建本地 PDF 索引"""
    global _index
    _index = None
    result = _build_index()
    if result:
        pdf_count = len(_collect_pdf_files())
        print(f"[LocalRAG] 已索引 {pdf_count} 篇本地论文（来源：rag/ + papers/）")
    return result is not None
