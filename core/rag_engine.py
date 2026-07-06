"""
================================================================================
模块3: 轻量化 RAG 知识库系统 (Lightweight RAG Knowledge Base)
================================================================================
功能:
    - 多格式文档加载: PDF / TXT / DOCX / Markdown
    - 多种分块策略: 递归语义分块 / 固定长度分块
    - 语义向量化: 多 Embedding 提供商支持
    - FAISS 本地向量存储: 构建 | 增量更新 | 持久化 | 检索
    - 检索策略: 相似度检索 + 阈值过滤 + Top-K
    - 抗幻觉机制: 强制引用来源 + 低相关度拒答

RAG 数据流:
    Document → Loader → Splitter → Embedding → FAISS Index
                                                      ↓
    Query → Embedding → FAISS Search → Top-K Docs → LLM → Answer

设计关键:
    - chunk_overlap: 防止关键信息被截断在块边界
    - similarity_threshold: 过滤不相关文档
    - source_tracking: 每个 chunk 保留源文档元数据

面试要点:
    - 为什么用 FAISS? — 轻量/本地/高效, 适合中小规模 (10万级)
    - chunk_size 如何选? — 平衡语义完整性与检索精度
    - 如何评估 RAG 效果? — RAGAS 框架 (Faithfulness/Relevance/Precision)
================================================================================
"""

import os
import logging
from pathlib import Path
from typing import Optional, Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredMarkdownLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import Settings, ProviderType, get_settings

logger = logging.getLogger(__name__)


# ── 文件格式 → Loader 映射 ────────────────────────────────────
_LOADER_MAP = {
    ".pdf":  PyPDFLoader,
    ".txt":  TextLoader,
    ".docx": Docx2txtLoader,
    ".md":   UnstructuredMarkdownLoader,
}


# ═══════════════════════════════════════════════════════════════
# 文档加载器
# ═══════════════════════════════════════════════════════════════

class DocumentLoader:
    """
    多格式文档加载器。

    支持: PDF / TXT / DOCX / Markdown
    自动检测文件编码, 加载失败的文件记录警告后继续。
    """

    SUPPORTED_FORMATS = list(_LOADER_MAP.keys())

    @staticmethod
    def load_file(file_path: str | Path) -> list[Document]:
        """
        加载单个文件。

        Args:
            file_path: 文件路径

        Returns:
            Document 列表 (PDF 可能返回多页)

        Raises:
            FileNotFoundError: 文件不存在
            ValueError:        不支持的文件格式
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        suffix = file_path.suffix.lower()
        if suffix not in _LOADER_MAP:
            raise ValueError(
                f"不支持的文件格式 '{suffix}'。"
                f"支持: {list(_LOADER_MAP.keys())}"
            )

        loader_class = _LOADER_MAP[suffix]

        try:
            # ── 编码处理: TextLoader 需要显式指定 encoding ──
            if suffix == ".txt":
                # 先尝试 UTF-8, 失败则用 chardet 自动检测
                try:
                    loader = loader_class(str(file_path), encoding="utf-8")
                    docs = loader.load()
                except Exception:
                    import chardet
                    with open(file_path, "rb") as f:
                        raw = f.read()
                    detected = chardet.detect(raw)
                    encoding = detected.get("encoding", "utf-8") or "utf-8"
                    logger.info(f"  检测到编码: {encoding} (conf={detected.get('confidence', 0):.0%})")
                    loader = loader_class(str(file_path), encoding=encoding)
                    docs = loader.load()
            elif suffix == ".md":
                loader = loader_class(str(file_path), mode="elements")
                docs = loader.load()
            else:
                loader = loader_class(str(file_path))
                docs = loader.load()

            logger.info(f"已加载: {file_path.name} ({len(docs)} 页/段)")
            return docs
        except Exception as e:
            logger.error(f"加载失败 {file_path.name}: {e}")
            raise

    @staticmethod
    def load_directory(directory: str | Path) -> list[Document]:
        """
        批量加载目录下的所有支持格式文档。

        Args:
            directory: 文档目录路径

        Returns:
            所有文档的 Document 列表
        """
        directory = Path(directory)
        if not directory.exists():
            raise FileNotFoundError(f"目录不存在: {directory}")

        all_docs: list[Document] = []
        supported_exts = set(_LOADER_MAP.keys())
        files = sorted(
            f for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() in supported_exts
        )

        if not files:
            logger.warning(f"目录中无支持的文档文件: {directory}")
            return []

        logger.info(f"发现 {len(files)} 个文档文件")

        for fp in files:
            try:
                docs = DocumentLoader.load_file(fp)
                all_docs.extend(docs)
            except Exception as e:
                logger.warning(f"跳过 {fp.name}: {e}")

        logger.info(f"共加载 {len(all_docs)} 个文档段")
        return all_docs


# ═══════════════════════════════════════════════════════════════
# 文本分块器
# ═══════════════════════════════════════════════════════════════

class TextChunker:
    """
    智能文本分块器。

    使用 RecursiveCharacterTextSplitter, 按以下优先级递归分割:
        \\n\\n → \\n → 。→ ！→ ？→ ；→ ，→ 空格 → 字符

    这样能最大程度保留语义完整性。
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=[
                "\n\n", "\n",     # 段落/换行
                "。", "！", "？",  # 中文标点
                "；", "，",       # 中文分句
                ". ", "! ", "? ", # 英文标点
                "; ", ", ",       # 英文分句
                " ", "",          # 空格 / 字符级兜底
            ],
        )

    def split(self, documents: list[Document]) -> list[Document]:
        """
        对文档列表进行分块。

        Args:
            documents: 原始文档列表

        Returns:
            分块后的文档列表
        """
        if not documents:
            return []

        chunks = self._splitter.split_documents(documents)
        logger.info(f"分块完成: {len(documents)} → {len(chunks)} 个块")
        return chunks

    @property
    def info(self) -> dict:
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }


# ═══════════════════════════════════════════════════════════════
# Embedding 管理器
# ═══════════════════════════════════════════════════════════════

class EmbeddingManager:
    """
    Embedding 模型管理器。

    支持三种模式:
        - local 模式: 使用 sklearn TF-IDF (免下载, 免API, 纯本地)
        - API 模式: 通过 OpenAI-compatible /embeddings 接口
        - hf 模式: HuggingFace sentence-transformers (需下载模型)
    """

    @staticmethod
    def create(
        provider: Optional[ProviderType] = None,
        model: Optional[str] = None,
    ) -> Embeddings:
        """创建 Embedding 实例。"""
        settings = get_settings()
        if provider is None:
            provider = settings.EMBEDDING_PROVIDER
        if model is None:
            model = settings.EMBEDDING_MODEL

        # ── local 模式: sklearn TF-IDF, 零依赖 ──
        if provider == "local":
            logger.info("使用本地 TF-IDF Embedding (免下载/免API)")
            return _create_tfidf_embeddings()

        # ── API 模式 ──
        if settings.validate_provider(provider):
            return OpenAIEmbeddings(
                model=model,
                openai_api_key=settings.get_api_key(provider),
                base_url=settings.get_base_url(provider),
            )

        # ── 回退 ──
        logger.warning(
            f"Embedding provider '{provider}' 不可用, 回退到本地 TF-IDF"
        )
        return _create_tfidf_embeddings()


def _create_tfidf_embeddings() -> Embeddings:
    """创建 Embedding — 纯 TF-IDF 本地方案。"""
    return _create_pure_tfidf()


def _create_pure_tfidf() -> Embeddings:
    """纯 TF-IDF 备选方案。"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from langchain_core.embeddings import Embeddings as LCEmbeddings
    import numpy as np
    import pickle as _pickle

    class TfidfEmbeddings(LCEmbeddings):

        def __init__(self):
            self._vectorizer: TfidfVectorizer | None = None
            self._is_fitted = False

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if not self._is_fitted:
                self._vectorizer = TfidfVectorizer(
                    max_features=768, analyzer="char_wb", ngram_range=(2, 4),
                )
                matrix = self._vectorizer.fit_transform(texts)
                self._is_fitted = True
            else:
                matrix = self._vectorizer.transform(texts)
            dense = matrix.toarray()
            norms = np.linalg.norm(dense, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            dense = dense / norms
            return dense.tolist()

        def embed_query(self, text: str) -> list[float]:
            return self.embed_documents([text])[0]

        def save(self, path: str) -> None:
            with open(path, "wb") as f:
                _pickle.dump(self._vectorizer, f)

        def load(self, path: str) -> None:
            with open(path, "rb") as f:
                self._vectorizer = _pickle.load(f)
            self._is_fitted = True

    return TfidfEmbeddings()


# ═══════════════════════════════════════════════════════════════
# FAISS 向量存储
# ═══════════════════════════════════════════════════════════════

class VectorStoreManager:
    """
    FAISS 向量存储管理器。

    功能:
        - 从文档构建新索引
        - 加载已有索引 (增量模式)
        - 追加文档到已有索引
        - 相似度检索
    """

    def __init__(self, store_path: Optional[str] = None) -> None:
        settings = get_settings()
        self.store_path = store_path or settings.VECTOR_STORE_PATH
        os.makedirs(self.store_path, exist_ok=True)

    def _index_exists(self) -> bool:
        """检查是否已有 FAISS 索引。"""
        return os.path.exists(os.path.join(self.store_path, "index.faiss"))

    def build(
        self,
        documents: list[Document],
        embeddings: Embeddings,
        force_rebuild: bool = False,
    ) -> FAISS:
        """构建或加载 FAISS 索引, 同时持久化 TF-IDF 状态。"""
        if self._index_exists() and not force_rebuild:
            logger.info(f"加载已有索引: {self.store_path}")
            vs = self.load(embeddings)
            return vs

        logger.info(f"构建新索引: {len(documents)} 个向量")
        vector_store = FAISS.from_documents(
            documents=documents,
            embedding=embeddings,
        )
        vector_store.save_local(self.store_path)

        # ── 保存 TF-IDF vectorizer 状态 ──
        if hasattr(embeddings, "save"):
            vec_path = os.path.join(self.store_path, "tfidf_vectorizer.pkl")
            embeddings.save(vec_path)
            logger.info(f"TF-IDF 向量器已保存: {vec_path}")

        logger.info(f"索引已保存: {self.store_path}")
        return vector_store

    def load(self, embeddings: Embeddings) -> FAISS:
        """加载 FAISS 索引, 同时恢复 TF-IDF 状态。"""
        if not self._index_exists():
            raise FileNotFoundError(
                f"向量索引不存在: {self.store_path}\n"
                f"请先运行 'python main.py build' 构建知识库。"
            )

        # ── 恢复 TF-IDF vectorizer ──
        vec_path = os.path.join(self.store_path, "tfidf_vectorizer.pkl")
        if os.path.exists(vec_path) and hasattr(embeddings, "load"):
            embeddings.load(vec_path)
            logger.info(f"TF-IDF 向量器已恢复: {vec_path}")

        return FAISS.load_local(
            folder_path=self.store_path,
            embeddings=embeddings,
            allow_dangerous_deserialization=True,
        )

    def append(
        self,
        documents: list[Document],
        embeddings: Embeddings,
    ) -> FAISS:
        """
        向已有索引追加文档 (增量更新)。

        Args:
            documents: 新增文档分块
            embeddings: Embedding 模型

        Returns:
            更新后的 FAISS 实例
        """
        if self._index_exists():
            vector_store = self.load(embeddings)
            vector_store.add_documents(documents)
            logger.info(f"追加 {len(documents)} 个文档块到已有索引")
        else:
            vector_store = FAISS.from_documents(documents, embeddings)

        vector_store.save_local(self.store_path)
        return vector_store

    def get_retriever(
        self,
        vector_store: FAISS,
        k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> VectorStoreRetriever:
        """
        创建检索器。

        Args:
            vector_store:    FAISS 实例
            k:               Top-K 文档数
            score_threshold: 相似度阈值 (None=不过滤, 0.0=不过滤)

        Returns:
            VectorStoreRetriever
        """
        settings = get_settings()
        if k is None:
            k = settings.RETRIEVAL_K
        if score_threshold is None:
            score_threshold = settings.SIMILARITY_THRESHOLD

        # 当 score_threshold <= 0 时不启用过滤 (兼容 TF-IDF 距离)
        search_kwargs: dict = {"k": k}
        if score_threshold and score_threshold > 0:
            search_kwargs["score_threshold"] = score_threshold

        return vector_store.as_retriever(
            search_type="similarity",
            search_kwargs=search_kwargs,
        )

    @property
    def info(self) -> dict:
        """获取向量库信息。"""
        return {
            "store_path": self.store_path,
            "exists": self._index_exists(),
        }


# ═══════════════════════════════════════════════════════════════
# RAG Pipeline (完整管线)
# ═══════════════════════════════════════════════════════════════

class RAGPipeline:
    """
    RAG 完整管线 — 一键完成从文档到问答的全流程。

    使用方式:
        >>> pipeline = RAGPipeline()
        >>> pipeline.build_knowledge_base("data/knowledge_base")  # 首次
        >>> answer = pipeline.query("公司的年假政策是什么？")
        >>> print(answer.content)
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vector_store_mgr = VectorStoreManager()
        self._vector_store: Optional[FAISS] = None
        self._embeddings: Optional[Embeddings] = None
        self._retriever: Optional[VectorStoreRetriever] = None

    # ── 知识库构建 ────────────────────────────────────────────

    def build_knowledge_base(
        self,
        doc_dir: Optional[str] = None,
        force_rebuild: bool = False,
    ) -> dict[str, Any]:
        """
        一键构建知识库。

        Args:
            doc_dir:        文档目录，默认使用配置的 KNOWLEDGE_BASE_DIR
            force_rebuild:  是否强制重建

        Returns:
            构建统计信息 dict
        """
        if doc_dir is None:
            doc_dir = str(self.settings.KNOWLEDGE_BASE_DIR)

        logger.info(f"开始构建知识库: {doc_dir}")

        # Step 1: 加载文档
        docs = DocumentLoader.load_directory(doc_dir)
        if not docs:
            return {"status": "empty", "document_count": 0, "chunk_count": 0}

        # Step 2: 分块
        chunker = TextChunker(
            chunk_size=self.settings.CHUNK_SIZE,
            chunk_overlap=self.settings.CHUNK_OVERLAP,
        )
        chunks = chunker.split(docs)

        # Step 3: 创建 Embedding
        self._embeddings = EmbeddingManager.create()

        # Step 4: 构建 / 加载向量库
        self._vector_store = self.vector_store_mgr.build(
            chunks, self._embeddings, force_rebuild=force_rebuild,
        )

        # Step 5: 创建检索器
        self._retriever = self.vector_store_mgr.get_retriever(self._vector_store)

        result = {
            "status": "success",
            "document_count": len(docs),
            "chunk_count": len(chunks),
            "index_size": self._vector_store.index.ntotal,
        }
        logger.info(f"知识库构建完成: {result}")
        return result

    # ── 检索 ──────────────────────────────────────────────────

    def search(
        self,
        query: str,
        k: Optional[int] = None,
    ) -> list[Document]:
        """
        语义检索 (不生成回答)。

        Args:
            query: 查询文本
            k:     Top-K 数量

        Returns:
            相关文档列表
        """
        if self._retriever is None:
            self._ensure_loaded()

        if self._retriever is None:
            raise RuntimeError("检索器未初始化，请先构建知识库")

        # 调整 k
        if k is not None:
            self._retriever.search_kwargs["k"] = k

        docs = self._retriever.invoke(query)
        logger.info(f"检索 '{query[:30]}...' → {len(docs)} 篇文档")
        return docs

    # ── 问答 (需要外部 LLM) ──────────────────────────────────

    def query(
        self,
        question: str,
        llm_provider: Optional[ProviderType] = None,
        llm_model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        stream: bool = False,
    ) -> Any:
        """
        RAG 问答 — 检索 + 生成。

        Args:
            question:     用户问题
            llm_provider: LLM 提供商
            llm_model:    LLM 模型名
            system_prompt: 自定义 System Prompt
            stream:       是否流式输出

        Returns:
            UnifiedResponse (非流式) 或 Iterator[str] (流式)
        """
        # 检索相关文档
        docs = self.search(question)

        # 构建上下文
        context = self._format_context(docs)

        # 默认 System Prompt
        if system_prompt is None:
            system_prompt = """你是一个基于知识库的智能助手。请严格根据以下参考资料回答问题。
如果资料中没有相关信息，请明确说明"根据现有资料无法回答"。
在回答中标注信息来源。"""

        # 构建用户输入
        user_prompt = f"""【参考资料】
{context}

【用户问题】
{question}

请基于以上资料回答问题："""

        # 调用 LLM
        from core.model_factory import ModelFactory
        factory = ModelFactory()

        if stream:
            return factory.stream(
                prompt=user_prompt,
                system_prompt=system_prompt,
                provider=llm_provider,
                model=llm_model,
            )

        return factory.invoke(
            prompt=user_prompt,
            system_prompt=system_prompt,
            provider=llm_provider,
            model=llm_model,
        )

    # ── 内部方法 ──────────────────────────────────────────────

    def _ensure_loaded(self) -> None:
        """确保向量库和检索器已加载。"""
        if self._embeddings is None:
            self._embeddings = EmbeddingManager.create()

        if self._vector_store is None:
            try:
                self._vector_store = self.vector_store_mgr.load(self._embeddings)
            except FileNotFoundError:
                logger.warning("知识库尚未构建")
                return

        if self._retriever is None and self._vector_store is not None:
            self._retriever = self.vector_store_mgr.get_retriever(self._vector_store)

    @staticmethod
    def _format_context(docs: list[Document]) -> str:
        """格式化检索到的文档为 LLM 上下文。"""
        if not docs:
            return "（未找到相关文档，请根据你的知识回答，但务必说明这是通用知识而非基于用户资料）"

        parts = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "未知来源")
            page = doc.metadata.get("page", "")
            score = doc.metadata.get("score", None)

            header = f"[来源{i}] {source}"
            if page:
                header += f" (第{page}页)"
            if score is not None:
                header += f" [相关度: {score:.3f}]"

            parts.append(f"{header}\n{doc.page_content.strip()}")

        return "\n\n---\n\n".join(parts)

    # ── 增强检索: 查询扩展 ──────────────────────────────────

    def expand_query(
        self,
        query: str,
        llm_provider: Optional[ProviderType] = None,
        llm_model: Optional[str] = None,
        num_variants: int = 3,
    ) -> list[str]:
        """
        查询扩展: 生成查询的多个变体以提升召回率。

        用 LLM 从不同角度改写原问题，然后对每个变体分别检索，
        合并去重后得到更全面的文档集合。

        Args:
            query:         原始查询
            llm_provider:  LLM provider
            llm_model:     LLM model
            num_variants:  生成的变体数量

        Returns:
            包含原查询和所有变体的列表
        """
        from core.model_factory import ModelFactory
        factory = ModelFactory()

        expansion_prompt = f"""请将以下问题改写为 {num_variants} 个不同角度的查询变体，
用于提升文档检索的召回率。每个变体保持原意但用不同的表达方式。

【原问题】{query}

请每行输出一个变体（只输出变体，不要编号或解释）："""

        resp = factory.invoke(
            prompt=expansion_prompt,
            system_prompt="你是一个信息检索专家。",
            provider=llm_provider,
            model=llm_model,
            temperature=0.3,
            max_tokens=200,
        )

        variants = [query]  # 保留原查询
        if resp.success:
            for line in resp.content.strip().split("\n"):
                line = line.strip().lstrip("0123456789.-) ").strip()
                if line and len(line) > 3:
                    variants.append(line)

        logger.info(f"查询扩展: 1 → {len(variants)} 个变体")
        return variants

    # ── 增强检索: 多路召回 + 融合 ────────────────────────────

    def search_multi(
        self,
        query: str,
        k: Optional[int] = None,
        use_expansion: bool = True,
        use_mmr: bool = True,
        llm_provider: Optional[ProviderType] = None,
        llm_model: Optional[str] = None,
    ) -> list[Document]:
        """
        增强版多路检索: 查询扩展 + MMR 多样性排序。

        流程:
            1. 查询扩展 → 多个变体
            2. 每个变体独立检索 Top-K
            3. 合并去重
            4. MMR 多样性排序 (可选)
            5. 返回最终 Top-K

        Args:
            query:         原始查询
            k:             Top-K 数量
            use_expansion: 是否启用查询扩展
            use_mmr:       是否启用 MMR 多样性排序
            llm_provider:  LLM provider (用于查询扩展)

        Returns:
            检索到的文档列表
        """
        if self._retriever is None:
            self._ensure_loaded()
        if self._retriever is None:
            raise RuntimeError("检索器未初始化")

        settings = get_settings()
        if k is None:
            k = settings.RETRIEVAL_K

        # Step 1: 查询扩展
        queries = [query]
        if use_expansion:
            try:
                queries = self.expand_query(query, llm_provider, llm_model)
            except Exception as e:
                logger.warning(f"查询扩展失败, 使用原始查询: {e}")
                queries = [query]

        # Step 2: 多路检索
        self._retriever.search_kwargs["k"] = k * 2  # 多召回一些
        seen_contents = set()
        all_docs: list[Document] = []

        for q in queries:
            docs = self._retriever.invoke(q)
            for doc in docs:
                # 基于内容去重
                content_key = doc.page_content[:100].strip()
                if content_key not in seen_contents:
                    seen_contents.add(content_key)
                    all_docs.append(doc)

        self._retriever.search_kwargs["k"] = k  # 恢复默认
        logger.info(f"多路检索: {len(queries)} 个变体 → {len(all_docs)} 个去重文档")

        # Step 3: MMR 多样性排序
        if use_mmr and len(all_docs) > k:
            all_docs = self._mmr_rerank(query, all_docs, k)

        # Step 4: 截断到 Top-K
        return all_docs[:k]

    def _mmr_rerank(
        self,
        query: str,
        docs: list[Document],
        k: int,
        lambda_param: float = 0.7,
    ) -> list[Document]:
        """
        MMR (Maximal Marginal Relevance) 重排序。

        平衡 相关性 (与query相似) 和 多样性 (与已选文档不重复)。
        lambda_param 越高 → 越注重相关性; 越低 → 越注重多样性。

        由于 FAISS 不支持直接获取向量，这里使用基于文本的近似:
        - 相关性: 基于首次检索的 score (已在 metadata 中)
        - 多样性: 基于文本 Jaccard 相似度
        """
        if len(docs) <= k:
            return docs

        selected: list[Document] = []
        remaining = list(docs)

        # 首选 score 最高的
        remaining.sort(
            key=lambda d: d.metadata.get("score", 0),
            reverse=True,
        )

        for _ in range(min(k, len(docs))):
            if not remaining:
                break

            best_idx = 0
            best_score = -float("inf")

            for i, doc in enumerate(remaining):
                relevance = doc.metadata.get("score", 0.5)

                # 多样性: 与已选文档的最大 Jaccard 相似度
                diversity_penalty = 0.0
                if selected:
                    doc_words = set(doc.page_content[:200].split())
                    max_jaccard = 0.0
                    for sel in selected:
                        sel_words = set(sel.page_content[:200].split())
                        union = len(doc_words | sel_words)
                        if union > 0:
                            jaccard = len(doc_words & sel_words) / union
                            max_jaccard = max(max_jaccard, jaccard)
                    diversity_penalty = max_jaccard

                mmr = lambda_param * relevance - (1 - lambda_param) * diversity_penalty
                if mmr > best_score:
                    best_score = mmr
                    best_idx = i

            selected.append(remaining.pop(best_idx))

        return selected

    # ── 增强问答 (使用多路检索) ───────────────────────────────

    def query_enhanced(
        self,
        question: str,
        llm_provider: Optional[ProviderType] = None,
        llm_model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        stream: bool = False,
    ) -> Any:
        """
        增强版 RAG 问答 — 多路检索 + MMR + 更精准的上下文。

        与 query() 的区别: 使用 search_multi() 代替 search()
        """
        docs = self.search_multi(
            question,
            use_expansion=True,
            use_mmr=True,
            llm_provider=llm_provider,
            llm_model=llm_model,
        )
        context = self._format_context(docs)

        if system_prompt is None:
            system_prompt = """你是一个基于知识库的智能助手。请严格根据以下参考资料回答问题。
如果资料中没有相关信息，请明确说明"根据现有资料无法回答"。
在回答中标注信息来源。"""

        user_prompt = f"""【参考资料】
{context}

【用户问题】
{question}

请基于以上资料回答问题："""

        from core.model_factory import ModelFactory
        factory = ModelFactory()

        if stream:
            return factory.stream(
                prompt=user_prompt,
                system_prompt=system_prompt,
                provider=llm_provider,
                model=llm_model,
            )

        return factory.invoke(
            prompt=user_prompt,
            system_prompt=system_prompt,
            provider=llm_provider,
            model=llm_model,
        )

    # ── 检索质量评估 ─────────────────────────────────────────

    def evaluate_retrieval(
        self,
        query: str,
        relevant_doc_sources: list[str],
        k: int = 4,
    ) -> dict:
        """
        检索质量自评: 计算 Precision@K 和 Recall@K。

        Args:
            query:                 查询
            relevant_doc_sources:  标注的相关文档源文件名列表
            k:                     Top-K

        Returns:
            {"precision@k": float, "recall@k": float, "hits": int}
        """
        docs = self.search(query, k=k)
        retrieved_sources = [
            os.path.basename(str(d.metadata.get("source", "")))
            for d in docs
        ]
        hits = sum(
            1 for src in retrieved_sources
            if src in relevant_doc_sources
        )

        return {
            "precision@k": round(hits / k, 3) if k > 0 else 0,
            "recall@k": round(hits / len(relevant_doc_sources), 3) if relevant_doc_sources else 0,
            "hits": hits,
            "retrieved_sources": retrieved_sources,
        }

    @property
    def is_ready(self) -> bool:
        """检查知识库是否就绪。"""
        return self.vector_store_mgr._index_exists()

    @property
    def info(self) -> dict:
        """获取管线状态信息。"""
        return {
            "ready": self.is_ready,
            **self.vector_store_mgr.info,
        }
