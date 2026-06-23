import os
import asyncio
import uuid
from typing import List, Optional

import redis.asyncio as aioredis
from qdrant_client import QdrantClient, AsyncQdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    SparseVectorParams,
    SparseIndexParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    NamedVector,
    NamedSparseVector
)
from fastembed import TextEmbedding, SparseTextEmbedding
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ==========================================
# 配置
# ==========================================
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
COLLECTION_NAME = "b2b_sales_docs"
PARENT_CHUNK_REDIS_PREFIX = "parent_chunk:"  # Redis key 前缀

# ==========================================
# 全局模型与存储实例
# ==========================================
# 稠密向量提取 (这里使用 fastembed 内置的 BGE 模型)
dense_embedding_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
# 稀疏向量提取 (SPLADE 模型)
sparse_embedding_model = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")

# Qdrant 客户端 (同步用于建立索引/入库，异步亦可)
qdrant_client = QdrantClient(url=QDRANT_URL)

# 全局 Redis 实例（用于 Parent Chunk 持久化）
_redis_parent: aioredis.Redis = None

# 内存 Parent Chunk 存储 (向后兼容；异步路径优先走 Redis)
parent_chunk_store = {}

async def _get_redis_parent() -> aioredis.Redis:
    """延迟获取 Redis 连接（复用 main.py 的全局实例或自行创建）"""
    global _redis_parent
    if _redis_parent is None:
        _redis_parent = aioredis.from_url(REDIS_URL, decode_responses=True)
    return _redis_parent

async def init_redis_parent_store():
    """显式初始化 Redis 连接，供 main.py 在 startup 时调用"""
    global _redis_parent
    _redis_parent = aioredis.from_url(REDIS_URL, decode_responses=True)
    await _redis_parent.ping()
    print(f"✅ Redis Parent Chunk 存储已就绪")

async def _get_parent_chunk(parent_id: str) -> Optional[str]:
    """从 Redis 读取 Parent Chunk"""
    redis = await _get_redis_parent()
    return await redis.get(f"{PARENT_CHUNK_REDIS_PREFIX}{parent_id}")

async def _set_parent_chunk(parent_id: str, text: str):
    """将 Parent Chunk 写入 Redis（带 24h 过期）"""
    redis = await _get_redis_parent()
    await redis.setex(f"{PARENT_CHUNK_REDIS_PREFIX}{parent_id}", 86400, text)


def init_qdrant():
    """初始化 Qdrant Collection 并配置稠密+稀疏双路向量"""
    if not qdrant_client.collection_exists(COLLECTION_NAME):
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": VectorParams(
                    size=384,  # BAAI/bge-small-en-v1.5 的维度大小
                    distance=Distance.COSINE
                )
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(
                    index=SparseIndexParams(
                        on_disk=False
                    )
                )
            }
        )
        print(f"✅ Qdrant 集合 '{COLLECTION_NAME}' 创建完成，双路向量配置就绪。")
    else:
        print(f"ℹ️ Qdrant 集合 '{COLLECTION_NAME}' 已存在。")

# ==========================================
# 文档解析与入库
# ==========================================
def ingest_docs(file_path: str):
    """
    处理文档入库流程：
    1. 切分 Parent Chunk 和 Child Chunk
    2. Parent Chunk 存入内存 KV
    3. Child Chunk 计算稠密与稀疏向量，并连同 Payload 写入 Qdrant
    """
    print(f"开始处理文档: {file_path}")
    
    try:
        # 支持 PDF 和 TXT 格式解析
        if file_path.lower().endswith(".pdf"):
            from langchain_community.document_loaders import PyPDFLoader
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            text = "\n".join([doc.page_content for doc in docs])
        else:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
    except Exception as e:
        print(f"读取文件失败: {e}")
        return

    # 初始化切分器
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)

    parent_chunks = parent_splitter.split_text(text)
    
    points = []
    
    for p_idx, p_text in enumerate(parent_chunks):
        # 为 Parent Chunk 生成唯一 ID
        parent_id = str(uuid.uuid4())
        # 存入内存 KV（向后兼容）
        parent_chunk_store[parent_id] = p_text
        # 同步写入 Redis（需要事件循环，此处用同步方式通过 asyncio 桥接）
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.ensure_future(_set_parent_chunk(parent_id, p_text))
        except RuntimeError:
            pass  # 没有运行中的事件循环，跳过 Redis 写入
        
        # 将 Parent 切分为 Child Chunks
        child_chunks = child_splitter.split_text(p_text)
        
        # 批量计算稠密与稀疏向量
        # note: fastembed 返回的是一个 generator，转换成 list
        dense_vecs = list(dense_embedding_model.embed(child_chunks))
        sparse_vecs = list(sparse_embedding_model.embed(child_chunks))
        
        for c_idx, (c_text, d_vec, s_vec) in enumerate(zip(child_chunks, dense_vecs, sparse_vecs)):
            child_id = str(uuid.uuid4())
            
            # 组装 Qdrant Vector 数据
            # fastembed 的 sparse_vec 包含 indices 和 values
            qdrant_sparse_vector = {
                "indices": s_vec.indices.tolist(),
                "values": s_vec.values.tolist()
            }
            
            payload = {
                "parent_id": parent_id,
                "text": c_text,
                "page_num": p_idx + 1,  # 模拟页码或章节号
                "topic_section": "general" # 模拟特定章节
            }
            
            point = PointStruct(
                id=child_id,
                vector={
                    "dense": d_vec.tolist(),
                    "sparse": qdrant_sparse_vector
                },
                payload=payload
            )
            points.append(point)
            
    # 将批量 Child Chunks 写入 Qdrant
    if points:
        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )
        print(f"✅ 成功将 {len(points)} 个 Child Chunks 插入 Qdrant。")
        print(f"✅ 成功存储 {len(parent_chunks)} 个 Parent Chunks。")

# ==========================================
# 混合检索与父块映射
# ==========================================
# ----- 共享的检索核心逻辑（同步/异步共用）-----
def _build_query_vectors(query: str):
    """提取稠密+稀疏查询向量（CPU 密集，需在 thread 中运行）"""
    query_dense_vec = list(dense_embedding_model.embed([query]))[0]
    query_sparse_vec = list(sparse_embedding_model.embed([query]))[0]
    return query_dense_vec, query_sparse_vec

def _run_qdrant_query(query_dense_vec, query_sparse_vec, section_filter: Optional[str] = None):
    """执行 Qdrant 混合检索，返回命中的 parent_id 列表"""
    from qdrant_client.models import Prefetch

    # 构造原始向量（新版 qdrant-client 要求 Prefetch/query 接受原生 list 或 dict）
    dense_vector = query_dense_vec.tolist()
    sparse_vector = {
        "indices": query_sparse_vec.indices.tolist(),
        "values": query_sparse_vec.values.tolist()
    }

    query_filter = None
    if section_filter:
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="topic_section",
                    match=MatchValue(value=section_filter)
                )
            ]
        )

    search_result = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            Prefetch(query=dense_vector, using="dense", limit=10),
            Prefetch(query=sparse_vector, using="sparse", limit=10),
        ],
        query=dense_vector,
        using="dense",
        query_filter=query_filter,
        limit=3
    )

    parent_ids = []
    child_texts_fallback = []  # 如果 parent chunk 未命中，用 child text 兜底
    for hit in search_result.points:
        p_id = hit.payload.get("parent_id")
        if p_id and p_id not in parent_ids:
            parent_ids.append(p_id)
        # 同时保存 child text 作为 fallback
        c_text = hit.payload.get("text", "")
        if c_text and c_text not in child_texts_fallback:
            child_texts_fallback.append(c_text)
    return parent_ids, child_texts_fallback

def _resolve_parent_chunks_sync(parent_ids: List[str]) -> list:
    """同步从内存 dict 取 Parent Chunks"""
    retrieved = []
    for p_id in parent_ids:
        chunk = parent_chunk_store.get(p_id)
        if chunk:
            retrieved.append(chunk)
    return retrieved

async def _resolve_parent_chunks_async(parent_ids: List[str], child_fallback: List[str] = None) -> list:
    """异步优先从 Redis 取 Parent Chunks，fallback 到内存 dict → 最后用 child text"""
    retrieved = []
    for p_id in parent_ids:
        try:
            chunk = await _get_parent_chunk(p_id)
        except Exception:
            chunk = None
        if not chunk:
            chunk = parent_chunk_store.get(p_id)
        if chunk:
            retrieved.append(chunk)
    # 如果 parent chunk 全部未命中，用 child chunk text 兜底
    if not retrieved and child_fallback:
        retrieved = child_fallback
    return retrieved


def hybrid_search(query: str, section_filter: Optional[str] = None) -> str:
    """
    【同步版】混合检索 — 向后兼容，供非 async 上下文使用。
    """
    dense_vec, sparse_vec = _build_query_vectors(query)
    parent_ids, child_fallback = _run_qdrant_query(dense_vec, sparse_vec, section_filter)
    contexts = _resolve_parent_chunks_sync(parent_ids)
    if not contexts and child_fallback:
        contexts = child_fallback
    return "\n\n---\n\n".join(contexts)


async def ahybrid_search(query: str, section_filter: Optional[str] = None) -> str:
    """
    【异步版】混合检索 — agent_graph 和 main.py 应优先使用此函数。
    CPU 密集的 embedding 计算通过 asyncio.to_thread 放到线程池执行，
    Parent Chunks 从 Redis 读取（fallback: 内存 dict → child chunk text）。
    """
    dense_vec, sparse_vec = await asyncio.to_thread(_build_query_vectors, query)
    parent_ids, child_fallback = await asyncio.to_thread(_run_qdrant_query, dense_vec, sparse_vec, section_filter)
    contexts = await _resolve_parent_chunks_async(parent_ids, child_fallback)
    return "\n\n---\n\n".join(contexts)

if __name__ == "__main__":
    # 执行一次初始化
    init_qdrant()
    # 执行 PDF 文件解析并存入向量库
    ingest_docs("/Users/linqiannan/Desktop/b2b_sales_agent/rag/ztUm5I-17144717285432c975afc8e82c47a954018f2e7a759f4ed4.pdf")
    
    # 模拟检索测试
    # print(hybrid_search("我想要了解核心产品"))