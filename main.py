import os
import json
import asyncio
from contextlib import asynccontextmanager
from typing import List, Dict, Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
import redis.asyncio as aioredis
from qdrant_client import AsyncQdrantClient
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from agent_graph import process_turn
from rag_pipeline import init_redis_parent_store

# ==========================================
# 1. 基础设施配置与全局单例
# ==========================================

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

# 全局客户端实例
redis_client: aioredis.Redis = None
qdrant_client: AsyncQdrantClient = None

# 大模型实例配置
# 本地 7B 模型实例，用于快速的 Router 路由或判定任务
local_llm = ChatOpenAI(
    base_url="http://localhost:1234/v1",
    api_key="not-needed",
    model="dolphin3.0-llama3.1-8b",
    streaming=True
)

# 云端 32B 大模型实例，用于生成复杂、高质量的 Roleplay 回复
cloud_llm = ChatOpenAI(
    base_url="https://api.deepseek.com/v1",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    model="deepseek-chat",
    streaming=True
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global redis_client, qdrant_client
    
    # 1. 初始化并连接 Redis
    try:
        redis_client = aioredis.from_url(REDIS_URL, decode_responses=True)
        await redis_client.ping()
        print("✅ Redis 连接成功")
        # 初始化 RAG 模块的 Redis Parent Chunk 存储（复用同一连接，也可独立）
        await init_redis_parent_store()
    except Exception as e:
        print(f"❌ Redis 连接失败: {e}")

    # 2. 初始化并连接 Qdrant
    try:
        qdrant_client = AsyncQdrantClient(url=QDRANT_URL)
        await qdrant_client.get_collections()
        print("✅ Qdrant 客户端已就绪")
    except Exception as e:
        print(f"❌ Qdrant 连接失败: {e}")

    yield

    # 清理资源
    if redis_client:
        await redis_client.close()
    if qdrant_client:
        await qdrant_client.close()

app = FastAPI(lifespan=lifespan)

# ==========================================
# 2. Redis 记忆管理 (滑动窗口策略)
# ==========================================

async def save_message(session_id: str, role: str, content: str):
    """
    存储会话消息，保留最近 6 轮对话（一问一答为1轮，共12条数据）
    """
    key = f"session:{session_id}:messages"
    message_json = json.dumps({"role": role, "content": content}, ensure_ascii=False)
    
    async with redis_client.pipeline(transaction=True) as pipe:
        # 追加新消息并在右侧插入
        pipe.rpush(key, message_json)
        # 截断数据，保留最新的 12 条记录
        pipe.ltrim(key, -12, -1)
        # 设置过期时间减少无用内存占用（如 2 小时）
        pipe.expire(key, 7200)
        await pipe.execute()

async def get_recent_context(session_id: str) -> List[Dict[str, str]]:
    """
    获取滑动窗口内的近况上下文
    """
    key = f"session:{session_id}:messages"
    messages = await redis_client.lrange(key, 0, -1)
    return [json.loads(msg) for msg in messages]

# ==========================================
# 2.5. Session 状态持久化 (跨回合记忆销售阶段 + 客户人设)
# ==========================================

SESSION_STATE_TTL = 7200  # 2 小时过期，与消息窗口一致

async def save_session_state(session_id: str, stage: str, profile: Dict[str, Any] = None):
    """
    将当前销售阶段和客户人设持久化到 Redis Hash。
    key: session:{id}:state  →  {stage, role, pain_point}
    """
    key = f"session:{session_id}:state"
    mapping = {"stage": stage}
    if profile:
        mapping["role"] = profile.get("role", "")
        mapping["pain_point"] = profile.get("pain_point", "")
    async with redis_client.pipeline(transaction=True) as pipe:
        pipe.hset(key, mapping=mapping)
        pipe.expire(key, SESSION_STATE_TTL)
        await pipe.execute()

async def get_session_state(session_id: str) -> Dict[str, Any]:
    """
    从 Redis Hash 读取 session 状态。
    :return: {"stage": "探需", "profile": {"role": "...", "pain_point": "..."}}
    """
    key = f"session:{session_id}:state"
    raw = await redis_client.hgetall(key)
    if not raw:
        # 首次对话，返回默认初始状态
        return {
            "stage": "开场",
            "profile": {
                "role": "技术总监",
                "pain_point": "对异构系统的兼容性和系统高可用扩展极度敏感"
            }
        }
    return {
        "stage": raw.get("stage", "开场"),
        "profile": {
            "role": raw.get("role", "技术总监"),
            "pain_point": raw.get("pain_point", "预算敏感且注重系统稳定性")
        }
    }

# ==========================================
# 3. WebSocket 接口及流式通信
# ==========================================

class ChatMessage(BaseModel):
    session_id: str = Field(..., description="唯一的会话 ID")
    content: str = Field(..., description="用户的输入文本")

# 管理处于活动状态的 WS 连接
class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, session_id: str, websocket: WebSocket):
        await websocket.accept()
        self.active_connections[session_id] = websocket

    def disconnect(self, session_id: str):
        if session_id in self.active_connections:
            del self.active_connections[session_id]

manager = ConnectionManager()

@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    """
    处理客户端的 WebSocket 连接、接收并回传流式输出结果
    """
    await websocket.accept()
    session_id = None
    
    try:
        # 首先接收一个初始 JSON 以建立用户身份 (也可持续在循环里接)
        data = await websocket.receive_text()
        try:
            payload = json.loads(data)
            chat_msg = ChatMessage(**payload)
            session_id = chat_msg.session_id
        except Exception as e:
            await websocket.send_text(json.dumps({"error": "解析失败，需提供符合规范的 JSON payload 包括 session_id 和 content"}))
            await websocket.close()
            return

        # 注册会话
        manager.active_connections[session_id] = websocket
        
        # 处理当前的第一条消息
        await handle_incoming_message(chat_msg, websocket)

        # 进入持续通信的循环
        while True:
            data = await websocket.receive_text()
            try:
                payload = json.loads(data)
                chat_msg = ChatMessage(**payload)
                await handle_incoming_message(chat_msg, websocket)
            except Exception as e:
                await websocket.send_text(json.dumps({"error": f"输入数据异常: {str(e)}"}))
                
    except WebSocketDisconnect:
        if session_id:
            manager.disconnect(session_id)
            print(f"会话 {session_id} 连接断开")
    except Exception as e:
        print(f"WebSocket 遇到意外错误: {e}")
        if session_id:
            manager.disconnect(session_id)

async def handle_incoming_message(msg: ChatMessage, websocket: WebSocket):
    # 存入用户产生的该次输入信息
    await save_message(msg.session_id, "user", msg.content)
    
    # 提取最近的对话作为 Context 上下文
    history = await get_recent_context(msg.session_id)
    
    # 从 Redis 读取跨回合持久化的 session 状态（销售阶段 + 客户人设）
    session_state = await get_session_state(msg.session_id)
    current_stage = session_state["stage"]
    customer_profile = session_state["profile"]
    
    try:
        # 调用 LangGraph 状态机——传入当前 stage 和 profile，不再硬编码
        # process_turn 内部通过 websocket 发送 stream 及 end 事件
        full_response, updated_stage = await process_turn(
            user_input=msg.content,
            session_id=msg.session_id,
            history=history[:-1],  # 去除刚刚存入的最新一条以免被重复处理
            current_stage=current_stage,
            customer_profile=customer_profile,
            websocket=websocket
        )
        
        # 将更新后的 stage 和 profile 写回 Redis，下一轮对话可读取
        await save_session_state(msg.session_id, updated_stage, customer_profile)
        
        # 推送当前阶段到前端左侧栏，实时更新「开场 → 探需 → 抗拒 → 逼单」
        await websocket.send_text(json.dumps({
            "type": "stage_update",
            "stage": updated_stage
        }, ensure_ascii=False))
        
        # 对流式拼完的结果持久化到 Redis 里面
        await save_message(msg.session_id, "assistant", full_response)
        
    except Exception as e:
        await websocket.send_text(json.dumps({"error": f"Agent 图流转遇到严重异常: {str(e)}"}))

# ==========================================
# 4. 入口函数
# ==========================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
