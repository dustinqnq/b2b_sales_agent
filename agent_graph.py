import os
import json
from typing import TypedDict, List, Dict, Any, Literal
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser

# 导入阶段二实现的混合检索函数（异步版）
from rag_pipeline import ahybrid_search

# ==========================================
# 1. 状态定义 (State)
# ==========================================
class AgentState(TypedDict):
    messages: List[Any]               # 对话历史记录
    current_stage: str                # 当前销售阶段（如：开场/探需/抗拒/逼单）
    customer_profile: Dict[str, Any]  # 客户人设字典
    rag_context: str                  # 检索到的知识上下文
    intent_reason: str                # Router给出的意图判定理由
    needs_rag: bool                   # 是否需要查询知识库的开关

# ==========================================
# 2. 模型实例配置 (避免循环依赖在此实例化)
# ==========================================
local_llm = ChatOpenAI(
    base_url="http://localhost:1234/v1",
    api_key="not-needed",
    model="dolphin3.0-llama3.1-8b",
    temperature=0.1,
    max_tokens=512,
    streaming=False  # Router 不需要流式，避免 JSON 泄露到前端
)

cloud_llm = ChatOpenAI(
    base_url="https://api.deepseek.com/v1",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    model="deepseek-chat",
    streaming=True,
    temperature=0.7
)

# ==========================================
# 3. 节点定义 (Nodes)
# ==========================================
async def router_node(state: AgentState) -> AgentState:
    """路由判定节点：利用7B判定所处阶段，判断是否需进入RAG外脑搜索"""
    messages = state["messages"]
    if not messages:
        return state
        
    user_latest = messages[-1].content
    current_stage = state.get("current_stage", "开场")
    
    prompt = f"""分析B2B销售对话。当前阶段：{current_stage}。用户回复："{user_latest}"

规则：
- 阶段：开场→探需→抗拒→逼单，选最匹配的一个
- needs_rag：用户问技术参数/竞品对比/异议时为true，否则false

只输出一行JSON，不要任何解释：
{{"next_stage":"探需","intent_reason":"原因10字内","needs_rag":false}}"""
    # 1. 请求本地快速决策模型分析意图
    resp = await local_llm.ainvoke([HumanMessage(content=prompt)])
    
    # 2. 解析 JSON
    parser = JsonOutputParser()
    try:
        result = parser.parse(resp.content)
    except Exception:
        # 兜底：从含噪声文本中提取 JSON（模型可能多套了 markdown 或多余文字）
        import re
        match = re.search(r'\{[^{}]*"next_stage"[^{}]*\}', resp.content, re.DOTALL)
        if match:
            try:
                result = json.loads(match.group())
            except Exception:
                print(f"⚠️ Router JSON 解析失败: {resp.content[:200]}")
                state["needs_rag"] = False
                return state
        else:
            print(f"⚠️ Router 未找到 JSON: {resp.content[:200]}")
            state["needs_rag"] = False
            return state

    state["current_stage"] = result.get("next_stage", current_stage)
    state["intent_reason"] = result.get("intent_reason", "无特定意图")
    state["needs_rag"] = result.get("needs_rag", False)
        
    return state

async def rag_node(state: AgentState) -> AgentState:
    """如果产生硬核或探盘提问：激活阶段二混合引擎捕获私域文本"""
    # 读取用户在历史上下文里最新提到的话语
    user_latest = state["messages"][-1].content
    try:
        context = await ahybrid_search(user_latest)
        state["rag_context"] = context
    except Exception as e:
        print(f"⚠️ RAG 检索异常: {e}")
        state["rag_context"] = ""
    return state

async def generator_node(state: AgentState) -> AgentState:
    """核心对话中置引擎：注入人设、背景资料、当前目标生成刁钻回复响应"""
    profile = state.get("customer_profile", {})
    role_desc = profile.get("role", "某大厂采购总监")
    pain_point = profile.get("pain_point", "预算吃紧且对数据安全要求极高")
    current_stage = state.get("current_stage", "开场")
    rag_context = state.get("rag_context", "")
    
    # 注入Prompt工程构建模拟心智
    sys_prompt = f"""你现在是一位名为"张总"的B2B企业客户（身份人设：{role_desc}，核心痛点：{pain_point}）。
你正在参加一场销售对练会话。对话当前的销售跟进阶段被判定为：{current_stage}。

沟通策略：请表现得有些刁钻、谨慎，不会轻易被说服买单。每次你的回复应该简短有力，符合高管角色特色。
"""
    # 按需补充领域背景文档
    if rag_context:
        sys_prompt += f"\n背景知识资料（请巧妙利用下面提供的技术指标结合你的痛点对销售人员进行反问和抬杠即可，不要直接大段复述）：\n{rag_context}\n"
        
    sys_message = SystemMessage(content=sys_prompt)
    
    # 构建包含最新System约束指令+过往上下文对话的输入流
    msgs = [sys_message] + state["messages"]
    
    # 触发大模型生成
    resp = await cloud_llm.ainvoke(msgs)
    
    # 将此轮模型的输出直接放回 State 中暂存，待上游处理
    state["messages"].append(resp)
    return state

# ==========================================
# 4. 连边(Edges) 条件流动判定
# ==========================================
def should_retrieve(state: AgentState) -> Literal["rag_node", "generator_node"]:
    """条件流向判定器"""
    return "rag_node" if state.get("needs_rag", False) else "generator_node"

# ==========================================
# 5. 生成结构流执行图 (Workflow Map)
# ==========================================
workflow = StateGraph(AgentState)

# 注册全部环节
workflow.add_node("router_node", router_node)
workflow.add_node("rag_node", rag_node)
workflow.add_node("generator_node", generator_node)

# 设置图流入口点必定指向路由意图器
workflow.set_entry_point("router_node")

# 让路由根据意图指引向下：如果命中复杂探盘流则开启RAG
workflow.add_conditional_edges("router_node", should_retrieve)

# 无论是通过哪一条支路都会汇聚回到 Generator (大模型回答) 环节进而结束此图状态
workflow.add_edge("rag_node", "generator_node")
workflow.add_edge("generator_node", END)

# 编译成单例模型以便内存复用机制加速
agent_app = workflow.compile()

# ==========================================
# 6. 对外暴露的异步封装入口函数
# ==========================================
async def process_turn(
    user_input: str, 
    session_id: str, 
    history: List[Dict[str, str]],
    current_stage: str = "开场",
    customer_profile: Dict[str, Any] = None,
    websocket=None
) -> tuple[str, str]:
    """
    处理一轮对话的主入口函数
    :param user_input: 用户本轮对话的内容
    :param session_id: 唯一追踪标记符
    :param history: 阶段一 Redis中查询历史上下文字典数组的简化回传格式 
    :param current_stage: 从 Redis session state 中读取的当前阶段（跨回合持久化）
    :param customer_profile: 从 Redis session state 中读取的客户人设
    :param websocket: FastAPI 的 Socket句柄（若传值则开启流式监听打印并回传流式片段）
    :return: (full_response, updated_stage) 完整回复文本 + 更新后的销售阶段
    """
    
    if customer_profile is None:
        customer_profile = {"role": "技术总监", "pain_point": "对异构系统的兼容性和系统高可用扩展极度敏感"}
    
    # 转化为原生的 Lanchain 形式对象信息表
    lc_messages = []
    for h in history:
        if h["role"] == "user":
            lc_messages.append(HumanMessage(content=h["content"]))
        else:
            lc_messages.append(AIMessage(content=h["content"]))
            
    # 追加最新消息
    lc_messages.append(HumanMessage(content=user_input))
    
    # 挂载结构声明初始数据注入状态图——stage 和 profile 从外部传入，不再硬编码
    initial_state = {
        "messages": lc_messages,
        "current_stage": current_stage,
        "customer_profile": customer_profile,
        "rag_context": "",
        "intent_reason": "",
        "needs_rag": False
    }

    full_response = ""
    updated_stage = current_stage  # 默认不变
    
    if websocket:
        # LangGraph V2 中对于中间节点的模型使用流式输出需要通过流式溯源监听到
        # `on_chat_model_stream` 事件中去解包实现快速回写。
        async for event in agent_app.astream_events(initial_state, version="v2"):
            kind = event["event"]
            if kind == "on_chat_model_stream":
                chunk_data = event["data"]["chunk"].content
                if chunk_data:
                    full_response += chunk_data
                    await websocket.send_text(json.dumps({
                        "type": "stream",
                        "content": chunk_data
                    }, ensure_ascii=False))
            # 捕获 LangGraph 图执行结束事件，提取 Router 更新后的阶段
            elif kind == "on_chain_end" and event.get("name") == "LangGraph":
                final_output = event.get("data", {}).get("output", {})
                if isinstance(final_output, dict):
                    updated_stage = final_output.get("current_stage", current_stage)
                    
        # 关闭当前回答并进行末尾切片符传递
        await websocket.send_text(json.dumps({"type": "end"}))
    else:
        # 同步等待全量模式情况备选项（测试支持等）
        final_state = await agent_app.ainvoke(initial_state)
        full_response = final_state["messages"][-1].content
        updated_stage = final_state.get("current_stage", current_stage)
        
    return full_response, updated_stage
