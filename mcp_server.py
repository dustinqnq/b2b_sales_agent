import os
import json
import base64
import io
import asyncio
from typing import Dict, Any

from mcp.server.fastmcp import FastMCP
import redis.asyncio as aioredis
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import JsonOutputParser

import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 配置与初始化
# ==========================================
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

# 云端 32B 大模型实例，用于评估生成
eval_llm = ChatOpenAI(
    base_url="https://api.deepseek.com/v1",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    model="deepseek-chat",
    temperature=0.2
)

# 初始化 MCP Server
mcp = FastMCP("B2B_Sales_Evaluation_Server")

# ==========================================
# 工具 1：话术评审
# ==========================================
@mcp.tool()
async def evaluate_sales_performance(session_id: str) -> str:
    """
    提取 Redis 中的完整对话记录，根据六个维度对话术进行评审打分（1-10分），并给出建议。
    返回结构化的 JSON 字符串（包含六维度的独立打分与文字建议）。
    """
    # 短期建立 Redis 连接以获取对练的历史缓存
    redis_client = aioredis.from_url(REDIS_URL, decode_responses=True)
    try:
        key = f"session:{session_id}:messages"
        messages_raw = await redis_client.lrange(key, 0, -1)
        if not messages_raw:
            return json.dumps({"error": f"未能找到会话 ID 为 {session_id} 的聊天记录。"})
            
        history = [json.loads(msg) for msg in messages_raw]
        
        # 格式化编排对话，让模型能理解上下文阵营
        transcript = ""
        for idx, h in enumerate(history):
            role_name = "我的销售表现(User)" if h["role"] == "user" else "客户反馈(Assistant)"
            transcript += f"[{idx+1}] {role_name}: {h['content']}\n"
            
        prompt = f"""你是一个高级的 B2B 销售教练。请对下面的一场对练录音进行评估打分。
评估对象为“我的销售表现(User)”。请根据给出的六个重要维度打分（1-10分的整数）：
亲和力(affinity)、专业度(professionalism)、抗压能力(resilience)、需求探寻(needs_exploration)、异议处理(objection_handling)、逼单技巧(closing)。
并在最后给出一小段专业的改进建议（improvement_advice）。

[对话记录]
{transcript}

请强制输出合法的 JSON，结构要求必须如下：
{{
    "scores": {{
        "affinity": 8,
        "professionalism": 7,
        "resilience": 6,
        "needs_exploration": 8,
        "objection_handling": 7,
        "closing": 5
    }},
    "improvement_advice": "此处的综合一句话改进建议..."
}}
"""
        # 调用大模型执行审查
        resp = await eval_llm.ainvoke([HumanMessage(content=prompt)])
        
        # Json 解析对齐
        parser = JsonOutputParser()
        result = parser.parse(resp.content)
        
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"评估过程中产生异常: {str(e)}"}, ensure_ascii=False)
    finally:
        await redis_client.close()


# ==========================================
# 工具 2：雷达图生成
# ==========================================
@mcp.tool()
def generate_radar_chart(evaluation_json: str) -> str:
    """
    根据 evaluate_sales_performance 工具返回的 JSON 分数结果，绘制评估指标雷达图。
    返回符合 dataURI 规范的 Base64 格式图片字符串。
    """
    try:
        data = json.loads(evaluation_json)
        if "scores" not in data:
            return "错误: 输入的数据不符合规范结构，缺少 'scores'。"
            
        scores = data["scores"]
        
        # 汉化雷达图坐标及数据获取顺序
        labels = ['亲和力', '专业度', '抗压能力', '需求探寻', '异议处理', '逼单技巧']
        keys = ['affinity', 'professionalism', 'resilience', 'needs_exploration', 'objection_handling', 'closing']
        
        values = [scores.get(k, 0) for k in keys]
        values.append(values[0])  # 用于绘制闭合多边形连接头尾
        
        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
        angles.append(angles[0])
        
        # 使 Matplotlib 支持中文字体显示（若在云端可配置其它开源中文字体，本地用这几套容灾兼容）
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Tahoma', 'sans-serif']
        plt.rcParams['axes.unicode_minus'] = False

        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
        ax.plot(angles, values, color='#1f77b4', linewidth=2, linestyle='solid')
        # 区域填充涂色
        ax.fill(angles, values, color='#1f77b4', alpha=0.25)
        
        ax.set_ylim(0, 10)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, size=11)
        ax.set_title("B2B 销售六维能力雷达图", size=15, color='black', y=1.1)

        # 把图片字节流直接写在内存不用落盘
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', bbox_inches='tight')
        buffer.seek(0)
        
        image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
        plt.close()
        
        return f"data:image/png;base64,{image_base64}"
    except Exception as e:
        return f"生成雷达图出现异常: {str(e)}"

# ==========================================
# 入口点：运行 MCP stdio 传输服务
# ==========================================
if __name__ == "__main__":
    # 以标准输入/输出流的方式启动，适配 MCP 进程托管或 npx 巡检工具触发通讯
    mcp.run(transport='stdio')