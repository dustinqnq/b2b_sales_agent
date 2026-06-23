# B2B 销售智能代理系统

一个基于 LangGraph 和 LLM 的 B2B 销售对话代理，支持多轮对话、销售阶段管理、和客户人设刻画。系统集成了 RAG（检索增强生成）能力，可实现基于知识库的智能回复。

## 🎯 核心功能

- **多轮对话管理**：基于 Redis 的滑动窗口策略，保持最近 6 轮对话上下文
- **销售阶段追踪**：自动识别和转换销售阶段（开场 → 探需 → 抗拒 → 逼单）
- **客户人设刻画**：动态学习客户角色和痛点，提供个性化话术
- **RAG 能力**：集成 Qdrant 向量数据库，支持文档检索和增强回复
- **流式输出**：WebSocket 实时推送 Agent 回复，支持前端实时展示
- **MCP 工具集成**：扩展工具评审和话术评估能力

## 📋 前置条件

- Python 3.9+
- Node.js 16+
- Redis（消息和状态存储）
- Qdrant（向量数据库）
- API 密钥：DeepSeek API（云端大模型）

## 🚀 快速开始

### 1. 环境配置

```bash
# 克隆项目
git clone <repository-url>
cd b2b_sales_agent

# 复制环境变量模板
cp .env.example .env

# 编辑 .env，填入实际的 API 密钥
nano .env
```

`.env` 配置示例：
```env
DEEPSEEK_API_KEY=sk-xxx...
REDIS_URL=redis://localhost:6379
QDRANT_URL=http://localhost:6333
```

### 2. 后端服务部署

```bash
# 创建虚拟环境
python3 -m venv venv
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt

# 启动后端服务（FastAPI + WebSocket）
python main.py
```

后端将运行在 `http://0.0.0.0:8000`

### 3. 前端应用部署

```bash
cd frontend

# 安装前端依赖
npm install

# 启动开发服务器
npm run dev
```

前端将运行在 `http://localhost:3000`

### 4. 依赖服务启动

#### Redis
```bash
# macOS (使用 brew)
brew services start redis

# 或使用 Docker
docker run -d -p 6379:6379 redis:latest
```

#### Qdrant
```bash
# 使用 Docker
docker run -d -p 6333:6333 \
  -e QDRANT_API_KEY=<your-key> \
  qdrant/qdrant:latest
```

或访问 [Qdrant 官方文档](https://qdrant.tech/documentation/quick-start/) 了解其他部署方式。

## 📁 项目结构

```
b2b_sales_agent/
├── main.py                 # FastAPI 应用入口，WebSocket 聊天接口
├── agent_graph.py          # LangGraph 状态机，处理销售对话流程
├── mcp_server.py           # MCP 服务器，提供工具评审和回复评估
├── rag_pipeline.py         # RAG 流程，向量数据库初始化与检索
├── requirements.txt        # Python 依赖
├── .env.example            # 环境变量模板
├── .gitignore              # Git 忽略规则
├── requirement.md          # 需求文档（不上传）
├── frontend/
│   ├── package.json        # Node.js 依赖
│   ├── next.config.ts      # Next.js 配置
│   ├── tailwind.config.ts  # Tailwind CSS 配置
│   ├── app/
│   │   ├── layout.tsx      # 应用布局
│   │   ├── page.tsx        # 主页面
│   │   └── globals.css     # 全局样式
│   └── public/             # 静态资源
├── rag/                    # RAG 相关资源（向量数据、文档等）
└── README.md               # 本文件
```

## 🔧 核心模块说明

### main.py - FastAPI 应用
- **WebSocket 接口** (`/ws/chat`)：处理实时聊天连接
- **Redis 集成**：管理会话消息和销售状态
- **连接管理**：支持多会话并发

### agent_graph.py - 对话代理
- **LangGraph 状态机**：定义销售对话流程
- **路由判定**：使用本地 LLM 快速路由用户意图
- **生成回复**：使用云端大模型生成高质量话术

### rag_pipeline.py - 知识检索
- **向量化**：将文档转换为向量存储到 Qdrant
- **检索增强**：根据用户输入检索相关文档
- **上下文注入**：将检索结果注入 Prompt

### mcp_server.py - MCP 工具服务
- **话术评审**：对生成的回复进行评分
- **阶段评估**：判断当前是否应该转入下一销售阶段
- **工具扩展**：通过 MCP 接口提供可插拔的评估工具

## 💬 使用流程

### 1. 启动所有服务
```bash
# Terminal 1: Redis
redis-server

# Terminal 2: 后端服务
python main.py

# Terminal 3: 前端应用
cd frontend && npm run dev
```

### 2. 在前端进行对话
1. 打开浏览器访问 `http://localhost:3000`
2. 输入唯一的 `session_id`（用于区分不同对话会话）
3. 开始与销售代理进行多轮对话
4. 观察左侧栏的销售阶段自动变化

### 3. API 调用示例

#### WebSocket 连接
```javascript
const socket = new WebSocket('ws://localhost:8000/ws/chat');

// 发送消息
socket.send(JSON.stringify({
  session_id: 'user123',
  content: '你们的产品可以帮助我们提高系统的可用性吗？'
}));

// 接收流式回复
socket.onmessage = (event) => {
  const data = JSON.parse(event.data);
  if (data.type === 'stream') {
    console.log('Agent 说:', data.content);
  } else if (data.type === 'stage_update') {
    console.log('当前阶段:', data.stage);
  }
};
```

## 🔐 安全说明

- **API 密钥**：所有敏感信息都在 `.env` 文件中配置，**不要上传到 GitHub**
- **环境变量**：使用 `.env` 文件管理，`.gitignore` 已配置排除
- **会话隔离**：每个会话通过 `session_id` 隔离，Redis key 使用前缀防冲突

## 📚 技术栈

### 后端
- **FastAPI**：Web 框架
- **LangGraph**：Agent 状态机编排
- **LangChain**：LLM 集成和工具调用
- **Redis**：会话状态和消息存储
- **Qdrant**：向量数据库
- **MCP**：工具扩展协议

### 前端
- **Next.js**：React 框架
- **TypeScript**：类型检查
- **Tailwind CSS**：样式框架
- **WebSocket**：实时通信

## 🛠️ 常见问题

### Q: Redis 连接失败
**A:** 确保 Redis 服务已启动，检查 `REDIS_URL` 环境变量配置是否正确。

```bash
redis-cli ping  # 应返回 PONG
```

### Q: Qdrant 连接失败
**A:** 确保 Qdrant 服务已启动，检查 `QDRANT_URL` 是否可访问。

```bash
curl http://localhost:6333/health  # 检查健康状态
```

### Q: API 密钥无效
**A:** 检查 `DEEPSEEK_API_KEY` 是否正确填入 `.env` 文件。

```bash
# 在 Python 中验证
import os
print(os.getenv("DEEPSEEK_API_KEY"))
```

### Q: WebSocket 连接中断
**A:** 检查网络连接和防火墙设置，确保 `8000` 端口未被占用。

## 📖 进阶配置

### 调整销售对话策略

编辑 [agent_graph.py](agent_graph.py) 中的提示词：
- 修改 `SYSTEM_PROMPT` 改变 Agent 的销售风格
- 调整温度参数影响生成的多样性

### 自定义知识库

1. 在 `rag/` 目录放置 Markdown 文档
2. 运行 RAG 初始化脚本将文档向量化
3. Agent 会自动检索相关文档辅助回复

### 扩展 MCP 工具

在 [mcp_server.py](mcp_server.py) 中：
```python
@mcp.tool()
def your_custom_tool(input: str) -> str:
    # 实现自定义工具
    return "result"
```

## 📞 支持

如有问题，请：
1. 检查 `.env` 配置是否完整
2. 查看服务日志输出
3. 确保所有依赖服务正常运行

## 📝 许可证

MIT License

---

**最后更新**：2026-06-23
