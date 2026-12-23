# shangce-commerce-agent

商策 · 电商经营洞察 Agent。面向商品、订单和评价数据，提供自然语言查询、经营分析和问题诊断。

## 功能

- 经营概览：销售指标、订单趋势、评分分布和低分商品。
- 自然语言查询：NL2SQL、销售汇总、表格展示。
- 反馈检索：向量与 BM25 混合检索，可选重排和评价图片分析。
- 诊断处理：人工确认后生成报告、站内预警和商品复核标记。
- 运行记录：步骤耗时、用户反馈、token 用量和费用估算。

技术栈：Vue 3、Element Plus、ECharts、FastAPI、MySQL、LangGraph、MCP、Chroma。

## 启动

环境：Python、MySQL 8、Node.js 22.18+（22.x）或24.12+。

新建演示库，导入 `sql/ecom-analysis-agent.sql`。脚本含删表语句，仅用于空库。种子账号已脱敏且不能登录，请注册自己的账号；需要管理员时，由数据库管理员将该账号的 `users.role` 设为 `admin`。

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

填写数据库、JWT 及模型配置。`QUERY_DATABASE_URL` 使用只读账号；语义检索需配置向量服务并建立索引。完整配置见 `backend/.env.example`。

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

另开终端进入 `frontend`：

```powershell
npm ci
npm run dev
```

前端地址：[http://localhost:5173](http://localhost:5173)；接口文档：[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)。

## 测试

后端101项离线回归、前端4项测试及构建通过；另在66＋20条演示／合成文本、22个查询上对比BM25、向量、RRF和重排。本轮重排未普遍优于BM25，测试结果仅代表本地样例。

仓库保留测试代码与演示数据，不包含测试报告、原始调用记录和本地索引。目前仅本人自测。
