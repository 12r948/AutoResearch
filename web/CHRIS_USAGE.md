1. 在项目根目录分别运行 `python web/app.py` 和 `python web/lit_chat.py`；本机可将 `python` 替换为 `D:\python\python.exe`。
2. 打开 http://127.0.0.1:5000，点击右下角 Chris。它只出现在自动研究页，优先读取 `window.state.dir`，再回退到目录输入框和 URL 的 `dir`；每 3 秒同步，手改 Chris 目录后停止自动覆盖。科研助理页不加载 Chris。
3. 使用自动检索、逐行粘贴或上传 `.bib` 合并题录；可编辑所有字段、增删、全选/反选，再确认选中文献并应用预览。
4. 中文检索、逐篇阅读与自然语言修改复用项目 LLM，请在项目已有 `.env` / 环境变量中配置接口、Key 和模型；元数据导入无需 Key。
5. 在对话或「阶段与修改」中预览/应用/撤销；改产物前停下外部同目录流水线。主页面通过同源 `/chris_mascot.js`、`/chris_mascot.css`、`/mascot.png` 和 `/api/chris/*` 转发到本机 5078，保留服务注入的 token；服务未启动时显示「Chris 未连接」。
