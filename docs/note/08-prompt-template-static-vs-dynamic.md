# Prompt 模板：静态文件 vs 动态模板

## 结论
- 固定角色、业务规则、拒答策略、长系统提示词：优先写在 `.txt` 文件中，通过 `PromptTemplate.from_file` 读取，方便修改与版本对比。
- 需要注入历史对话、用户问题、检索文档片段、Few-shot 示例列表时：使用 `ChatPromptTemplate`、`MessagesPlaceholder` 或 `FewShotPromptTemplate` 动态拼装。
- 实际项目采用混合方式：静态规则放文件，动态上下文用代码占位符注入。

## 对比
| 方式 | 优点 | 适用场景 |
|----------|---------------------------------------|------------------------------------|
| 静态 txt | 直观、好改、无需改代码、diff 清晰        | 系统角色、规则、长说明               |
| 动态模板  | 可自动注入变量、历史、检索结果、样例列表  | 多轮对话、RAG 上下文、Few-shot 示例  |

## 当前项目做法
- 系统提示词、规则：`prompt_template_system.txt`
- 用户模板：`prompt_template_user.txt`
- 历史对话：`MessagesPlaceholder("history")`
- 用户问题：`{query}`
- 后续 RAG：检索到的文档片段用 `{context}` 或消息占位符动态注入

## 注意
- 静态 txt 中若写 JSON 示例的大括号，要转义为 `{{}}`。
- 动态模板的变量名必须与 `invoke` 传入的 key 一致。
- 修改 Prompt 做 A/B 测试时，要隔离历史会话，避免旧上下文污染结果。
