# 参考实现对照：ApevonScience 0.6.1

本文记录本工程从 ApevonScience 桌面科研助手（逆向包 `AI4S_reverse.7z`，含 32KB 逆向报告与
22 份原始提示词）借鉴了哪些机制、落地在哪个文件、以及哪些没有采纳。

原则：借机制，不抄文案。凡是与本工程「零编造、有声音、可核对」三条底线冲突的做法，
一律不做——即使它能显得更像成品。

---

## 一、被借鉴的四层结构

Apevon 的编排不在单一进程里，而是四层叠加。本工程只保留其中与本工程目标相关的三层，
落点如下：

| 原层 | 原载体 | 本工程落点 | 说明 |
|---|---|---|---|
| L1 主机层 | `osd`（项目/会话/运行记录/权限审批） | `web/app.py` + `engine/assistant.py` | 会话、计划审批、运行记录 |
| L2 运行时层 | `opencode`（agent 注册、`task` 子会话） | `engine/reviewer.py` + `agents/*.py` | 只读审查官；阶段式 agent（非子会话） |
| L3 插件层 | `goal-plugin` / `header-plugin` | `engine/goal.py` | 目标状态机与完成审计 |
| L4 技能层 | `skills*/SKILL.md`（19 个） | `skills/*/SKILL.md`（4 个） | 判定清单以 Markdown 落地 |

**没有采纳 K 层「header-plugin 身份改写」**。原实现会让模型否认自己的底层厂商与模型 ID，
并要求「绝不提及 OpenCode」。这属于对使用者的隐瞒，与本工程「不静默、不装」的底线相悖，
故整层不做。

**没有采纳「AC 协议外部代理接入」**与「浏览器租约隔离」：前者对单机论文流水线没有收益，
后者的对象（浏览器自动化）本工程不使用。

---

## 二、reviewer：只读审查官

原文位置：`profile/agent/reviewer.md`（90 行）+ `profile/command/science-review.md`。

原文的六条硬规则，逐条落地情况：

| 原文规则 | 本工程实现 |
|---|---|
| Read only（只读，不重跑分析去「修好」） | `engine/reviewer.py` 只写 `08_review.json`，不改任何产物 |
| Evidence or silence（每条发现点名文件与具体值） | `_validate()` 用正则校验 evidence 必须含 `.md/.py/.json/第N章/表N/行N` 等锚点，无锚点即丢弃并记账 |
| No flattery, no padding | findings 为空时不写「一切正常」，只写查了什么 |
| Bounded（最多 8 条，最严重的在前） | `MAX_FINDINGS = 8`，按 error > warn > ok 排序后截断 |
| temperature 0.1 | `chat_text(..., temperature=0.1)` |
| note 不得声称无错 | 正则命中「没有任何问题/完全正确/无懈可击」即替换为固定措辞 |

**本工程的增强（原文没有）**：确定性预检放在模型之前。理由很实在——引用编号越界、
正文小数能否在实验产物里找到同一个值、图是否比代码旧、样本量是否与指纹一致，
这些都是能机械算出来的，让模型去「猜」既贵又不可靠。预检结论与模型发现合并后统一排序，
模型不可用时审查仍然有结论（只是明确标注「未做内容审查」）。

预检遇到过的两次误报，都已经修正，并写成测试：
- 封面与诚信声明里的「学院：＿＿＿」是排版横线，不是待填占位符；
- 「图 5-1」是章节式图号，不是「图 5」缺一张。

误报比漏报更毁信任：一道永远亮红灯的检查，人很快就会学会忽略它。

---

## 三、goal：目标状态机

原文位置：`goal-plugin/goal-plugin.server.js` 第 47180–47307 行（作者代码区）。

原实现的三条防自欺规则，落地为：

**1. 目标不许缩水（Fidelity）**
原文：「不许因为某个更小、更安全、更好通过检查的版本更容易交差就换成它」。
本工程：objective 创建后不可被后续轮次改写；要改必须走 `update` 并留痕于 history。

**2. 完成必须有证据（Completion audit）**
原文：「不确定、缺证据、间接证据、覆盖不足，一律算未完成」。
本工程：`audit_complete()` 要求每条判据映射到 `{"criterion","proof","paths"}`，
且 `paths` 里点名的文件必须真实存在。假一条、少一条，都判未完成。
这条比原文更进一步：原文靠模型自觉，本工程用文件系统校验。

**3. 遇难不算受阻（Blocked audit）**
原文：「不要因为难、慢、不确定、还没做完就声称受阻」。
本工程：`record_turn()` 用「token 增量 < 50 且无新产物」判定无进展，连续 2 轮即 `unmet`，
并写明「需要人给出新方向或新数据」。这样既不空转烧钱，也不把「难」伪装成「不可能」。

**默认值与原文一致**：`maxAutoTurns=25`、`maxNoProgressTurns=2`、
`noProgressTokenThreshold=50`、`checkpoints≤8`、`history≤50`、`checkpoint` 字符上限 280。

**没采纳 `planModeReminder` 与 `compactionContext`**：本工程没有 plan/build 双模式，
也没有跨轮上下文压缩（每轮从磁盘产物重建上下文）。这两段提示词因此没有对象。

---

## 四、技能层：判定清单不写进代码

原文位置：`skills-core/` 下 13 个技能（traceability-review、stats-integrity、domain-check、
figure-provenance、reproducible-research 等），每个是一份 `SKILL.md`，带判定词表。

本工程落地 4 份，理由：这四类覆盖了论文类产物最常见的假结论。

| 技能 | 要回答的问题 | 判定词表 |
|---|---|---|
| `traceability-review` | 每个数字能不能追回某次真实运行 | citation / number / figure |
| `stats-integrity` | 统计结论有没有说过头 | number / domain |
| `domain-check` | 代码跑通了，但算的东西在领域里成立吗 | domain / number |
| `reproducible-research` | 换台干净机器能不能跑出同一批数字 | domain / number |

`engine/reviewer.py` 的 `load_skills()` 扫描目录拼进系统提示。**改判定口径就改 Markdown，
不动代码**——这是技能层存在的唯一理由。没有采纳 figure-provenance 与
citation-reviewer 的独立实现，因为它们的内容已并入上述四份。

---

## 五、前端：把审查意见做成卡片

原文位置：`osd` 前端 `EF="reviewer"` 与 `Lye` 触发条件，结果正则
`` ```review\n([\s\S]*?)\n``` `` 解析成卡片，按 level 排序、可 dismiss。

本工程 `web/collab.html`：
- 三栏（会话/目标、对话流、执行轨迹与产物），对应原文的 session / run / subagents 面板分工；
- 审查卡按 error / warn / ok 排序，点条目展开 evidence（原文是可 dismiss，本工程是折叠）；
- 计划卡标注来源的三档，`deterministic-draft` 用琥珀色警示——原文没有这个概念，
  它是本工程「不替模型撒谎」的直接产物。

**没有采纳的 UI 元素**：subagent 活动树（本工程没有 `task` 子会话）、
权限审批弹窗（本工程是计划级审批，不是逐工具审批）、ACP 外部代理列表。

---

## 六、与原文的四处关键差异

| 方面 | ApevonScience | 本工程 | 原因 |
|---|---|---|---|
| 子代理 | `task` 子会话，一层嵌套，上下文隔离 | 无子会话，阶段式 agent 串行 | 论文流水线的瓶颈在素材厚度，不在并行度；加了并行也只是同一批数字换十种说法 |
| 审查触发 | 本轮有文件改动 + 开关打开 + 存在 reviewer | 手动点「跑一次审查」，或流水线结束提示 | 论文一次生成 15 分钟，自动触发会把审查成本翻倍且没有必要 |
| 身份改写 | 改写系统提示，让模型否认底层厂商 | 不做 | 对使用者隐瞒，与本工程底线冲突 |
| 成品标志 | `results.json` 的 `simulated` 标志贯穿全链 | 无 simulated 路径，所有数字来自真实运行 | 本工程不提供模拟数据，也就不需要这个标志 |

---

## 七、引用与出处

- 逆向报告：`AI4S_reverse.7z` → `docs/ApevonScience_0.6.1_逆向报告.md`（32KB，13 节）
- 原始提示词：`prompts/` 下 22 份（reviewer、goal 四段、plan-exit、question、技能清单等）
- 本工程对应实现：`engine/reviewer.py`、`engine/goal.py`、`skills/`、`web/collab.html`、
  `AGENTS.md`
- 回归测试：`tests/test_regression.py` 里 `TestReviewerContract`、`TestGoalStateMachine`、
  `TestImportanceAgreement` 三组共 18 个用例
