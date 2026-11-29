# Sampler 权重路径复核（2026-11-29）

> 起因：换了一把新的 PyTRiO API Key，需要确认表单里的
> 「完整 Sampler 权重路径」是否还成立、是否需要更换。
>
> 结论：**不需要更换。** 路径有效，且与用哪把 Key 无关。

## 1. 要回答的问题

| # | 问题 | 答案 |
|---|---|---|
| 1 | 新 Key 能不能用？ | ✅ 能，与旧 Key 权限相同 |
| 2 | `trio://run_7yqgoj5be2n0/sampler_weights/planner-27b-sft-v1` 还在吗？ | ✅ 在 |
| 3 | 换 Key 后要不要改表单里的权重路径？ | ❌ 不用改 |
| 4 | 之前文档里"路径已 404"的结论对吗？ | ❌ 那是探测端点用错了 |

## 2. 之前为什么会误判

`docs/PLATFORM_RUN_20261124_V8_FAILURE.md` 记录本地探测返回
`model_not_found`（HTTP 404），并推断权重已被清理。

那个探测用的是 `/api/models/<路径>` 这一类**控制面**端点。该端点只列
**基础模型**，不解析 `trio://` 路径 —— 所以**任何** Sampler 路径在它上面
都必然 404，与权重是否还在无关。

平台真正调模型走的是 **OpenAI 兼容端点**：

```
POST https://pytrio.com/api/openai/v1/chat/completions
{"model": "trio://run_7yqgoj5be2n0/sampler_weights/planner-27b-sft-v1", ...}
```

用正确的端点复测，路径完全可用。

## 3. 复测方法

`tools/check_sampler_path.py` 用两把 Key 各跑一遍同样的请求，对比：

1. OpenAI 兼容端点返回的 `model` 字段 —— 即实际命中的 checkpoint；
2. 在 **Harness 自己的决策提示词**上的输出 —— 这是唯一有意义的判据，
   因为正式评测跑的就是这个提示词。

## 4. 实测结果

### 4.1 两把 Key 命中同一个 checkpoint

| Key | OpenAI 兼容端点 | 命中的 checkpoint |
|---|---|---|
| 旧 `trio_4p7Nl7j…` | ✅ 200 | `ckpt_etur58y3434n@0` |
| 新 `trio_38GR1Gr5m…` | ✅ 200 | `ckpt_etur58y3434n@0` |

两把 Key 的基础模型列表也完全相同：
`Qwen/Qwen3.5-4B`、`Qwen/Qwen3.5-4B:peft:256k`、`Qwen/Qwen3.8-27B`。

`/api/models` 这个端点对两把 Key 都返回 3 个基础模型、**没有**任何
`trio://` 条目 —— 这正是当初误判的来源。

### 4.2 Sampler 确实在服务 SFT 权重

在 Harness 的真实决策提示词（`harness/llm.py` 的 `SYSTEM_PROMPT` +
`USER_TEMPLATE`）上，max_tokens = 900：

| 模型 | 输出 | JSON 合法 | 动作 | token |
|---|---|:-:|---|---|
| **Sampler** `trio://…planner-27b-sft-v1` | `{"action":"adapt"}` | ✅ | `adapt` | completion 520，reasoning 1958 字符 |
| 基础模型 `Qwen/Qwen3.8-27B` | **空** | ❌ | — | 900 token 全耗在 reasoning |

这条对照就是 SFT 训练目标的直接复现：

| 指标 | 基座 27B | SFT 27B |
|---|---:|---:|
| JSON 解析率 | 100%（56 条留出集，短题） | 100% |
| 动作一致率 | 69.6% | **94.6%** |
| 覆盖动作数 | 5 / 6 | **6 / 6** |

在长提示词 + 大 token 预算下，基座把预算烧完却没吐出正文，SFT 权重
稳定给出合法 JSON —— 这正是微调要买到的东西。

> 顺带说明：`/api/openai/v1/chat/completions` 的响应里，
> `choices[0].message.content` 为空而 `message.reasoning` 有内容，
> 说明 27B 先出思维链再出正文。`max_tokens` 给小了正文就会被挤掉。
> 这与 `docs/PLATFORM_RUN_20261124_V8_FAILURE.md` 记录的"慢到 504"是同一
> 现象的两面：**上游 27B 单次响应 141~825 秒**，正式评测期间仍需留意
> 网关超时。

## 5. 结论与建议

1. **表单里的权重路径保持不变**：
   `trio://run_7yqgoj5be2n0/sampler_weights/planner-27b-sft-v1`
2. **新 Key 可以直接用**，也可以继续用旧 Key。表单密钥栏填任一把都行。
3. `trio://` 路径绑定的是**训练运行 `run_7yqgoj5be2n0` 的权重产物**，
   不是凭据。换 Key 不会让路径失效；只有 PyTRiO 侧真的清理了该运行的
   权重产物时路径才会失效 —— 那时要在平台上重跑微调并保存，得到
   **新的** `trio://` 路径，仍然不是换 Key。
4. 若评测当天怀疑路径失效，用下面的命令现场复核（只读，不耗配额）：

   ```powershell
   .venv\Scripts\python.exe tools/check_sampler_path.py
   ```

## 6. 本次复核的边界

- 复测在**本地**完成，用的是用户提供的两把 Key；没有在评测平台上
  发起任何正式评测（3 次额度仍然全部保留）。
- 控制面端点（workspace、billing、runs 列表）对两把 Key 都返回 401，
  所以**没有**核到"权重是否仍在被托管"这一层。OpenAI 兼容端点能命中
  checkpoint，本身就是托管仍然存在的证据。
- 两次请求用的是同一段提示词与同一份采样参数（temperature 0），
  两次的输出与 token 数几乎一致（520 / 519），说明服务是确定的。
