# MiniCPMV 接入 vLLM Transformers Backend Roadmap

## 目标

目标是让 MiniCPMV 在 vLLM 中除了现有 native `model_executor/models/minicpmv.py` 执行路径之外，还能支持 `model_impl="transformers"` 的执行方式。

本次改造不追求一开始就覆盖全部能力，优先级如下：

1. 先跑通图片多模态推理。
2. 再补齐与 vLLM transformers backend 的输入处理适配。
3. 最后再考虑 TP、PP、视频输入等增强能力。

## 当前现状

### 已具备的基础

1. 模型目录已经具备 HF custom model 的基本结构。
2. `config.json` 已包含 `auto_map.AutoConfig`、`auto_map.AutoModel`、`auto_map.AutoModelForCausalLM`。
3. MiniCPMV 目前已有一套完整的 vLLM native 实现，位于 `model_executor/models/minicpmv.py`。
4. MiniCPMV 目前已有自己的 HF processor / image processor / tokenizer 适配实现。

### 当前主要阻塞

1. HF remote-code 的 `MiniCPMV` 还没有明确按 transformers attention backend 兼容方式组织。
2. 视觉塔 `modeling_navit_siglip.py` 仍在直接使用 eager / flash attention 路径，没有切到 `ALL_ATTENTION_FUNCTIONS` 体系。
3. MiniCPMV 当前 processor 输出的是 `image_bound`、`tgt_sizes`、`temporal_ids` 这类模型私有字段，不符合 vLLM 通用 `TransformersMultiModalForCausalLM` 的输入假设。
4. 如果直接走 vLLM 当前通用的 transformers multimodal wrapper，大概率会在 multimodal processor 层卡住。

## 总体策略

总体上有两条路线。

### 路线 A: 强行适配通用 transformers multimodal wrapper

把 MiniCPMV 的 HF model 和 processor 改造成完全符合 vLLM 通用 transformers backend 的约定。

优点：

1. 与 vLLM 现有通用路径一致。
2. 后续维护成本理论上更低。

缺点：

1. 需要较大改动 MiniCPMV 的 processor 协议。
2. 对现有 HF remote-code 的入侵较强。
3. 视频 / temporal 相关输入不一定能自然兼容。

### 路线 B: 新增 MiniCPMV 专用 transformers backend wrapper

保留 HF model 作为底层执行体，但在 vLLM 侧新增一个 MiniCPMV 专用 wrapper，复用已有 `model_executor/models/minicpmv.py` 中的 multimodal processor 逻辑，而不是直接走通用 `TransformersMultiModalForCausalLM`。

优点：

1. 更贴合当前代码结构。
2. 能最大化复用已有 MiniCPMV native 路径中的输入处理经验。
3. 风险更可控，适合先快速落地。

缺点：

1. 需要在 vLLM transformers backend 分派逻辑里做 architecture-specific 处理。
2. 会比完全通用路径多一层定制维护。

## 推荐方案

推荐优先采用路线 B。

原因：

1. 当前最大障碍不是 `AutoModel` 加载，而是 multimodal processor 协议不一致。
2. MiniCPMV 已有 native 实现和成熟的输入处理逻辑，直接复用比重写 processor 更稳。
3. 先做 MiniCPMV 专用 wrapper，后续如果需要，再逐步收敛到通用 multimodal wrapper。

## 分阶段计划

## Phase 1: 让 HF MiniCPMV 本体满足 backend compatibility 最低要求

目标：让 vLLM 在尝试 `model_impl="transformers"` 时，不会在 `is_backend_compatible()` 阶段直接失败。

计划项：

1. 检查并补齐 `MiniCPMVPreTrainedModel` / `MiniCPMV` 上的 `_supports_attention_backend = True`。
2. 梳理 `MiniCPMV.forward(...)` 的参数透传，确保 `**kwargs` 能一直传递到真实 attention 调用链。
3. 检查文本 backbone 是否已经天然兼容，因为当前 `self.llm` 是 `Qwen3ForCausalLM`，文本部分大概率问题不大。
4. 明确视觉塔是否也需要被 backend compatibility 检查覆盖，如果会覆盖，则必须同步改视觉 attention。

验收标准：

1. vLLM 通过 `AutoModel` 动态加载到 `MiniCPMV` 类。
2. 不再因为 `is_backend_compatible()` 报不兼容。

## Phase 2: 改造视觉塔 attention 以兼容 vLLM attention backend

目标：让视觉塔 `SiglipVisionTransformer` 在 `config._attn_implementation = "vllm"` 场景下可工作，或至少不会直接崩溃。

计划项：

1. 重点检查 `models/modeling_navit_siglip.py` 中的 `SiglipAttention` 和 `SiglipFlashAttention2`。
2. 将 attention 调用改造成基于 `ALL_ATTENTION_FUNCTIONS` 的分发模式，而不是手写 eager / flash 二选一。
3. 保证 attention 层能接受 backend 透传的 `**kwargs`。
4. 如果视觉 attention 属于 encoder-only 语义，明确设置 `is_causal = False`。
5. 确认 `layer_idx`、输入输出 shape、mask 语义与 vLLM wrapper 的预期一致。

验收标准：

1. 在 `config._attn_implementation = "vllm"` 时，视觉塔可以前向执行。
2. 不再强依赖 `flash_attn_func` / `flash_attn_varlen_func` 作为唯一执行路径。

## Phase 3: 决定 multimodal 输入处理接入方式

目标：明确是走通用 processor 还是 MiniCPMV 专用 processor。

计划项：

1. 评估是否能把 `MiniCPMVProcessor` 改造成符合 vLLM 通用 `MultiModalProcessor` 约定。
2. 如果代价高，则切换到新增 MiniCPMV 专用 transformers wrapper 的方案。
3. 对比两种方式在以下方面的复杂度：
	- 图片 token 占位
	- `image_bound` 对齐
	- patch 数统计
	- `temporal_ids` / 视频扩展

验收标准：

1. 明确选定一条接入路线。
2. 明确哪些代码复用 native MiniCPMV，哪些代码复用通用 transformers backend。

## Phase 4: 新增 MiniCPMV 专用 transformers backend wrapper

目标：在 vLLM 中新增适合 MiniCPMV 的 transformers backend 执行类。

计划项：

1. 在 `model_executor/models/transformers/__init__.py` 增加 MiniCPMV 专用 wrapper。
2. 该 wrapper 底层仍通过 `AutoModel.from_config(...)` 加载 HF remote-code `MiniCPMV`。
3. 该 wrapper 不直接使用通用 `MultiModalProcessor`，而是优先复用 `model_executor/models/minicpmv.py` 中已有的 processor / dummy input / processing info。
4. 明确 wrapper 的 `forward`、`embed_input_ids`、多模态字段拼装方式。

验收标准：

1. `model_impl="transformers"` 时，MiniCPMV 能分派到新的专用 wrapper。
2. 图片输入链路可以正常走通。

## Phase 5: 修改 vLLM 模型分派逻辑

目标：让 vLLM 在 `model_impl="transformers"` 且架构为 `MiniCPMV` 时，选择正确的 backend class。

计划项：

1. 检查 `config/model.py` 中 `_get_transformers_backend_cls()` 的分派逻辑。
2. 检查 `model_executor/models/registry.py` 中 transformers backend 的解析逻辑。
3. 为 `MiniCPMV` 增加 architecture-specific 分流，避免落入通用 `TransformersMultiModalForCausalLM`。

验收标准：

1. `MiniCPMV` 在 transformers backend 模式下能稳定落到目标 wrapper。
2. 不影响其他通用多模态模型的分派逻辑。

## Phase 6: 最小功能跑通

目标：先只支持最核心的图片多模态推理链路。

计划项：

1. 支持单图输入。
2. 支持多图输入。
3. 先不处理视频，或将视频标记为暂不支持。
4. 先不追求 LoRA / quant / speculative decode 等扩展能力。

验收标准：

1. `LLM(model=..., model_impl="transformers", trust_remote_code=True)` 可成功初始化。
2. `generate` / `chat` 在图片输入场景能返回合理结果。

## Phase 7: 并行能力与增强支持

目标：在基础能力跑通后，再考虑 TP / PP / 视频等增强。

计划项：

1. 评估并添加 `base_model_tp_plan`。
2. 如需 PP，评估 `base_model_pp_plan` 是否足够，还是必须重构 `MiniCPMV` 的 module 层级。
3. 评估视频输入在 transformers backend 下的字段组织方式。
4. 最后再处理 LoRA、量化、性能优化。

验收标准：

1. 明确 TP 是否支持。
2. 明确 PP 是可做、代价高，还是暂不支持。
3. 明确视频输入支持边界。

## 具体待修改文件清单

### 高优先级

1. `models/modeling_minicpmv.py`
2. `models/modeling_navit_siglip.py`
3. `models/processing_minicpmv.py`
4. `models/image_processing_minicpmv.py`
5. `model_executor/models/transformers/__init__.py`
6. `config/model.py`
7. `model_executor/models/registry.py`

### 可能复用但需要评估的文件

1. `model_executor/models/minicpmv.py`
2. `model_executor/models/transformers/multimodal.py`
3. `models/configuration_minicpm.py`
4. `models/config.json`

## 风险点

1. 视觉塔 attention 改造后，HF 原生推理行为可能发生变化，需要回归验证。
2. 通用 transformers backend 对 multimodal processor 的假设较强，MiniCPMV 私有字段未必能自然兼容。
3. `base_model_pp_plan` 能否工作，取决于 MiniCPMV 的 module 层级是否满足 PreTrainedModel 的 pipeline parallel 预期。
4. 视频 / temporal 输入在第一版中很可能需要降级或暂不支持。

## 建议的实际执行顺序

1. 先做 Phase 1，确认 backend compatibility 最低要求。
2. 再做 Phase 2，打通视觉 attention backend。
3. 然后正式决定走路线 B，并实现 MiniCPMV 专用 transformers wrapper。
4. 跑通单图 / 多图推理后，再评估 TP、PP、视频能力。

## 下一步

下一步建议直接从 `models/modeling_minicpmv.py` 和 `models/modeling_navit_siglip.py` 开始，先做 backend compatibility 与视觉 attention 改造的差异梳理，再进入具体编码阶段。
