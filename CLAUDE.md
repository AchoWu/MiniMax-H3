# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 仓库性质

本仓库是 **MiniMax H3** 的发布包。H3 是一个全模态生成模型，可生成带原生 32 kHz 立体声音频的视频（4–15 秒，24 FPS，默认短边 768p）。它是一个 Hugging Face 风格的**模型 checkpoint 仓库，外加文档和 agent skills**，而不是应用程序。仓库中没有构建系统、测试套件或 linter。权重文件（`*.safetensors`）被 gitignore，本地只有配置、索引 JSON 和 tokenizer 文件。

运行模型所需的 Python 依赖见 `requirements.txt`。其中 diffusers 被固定到包含 H3 modular pipeline 的某个 git commit，不要放宽这个版本固定。

## 两套并存的 checkpoint 布局

同一个模型以两种格式并列存放：

1. **根目录的 diffusers modular 布局。** 包括 `model_index.json` / `modular_model_index.json`，以及 `text_encoder/`、`tokenizer/`、`processor/`、`vae/`、`audio_vae/`、`transformer/`、`transformer_ref/`、`scheduler/`、`audio_scheduler/`。`model_index.json` 声明 `MiniMaxH3ModularPipeline`，并把各组件指向 `MiniMaxAI/MiniMax-H3` 的对应子目录，使用 diffusers 原生类（`AutoencoderKLMiniMaxH3`、`MiniMaxH3Transformer3DModel`、`MiniMaxH3Scheduler`）。`transformer/` 与 `transformer_ref/` 的 `config.json` 完全相同；按命名推断，前者是 FL2VA 的 DiT，后者是 Ref2VA 的 DiT。
2. **`FL2VA/` 和 `Ref2VA/` 中的原始分任务 checkpoint。** SGLang 和 vLLM 使用这套格式。每个目录有自己的 `model_index.json`（`MiniMaxH3Pipeline`），其中 `_minimax_h3` 块定义了 `partition`、支持的 `tasks`（`t2va`/`fl2va` 或 `ref2va`）以及 `sigma_shift_scales`。这些目录使用 `video_vae/`（README 目录树里写的 `visual_vae/` 已过时），并附带通过 `auto_map` / `trust_remote_code` 加载的**独立 VAE 源码**：
   - `video_vae/minimax_h3_video_vae.py` → `MiniMaxH3VideoVAE`，封装 `klvae.AutoencoderKLLegacy`（因果 f16t4d24 VAE，带 ViT 解码器；tiling 和空间并行选项在 `config.json` 中）。文件顶部那组 `from .x import y as _dep_x  # noqa: F401` 导入的作用是让 HF remote-code 加载时复制所有同级模块。新增或重命名模块时要同步更新这组导入。
   - `audio_vae/minimax_h3_audio_vae.py` → `MiniMaxH3AudioVAE`，封装 `dac_audio_vae.DacAudioVAE`（BigVGAN/DAC 风格）。立体声每个声道独立编码，latent 速率为 40 Hz。读取 `config.yaml` 和 `metadata.json`。

`FL2VA/` 和 `Ref2VA/` 中的 VAE Python 代码**逐字节相同**。修改其中一处时必须同步到另一处。

## 推理系统（理解文档和脚本所需的背景）

完整的 H3 系统分三个阶段，只有 H3-Base 开源：
- **H3-Context-IR**（仅托管 API）：把自由形式的多模态输入改写为 H3-Base 所需的结构化 prompt。
- **H3-Base**（即本 checkpoint）：生成 768p 视频和音频。文本经 Qwen3-VL-32B 编码器（取第 50 层 hidden states），视觉输入同时经过编码器和 VisualVAE，音频只经过 AudioVAE。所有内容打包成一个序列，送入 33B 单流 Omni-Transformer（3D MM-RoPE）。权重经过 CFG 蒸馏。目前只发布了 full attention，稀疏注意力将在后续发布。
- **H3-Regenerate-2K**（仅托管 API）：把 768p 结果以 in-context 方式回灌，生成 2K 输出。

tokenizer 新增了 `<d>…</d>`（对白）等特殊 token。必须使用本仓库的 tokenizer 文件，不能用原版 Qwen 的。

## scripts/readme/

这些是 README 中链接的 bash + `curl` + `jq` 示例，属于文档而非工具：
- `reproducible-768p-*.sh`：向本地 SGLang 服务的 `/v1/videos` 发 POST（FL2VA 用端口 30010，Ref2VA 用 30011）。请求字段包括 `task`、`prompt`、`conditions[]`（`type`/`uri`/`role`/`frame_index`）、`target`（`short_edge`、`aspect_ratio`、`duration_seconds`）和 `seed`。
- `full-2k-*.sh`：串联 MiniMax 开放平台 API（Context-IR → 本地 H3-Base → Regenerate-2K）。需要环境变量 `SGLANG_DEPLOYMENT_URL`、`MINIMAX_API_BASE`、`TOKEN`，H3-Base 调用还需要 `EXPANDED_PROMPT`。

修改脚本时，要同步更新 README 中对应的表格行和内联结果 JSON。

## Skills

`skills/` 存放各 skill 的权威源文件：
- `h3-prompt-writing`：通用、仅英文。`references/base-en.txt` 覆盖 T2VA/I2VA/FL2VA/L2VA，`references/ref-en.txt` 覆盖 Ref2VA 的六段式格式。生成的 prompt 必须严格保留这两份指南中的字段名（`integrated_multimodal_description`、`overall_soundscape`、`non_diegetic_music` 等）、段落顺序、`<Picture N>`/`<Video N>`/`<Audio N>` 标签和时间标注格式。
- 另外 8 个风格类 skill 依赖 MiniMax Hub 画布工具（`hub_generate_video` 等），不可移植到其他 agent 环境。每个都有 `SKILL.md`、中文版 `SKILL.cn.md` 和含双语展示信息的 `meta.yaml`。修改时中英文两版要一起改。

`.claude/skills/h3-prompt-writing` 和 `.agents/skills/h3-prompt-writing` 是通过 `npx skills add` 安装的副本（记录在 `skills-lock.json` 中）。它们已经与 `skills/` 不一致（例如 "Tips for Better Results" 一节只在权威版本中存在），应以 `skills/` 为准。

## 文档

`README.md` 有 `README.zh-CN.md`、`README.ko.md`、`README.ja.md` 三个译本，README 的内容改动需要同步到全部四个文件。`skills/README.md` 是 skills 的索引。根目录的 `astra_gist_final_v2_2.py (2).html` 是误存的网页，不属于发布内容。
