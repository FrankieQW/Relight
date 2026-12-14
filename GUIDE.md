# FLUX.1-Kontext-dev LoRA + Lighting Tokens 指南

## 1. 方法概览

Kontext 原生是 instruction-based image editing。本工程只保留它的图像编辑骨干，完全移除
文本条件；模型仅接收 source image、带噪 target 和结构化 lighting tokens。

每条训练样本包含四部分：

```text
condition image = TokenLight source image
lighting tokens = 连续数值、known/valid、字段类型和任务类型
target image    = TokenLight 合成的监督图像
```

训练参数分为：

- FLUX transformer 上的 LoRA 参数；
- 新增 LightingTokenEncoder 的全部参数。

FLUX 原始权重和 VAE 均冻结。因此这是“FLUX LoRA + 条件编码器”微调，不是只
保存 LoRA 的纯 LoRA 方法。

## 2. 独立工程结构

```text
new_method/
├── GUIDE.md
├── README.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   └── train.yaml
├── scripts/
│   ├── check.sh
│   ├── train.sh
│   └── infer.sh
├── src/tokenlight_flux/
│   ├── __init__.py
│   ├── config.py
│   ├── dataset.py
│   ├── intrinsics.py
│   ├── lighting.py
│   ├── train.py
│   └── infer.py
├── train.py
└── infer.py
```

建议把整个目录复制到：

```text
/mnt/afs_fangwenqi/new_method
```

工程不导入 `Lumina-T2X`、旧 TokenLight 包或 BFL `flux` 源码。仍需保留的外部内容只有
TokenLight 数据集和 FLUX 权重。Blender、vLLM、Lumina NextDiT、旧 SDXL VAE 与旧
lighting encoder 都不需要复制。

## 3. 权重位置

在 Hugging Face 接受 `black-forest-labs/FLUX.1-Kontext-dev` 的 gated 模型条款后，将
完整 Diffusers snapshot 下载到：

```text
/mnt/afs_fangwenqi/models/FLUX.1-Kontext-dev
```

至少包含：

```text
FLUX.1-Kontext-dev/
├── model_index.json
├── scheduler/
├── transformer/
├── vae/
├── text_encoder/
├── text_encoder_2/
├── tokenizer/
└── tokenizer_2/
```

不要只下载 BFL 原生格式的 `flux1-kontext-dev.safetensors` 和 `ae.safetensors`。所有加载
都设置 `local_files_only=True`，代码不会自动下载缺失文件。

FLUX.1-Kontext-dev 使用其模型页面声明的非商业许可；模型产物和数据资产仍须遵守各自
许可约束。

## 4. 数据与四类任务

默认读取：

```text
/mnt/afs_fangwenqi/data/tokenlight_1000obj_960_in_scene/
├── components/
└── manifests/
    ├── train.jsonl
    ├── validation.jsonl
    └── test.jsonl
```

数据层直接读取 manifest，不依赖旧配置。合成仍在线性 RGB 中完成：

```text
ambient_scale  = dark + (ambient - dark) * scale
global_diffuse = ambient + (diffuse_scale - 1) * D
light_pass     = max(light_render - dark, 0)
tinted_pass    = light_pass * rgb
gain           = sum(Y(light_pass)) / sum(Y(tinted_pass))
add_light_target      = ambient + sum(tinted_pass * gain * intensity)
in_scene_light_source = dark + light_pass
in_scene_light_target = dark + tinted_pass * gain * intensity
```

`D` 是同一相机、同一原始照明下 `ambient` 自带的漫反射辐射贡献。线性 RGB pass 的路径
可填在 manifest 的 `passes.ambient_diffuse` 或顶层 `ambient_diffuse`。加载器也会在
`ambient` 图像同目录及其 `passes/` 子目录中查找 `ambient_diffuse.exr` 或 `ambient_diffuse.npy`。
`diffuse_scale` 是非负倍率，默认训练范围为 `[0, 1.5]`。
`0` 移除全部漫反射，`0.5` 保留一半，`1` 保留原值，`1.5` 增强到原来的 1.5 倍。
缺少该 pass 的场景无法抽到 `global_diffuse`。若整个 split 都缺少该 pass，开启该任务时
数据集初始化会报错。

`add_light` 对所选点光源逐盏合成。`in_scene_light` 使用只开所选灯具的 pass 和 `dark`，
输入已包含该灯具的原始贡献，目标只调整这盏灯的贡献。白光强度为 1 时，输入和目标相同。
控制 RGB 用最大通道为 1 的形式记录。合成时用整张灯光 pass 换色前后的
亮度和计算统一倍率 `gain`，最后乘 `intensity`，因此同一盏灯在相同 `intensity` 下换色，
其 tone mapping 前的总亮度贡献保持一致。亮度权重根据灯光 EXR 的色彩空间元数据
确定。EXR 未标注色彩空间或输入为 NPY 时，使用 `data.light_luminance_weights`，默认
为线性 Rec.709。场景中的各个 pass 应使用同一个线性 RGB 色彩空间。

AIN 辐照度使用相同的漫反射倍率和逐灯亮度补偿。场景灯具的目标辐照度仅包含所选灯具的贡献。可以通过
`passes.irradiance.ambient_diffuse` 提供漫反射辐照度，缺少该项和默认路径时用 `D / albedo` 推导。

图像预处理依次应用 exposure、将负通道裁到 0、中心裁剪、Reinhard tone mapping 和缩放，
输入 VAE 的范围为 `[-1,1]`。
同一个 `(split, index)` 总是使用同一 seed，因而得到同一 source/target/control。

### Composed 数据：先合成，再训练

训练过程不再写出 composed 数据。需要人工检查或可视化的 source/target 样本由独立脚本
一次性合成：

```bash
cd /mnt/afs_fangwenqi/new_method
python precompose.py --config configs/train.yaml --workers 8
```

也可以使用包装脚本（自动设置 `PYTHONPATH` 与 OpenEXR 开关）：

```bash
CONFIG_FILE=configs/train.yaml bash scripts/precompose.sh --split train,validation --workers 8
```

- `--split` 缺省处理所有存在 manifest 的 split，可重复或用逗号分隔；
- 脚本幂等：已写出 `metadata.json` + `condition.png` + `target.png` 的样本会跳过，可中断后
  继续跑，也可以分批多次执行；
- `--check` 只统计完整性，打印 `expected` / `complete` / `missing` 的 JSON，不完整时以
  非零退出码结束，适合在正式训练前做门禁。

输出位于 `<paths.composed_output_root>/<export_id>/<split>/sample_XXXXXXXX/`。`export_id`
由合成版本、数据段、模型段和 manifest 内容哈希得到。修改合成版本或 `data`、`model`
配置会生成新的导出目录。

## 5. Lighting token 结构

`model.max_lights=3` 时共有 30 个 scalar tokens：

```text
ambient                                      1
global_diffuse                               1
3 × (slot_valid + xyz + rgb + intensity)    24
in_scene (rgb + intensity)                   4
总计                                        30
```

每个 scalar token 包含：

- 连续值的 Gaussian Fourier `sin/cos` 特征；
- `known` 位；
- `valid` 位；
- learned field embedding，用于区分 ambient、x、r、intensity 等字段；
- learned task embedding；
- learned lighting-type embedding。

当前 lighting schema 为 v4，训练恢复和推理都要求使用同版本的 lighting encoder。

这些 token 由 MLP 投影到 FLUX `joint_attention_dim`。文本 context 长度固定为 0，因此
它们就是 FLUX context stream 中的全部 token。joint attention 中的区分方式是：

```text
lighting token        数值 embedding + field/task/type embedding
target image token    image ID 第一轴 = 0
condition image token image ID 第一轴 = 1
lighting token        position ID 第一轴 = 2，第二轴 = scalar token index
```

模型不接收自然语言。任务类型由 learned task embedding 表示，连续数值只来自 lighting
tokens。

fixture mask 现在经过与图像一致的中心裁剪和 resize，再从 960×960 压缩为 15×15
网格。每个网格 token 包含 average occupancy、max occupancy 和 fixture-present 位，经
MLP 投影到 FLUX context dimension。它的位置 ID 为 `[3, y, x]`，因此 joint attention
可以把灯具二维位置与 target/source image tokens 对齐。非 `in_scene_light` 样本输入全零
mask 和 `fixture_present=false`。

## 6. 创建独立环境

不要修改旧 `lum` 环境：

```bash
conda create -n flux-kontext python=3.11 -y
conda activate flux-kontext
cd /mnt/afs_fangwenqi/new_method

# 先按服务器 CUDA/驱动安装匹配的 PyTorch，再安装其余依赖：
pip install -r requirements.txt
pip install -e .
```

依赖中的 `OpenEXR>=3.3` 用于读取灯光 pass 的色彩空间元数据。

## 7. 配置

唯一持久配置是 `configs/train.yaml`。默认值：

- 960×960；
- BF16；
- FLUX LoRA rank/alpha = 16/16；
- 30 个 lighting tokens；
- 每个 scalar 使用 32 个 Fourier frequencies；
- LightingTokenEncoder hidden dimension = 512，再投影到 FLUX context dimension；
- 每卡 micro batch = 1；
- gradient accumulation = 4；
- 8 卡 global batch = `1 × 4 × 8 = 32`；
- gradient checkpointing 默认关闭（显存不足时可在配置中开启）；
- 每 500 optimizer steps 保存 checkpoint；
- attention logits bias 默认开启（`model.lighting_attention_bias_enabled: true`）；
- AIN 内在量监督默认开启（`intrinsic.enabled: true`，见 §12）。

`model.lighting_attention_bias_enabled: false` 时不再安装自定义 attention processor，
lighting token 只参与普通 joint attention，不施加
`beta = log(p/(1-p) * N_non-light/N_light)` 的 logits bias。该开关会写入 checkpoint 的
`lighting_config.json`：旧 checkpoint 缺少该字段时按 `true` 处理，因此可以正常续训；反
过来用新 checkpoint 配 `false` 续训会被 metadata 校验拒绝，避免在两种模式之间静默切换。

正式配置保持 960。首次部署时可复制一份配置并临时改为 512 完成 smoke；确认显存和训练
链路后再使用 960。scheduler 会按实际 target token 数计算 dynamic-shifting `mu`。改变分辨率
或 lighting schema 时应创建新 run，不要恢复旧 optimizer 状态。

## 8. 服务器检查与单卡 smoke

检查环境、权重契约和真实数据：

```bash
cd /mnt/afs_fangwenqi/new_method
conda activate flux-kontext
bash scripts/check.sh
```

输出应同时包含 `lighting_token_count`、`lighting_known_count` 和 `lighting_valid_count`。

单卡执行 2 个 optimizer steps：

```bash
CUDA_DEVICES=0 NUM_PROCESSES=1 \
  bash scripts/train.sh --max-steps 2
```

`checkpoint-2` 必须至少包含：

```text
pytorch_lora_weights.safetensors
lighting_encoder.safetensors
fixture_mask_encoder.safetensors
intrinsic_decoder.safetensors      # 仅当 intrinsic.enabled: true
lighting_config.json
optimizer/state/RNG files written by Accelerate
```

fixture-mask 编码器是新增的可训练模块，因此启用它后不要用旧版
`flux_kontext_tokenlight_lora_no_text` checkpoint 做完整断点续训。默认配置使用新的
`flux_kontext_tokenlight_lora_fixture_mask` 运行目录并从基础模型重新开始；新格式
checkpoint 之间可以正常续训。

再检查恢复：

```bash
CUDA_DEVICES=0 NUM_PROCESSES=1 \
  bash scripts/train.sh --max-steps 4 --resume latest
```

## 9. 多卡训练

训练包装器采用 `trainable_parameters_only` DDP：每个 rank 从同一个本地 checkpoint 独立加载
冻结 FLUX 主干，DDP 只注册并同步 LoRA 和 LightingTokenEncoder。这样不会在初始化时广播
数百 MiB 的冻结权重。启动日志应包含：

```json
{"ddp_mode":"trainable_parameters_only","ddp_parameter_count":...}
```

```bash
cd /mnt/afs_fangwenqi/new_method
bash scripts/train.sh
```

修改设备或端口：

```bash
CUDA_DEVICES=0,1,2,3,4,5,6,7 NUM_PROCESSES=8 MASTER_PORT=29631 \
  bash scripts/train.sh
```

对于无 GPU P2P 的双 RTX 6000D，启动脚本默认设置
`NCCL_CUMEM_HOST_ENABLE=0` 和 `NCCL_IB_DISABLE=1`。手动执行 `accelerate launch` 时应先设置：

```bash
export NCCL_CUMEM_HOST_ENABLE=0
export NCCL_CUMEM_ENABLE=0
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_NET=Socket
```

`scripts/train.sh` 会在多卡训练前先运行一个仅包含单元素
`all_reduce` 的 NCCL 预检。如果该预检也出现 CUDA 700，故障位于当前
PyTorch/CUDA/NCCL/驱动或双卡拓扑，而不是 FLUX、LoRA 或数据集代码；此时脚本会在
加载模型前停止。`NCCL_SHM_DISABLE=1` 会牺牲通信速度换取更保守的本机 Socket
传输。确认共享内存通信稳定后，可以显式设置 `NCCL_SHM_DISABLE=0` 恢复性能。

### 集群单节点 8 卡 A100

在调度器分配的单个 8 卡 A100 节点上执行以下命令。

```bash
/bin/bash /mnt/afs_fangwenqi/programs/Relight/tools/train_a100.sh
```

脚本直接调用共享盘上的 `/mnt/afs_fangwenqi/.local/share/mamba/envs/flux/bin/python`，
从脚本位置定位项目和配置。节点需要挂载环境、模型和数据所在的共享盘。GPU 可见范围由
调度器分配，脚本校验可见的 8 张卡并执行 NCCL 预检，随后用 torchrun 在单节点启动训练。
如果调度器负责提交任务，将这条命令作为作业命令，在节点上执行一次。

当前配置使用 256 分辨率、AIN head 32、每卡 microbatch 14、梯度累计 2、
学习率 `1e-4` 和 13,680 个优化步。标准输出日志位于 `logs/<run_name>/`，配置快照及权重
位于 `checkpoint/<run_name>/`。可用 `--check-config` 或 `--check-data` 在开发机检查，
两种检查都使用脚本内指定的 Python。

当前训练配置的输出结构如下。

```text
checkpoint/flux_kontext_a100_8x_256/
├── config.yaml
├── tensorboard/
├── checkpoint-500/
├── checkpoint-1000/
└── final/
```

恢复使用 `--resume latest`，或指定完整 `checkpoint-N` 目录。恢复时会严格检查 lighting
schema、Fourier 设置、context dimension 和权重 shape。

训练终端只在 local main process 显示一个 tqdm 进度条，包含 loss、学习率、梯度范数、当前
任务和单卡峰值显存。TensorBoard 每个 optimizer step 记录：

```text
train/loss
train/flow_loss
train/learning_rate
train/grad_norm
train/timestep_mean
train/sigma_mean
system/max_memory_allocated_gib
system/max_memory_reserved_gib
```

启用 AIN 监督后额外记录（`train/flow_loss` 便于与旧 baseline 直接对比）：

```text
train/intrinsic_albedo
train/intrinsic_normal
train/intrinsic_irradiance
train/intrinsic_total
train/ain_weight_mean
train/ain_weight_effective_mean
```

另开终端启动 TensorBoard：

```bash
tensorboard \
  --logdir /mnt/afs_fangwenqi/new_method/outputs/flux_kontext_tokenlight_lora_fixture_mask/tensorboard \
  --host 0.0.0.0 \
  --port 6006
```

### Validation

训练会从 `paths.validation_manifest` 构建独立的 validation DataLoader，并使用固定
VAE mode、固定噪声与固定 timestep 进行可重复比较：

```yaml
train:
  validation_steps: 500
  validation_batches: 8
  validation_seed: 12345
```

多卡时 `validation_batches` 是每个 rank 最多处理的批次数，损失会跨 rank 汇总。
TensorBoard 会记录 `validation/loss` 和四种任务各自的 validation loss。
启用 fixture mask 后还会记录 `validation/in_scene_mask_ablated_loss` 和
`validation/in_scene_mask_ablation_gap`。后者等于“零 mask 损失减正确 mask 损失”；持续
大于 0 才说明模型确实利用了 mask 空间条件。

启用 AIN 监督后另记 `validation/intrinsic_albedo`、`validation/intrinsic_normal`、
`validation/intrinsic_irradiance` 和 `validation/intrinsic_total`。这些指标**不并入**
`validation/loss`，`best_checkpoint` 仍按 `validation/loss` 选择，以保持与历史
`best_validation.json` 可比。

当 `validation/loss` 严格低于历史最佳值时，训练会更新：

```text
<run_dir>/best_checkpoint/
<run_dir>/best_validation.json
```

`best_checkpoint` 保存 LoRA、Lighting Encoder、优化器和随机状态，可用于推理，也可将
`paths.resume_checkpoint` 指向该目录继续训练。它不会被
`checkpoints_total_limit` 的普通 checkpoint 清理逻辑删除。

## 10. 推理

### 单样本四任务拼图

```bash
python tools/infer_four.py /path/to/component --tasks 0,1,2,3
python tools/infer_four.py /path/to/component --tasks 0,2
```

`--tasks` 的编号依次为 `0` 环境亮度、`1` 全局漫反射、`2` 添加点光源、`3` 场景灯具。省略时运行全部任务。
也可以直接传入样本的 `ambient.exr`。对于用新公式训练的 checkpoint，任务 `3` 会从灯具 pass
重建单灯输入和 GT，旧 checkpoint 使用原有的 ambient 输入及其 GT。启用任务 `3` 时，脚本自动读取第一盏灯具的 mask，使用 `--fixture`
可选择其他灯具。任务 `3` 用于独立图像时需要通过 `--mask /path/to/fixture_mask.png` 提供 mask。
默认加载当前配置的 `best_checkpoint`，可用 `--lora /path/to/checkpoint` 指定权重。

输出目录为 `results/inference/infer_four_<timestamp>/`。每个任务保存一张 PNG，参数标在推理图下方。
环境倍率从 0.2 到 1.5，漫反射倍率从 0.0 到 1.5，灯具强度从 0.2 到 2.0，三者均以 0.1 递增。
这三项任务的合成 GT 位于对应推理图上方，灯具换色使用 EXR 亮度权重补偿。没有场景元数据时，
这三项任务的 GT 标记为不可用。

`add_light` 拼图直接展示中心、六个轴向和八个前后斜向的推理结果。相机空间坐标除以
`canonical.asset_size` 后传给模型，图中显示该归一化坐标。没有场景元数据时使用 1.5 米物体尺度
和 3.5 米相机目标距离。完整参数和 GT 来源记录在同名 `logs/` 子目录的 `settings.json`。

### 集群单卡场景灯具与人像推理

在分配了一张 A100 80GB 的节点上执行 `bash tools/infer_world_off_best_a100.sh`。
脚本使用共享盘上的 `flux` Python，顺序处理 `input.png`、`input2.png` 和 `portrait.png`。
前两张使用各自的 mask 跑场景灯具，人像跑其余三项。权重取自
`flux_kontext_a100_8x_256_in_scene_light_world_off/best_checkpoint`。

默认每批最多生成 3 张扫参图，三组输入串行执行。批量生成遇到 CUDA OOM 时，
`infer_four.py` 会缩小批量重试，并记录峰值预留显存。可向启动脚本传入一个整数限制批量。
日志目录在启动时打印，完整拼图路径会汇总至该目录的 `results.txt`。

### Ambient scale

专用 ambient 推理入口只需要输入 ambient EXR、LoRA 目录和输出路径：

```bash
python infer_ambient.py \
  /path/to/component/ambient.exr \
  /path/to/best_checkpoint \
  /path/to/ambient_sweep.png
```

输出是无文字、无间隔的六图横向拼接，顺序为原始 ambient、scale 0、0.375、
0.75、1.125、1.5。五次生成使用相同 seed，并且模型只加载一次。可选参数包括
`--steps`、`--guidance-scale`、`--seed`、`--cpu-offload` 和 `--config`。

要查看训练数据管线实际构造的对应 GT（不经过模型），运行：

```bash
PYTHONPATH=src python visualize_ambient_training_sweep.py \
  /path/to/component/ambient.exr \
  /path/to/ambient_training_sweep.png
```

脚本默认读取 ambient 同目录的 `dark.exr`，也可用 `--dark` 显式指定。输出顺序同样是
ambient、scale 0、0.375、0.75、1.125、1.5，并严格复现训练中的
`dark + (ambient-dark) * scale`、exposure、中心裁剪、Reinhard 和 resize。

```bash
bash scripts/infer.sh \
  --lora /mnt/afs_fangwenqi/new_method/outputs/flux_kontext_tokenlight_lora_fixture_mask/final \
  --source /path/to/component/ambient.exr \
  --output /mnt/afs_fangwenqi/tokenlighttest/ambient_05.png \
  --task ambient_scale \
  --ambient-scale 0.5
```

### Global diffuse

```bash
bash scripts/infer.sh \
  --lora /path/to/final \
  --source /path/to/source.exr \
  --output /path/to/result.png \
  --task global_diffuse \
  --diffuse-scale 0.5
```

`--diffuse-scale` 表示原始漫反射倍率，`0.5` 会保留一半，`1.5` 会增强到原来的 1.5 倍。

### Add light

一个 `--light` 的顺序是 `x,y,z,r,g,b,intensity`：

```bash
bash scripts/infer.sh \
  --lora /path/to/final \
  --source /path/to/source.exr \
  --output /path/to/result.png \
  --task add_light \
  --light '0.2,-0.1,0.8,1.0,0.7,0.4,1.2'
```

`r,g,b` 指定颜色的通道比例，CLI 会将其最大通道归一化为 1。
`intensity` 指定相对于原始灯光 pass 的亮度倍率。

### In-scene light

```bash
bash scripts/infer.sh \
  --lora /path/to/final \
  --source /path/to/source.exr \
  --output /path/to/result.png \
  --task in_scene_light \
  --fixture-mask /path/to/fixture_000_mask.png \
  --fixture-rgb '1.0,0.8,0.5' \
  --fixture-intensity 1.0
```

推理只接收任务类型及对应的结构化数值参数。输出旁会生成 `.png.json`，记录 control、
lighting schema 和推理设置。

## 11. 训练计算路径

```text
source RGB  ──FLUX VAE──> condition latent ───────────────┐
                                                          ├─ Kontext image sequence
target RGB  ──FLUX VAE──> target latent ─加噪─────────────┘

numeric controls ─LightingTokenEncoder─> lighting context ─┐
                                                           ├─ joint attention
time + zero pooled condition + guidance embedding ─────────┘

FLUX transformer + LoRA → target velocity prediction
loss = MSE(prediction, noise - clean_target_latent)
```

loss 只在 target image token 部分计算。LightingTokenEncoder 和 LoRA 同时接收梯度；冻结的
FLUX 主干和 VAE 不更新。CLIP/T5 不参与前向计算。

## 12. AIN 内在量监督（albedo / irradiance / normal）

同一次 DiT 前向产生两条输出：velocity 用于 flow-matching，`x0 = noisy − σ·v̂` 经
`_unpack_latents` 还原成 `[B,16,120,120]` 后送进 `IntrinsicDecoder` 解出 albedo /
normal / irradiance 三张图。不引入第二次 transformer 前向。

```text
L_total = L_flow + ω · ( λ_A·L_albedo + λ_N·L_normal + λ_I·L_irradiance )
m       = valid_mask · w(σ),   w(σ) = clamp((1-σ)/τ, 0, 1) ** p
```

- `L_flow` 完全未改，仍是不带掩码、不带时间步权重的全 token MSE；
- `L_albedo`、`L_irradiance` 是对 `sigmoid(head)` 的 L1；`L_normal` 是 `1 − cos`；
- 三项的分母都是加权后的有效像素总数（不是权重之和）。

数据侧要求每条 scene metadata 带 `passes` 块（`albedo` / `normal_camera` / `valid_mask`
/ `irradiance` 索引）。`data.intrinsics.require: true` 时缺 `passes` 会直接报错：旧数据集
（例如 `other/sample/metadata.json`）没有该块，必须换用以 `passes.enabled: true` 重渲的
数据集。

关键配置：

```yaml
data:
  intrinsics: {enabled: true, require: true}
intrinsic:
  enabled: true
  weight: 0.1            # ω
  albedo_weight: 1.0     # λ_A
  normal_weight: 1.0     # λ_N
  irradiance_weight: 1.0 # λ_I
  head_resolution: 120   # 60 / 120 / 240；须与 VAE latent 网格整除
  hidden_channels: 256
  sigma_weight_power: 1.0
  sigma_weight_tau: 1.0
  sigma_max: 1.0
```

`intrinsic.enabled: false` 是安全网：dataset 不返回任何 `intrinsic_*` 键、不构建 decoder、
训练循环跳过全部新代码，`L_total == L_flow`，与开启前的实现逐字节等价。启用后
`run_name` 必须换新，因为旧 checkpoint 没有 `intrinsic_decoder.safetensors`，
`load_hook` 会用严格校验拒绝续训。

`python precompose.py` 导出 composed 样本时，额外写出 `intrinsic_albedo.png` /
`intrinsic_normal.png` / `intrinsic_irradiance.png` 供人工检查；它们不进训练。

## 13. 验收边界

当前工作区没有运行服务器 Python、GPU 或真实权重检查。正式训练前必须依次通过：

1. `scripts/check.sh`；
2. 单卡 2-step smoke；
3. checkpoint 恢复到 step 4；
4. 单样本推理；
5. 八卡正式训练。

若服务器报错，请保留完整 traceback，以及 `torch`、`diffusers`、`transformers`、`peft`、
`accelerate` 的版本信息。
