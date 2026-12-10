# datasimplecompose

把**单个 3D 资产**放进一个**程序化「简单舞台」**里，渲染 TokenLight 需要的线性光照分量，
并可选择输出**内禀通道**（albedo / irradiance / normal）与**相机坐标系**（camera_position / image_plane）。

不需要任何真实场景（Bistro 之类）数据：地面、背墙、相机、点光源、面光源、画面内灯具全部按配置生成。
本目录是独立项目，输出字段与 `datacompose` 的渲染器保持一致。

## 依赖

- 外层 Python：`PyYAML`（读配置）、`tqdm`（进度条）
- `Blender 4.5`（`engine: CYCLES`，建议 NVIDIA GPU + CUDA）
- Blender 内：`numpy`（读 EXR、推导 irradiance）

## 用法

```bash
python render_assets.py --config configs/default.yaml
```

- 普通 Python 启动：读 YAML → 写 `render_config.*.snapshot.json` →
  `blender --background --python render_assets.py -- --runtime-config <snapshot>`，
  最多同时运行 `gpu_ids × workers_per_gpu` 个 Blender 进程。每个进程只导入一个资产，完成其所有指定视角后退出，父进程为下一个资产启动新进程并汇总 manifest。
- 也可在 Blender 内直接跑（走 `blender_main()`）。

### 重渲染已有数据集

保留 `configs/default.yaml` 的 `paths.render_output_root` 指向原数据集，然后指定一个新的输出目录：

```bash
bash data.sh --rerender-all /mnt/afs_fangwenqi/data/simple_rerendered
```

该命令从原数据集的 train、validation、test 清单读取所有已收录视角，沿用原配置快照和样本布局，生成完整的 `components/` 和 `manifests/`。原批次渲染失败、未进入清单的视角不在这次重放范围内。新目录必须尚未创建，所需磁盘空间与原数据集相近。普通生成、全量重放、按清单补渲染均按资产隔离进程。

### 定向补渲染

`persistent_data` 开启时，worker 在每次重建场景前释放上一视角的 Cycles 缓存，同一视角的各盏灯继续共用缓存。

把已确认异常的完整 scene ID 写入文本文件，每行一个（包含 `_v00` 等视角后缀）。例如：

```bash
bash data.sh --repair-list confirmed_views.txt --repair-output outputs/repaired-views
```

补渲染使用 `paths.render_output_root` 内的原始配置快照和 manifest，从原 metadata 恢复相机、HDRI、灯具及点光源的三维位置，生成该视角的全部分量。输出目录须为新路径，其中的 manifest 只列出成功补渲染且相机、HDRI、灯具与点光源标签均与原记录一致的视角。资产和 HDRI 光照库应与原批次对应。

## 配置

见 `configs/default.yaml`：

| 组 | 关键项 |
|---|---|
| `paths` | `object_root`（递归扫描 `.glb/.gltf/.fbx/.obj/.blend`）、`hdri_root`（可 `null`）、`render_output_root` |
| 并行/渲染 | `blender_executable`、`gpu_ids`、`workers_per_gpu`、`threads_per_worker`、`resolution`、`engine`、`samples`、`denoise`、`mask_samples`、`device`、`compute_device_type`、`require_gpu`、`persistent_data` |
| 舞台/光 | `canonical_size`、`ground_size`、`stage_color`、`add_back_wall`、`camera_*`、`point_lights_per_scene`、`point_light_base_energy`、`point_light_radius_range`、`in_scene_*` |
| 采样 | `views_per_asset`、`train/validation/test_fraction`（和为 1）、`split_seed`、`asset_limit`、`overwrite` |
| 内禀通道 | `passes.*`（见下） |

## 点灯位置

点灯以资产包围盒中心为基准。前方朝向相机在水平面的投影，上下沿世界竖直轴。默认 16 盏，优先采样前后左右上下的近、远两档。下方灯需要实际的底部净空。开放空腔通过网格包围程度和灯球间隙筛选，且至少一处由灯直接照到的内壁须在相机画幅内可见，灯位本身可以被遮挡，最多预留两盏，剩余名额由斜向灯补齐。每盏灯的 `region` 记录采样区域。旧采样策略的样本会重新渲染。

## 相机坐标系

每个 `metadata.json` 的 `camera` 块都带完整针孔参数：

```json
"camera": {
  "location": [...], "rotation_euler": [...], "target": [...],
  "focal_length": 50.0, "coordinate_space": "blender_world_meter",
  "shift_x": 0.0, "shift_y": 0.0,
  "sensor_width": 36.0, "sensor_fit": "AUTO",
  "angle_x": 0.69, "angle_y": 0.69,
  "resolution": {"width": 960, "height": 960},
  "intrinsics": {"width": 960, "height": 960, "fx": 691.6, "fy": 691.6, "cx": 480.0, "cy": 480.0}
}
```

`canonical` 固定为 `x=right, y=camera-forward, z=up`，原点在 `camera.target`，单位米。

渲染器最后用 `coordinates.convert_row()` 给每个 `point_lights` / `in_scene_lights` 元素补两个字段
（与 datacompose 的 manifest 完全同一套实现）：

- `camera_position`：OpenCV 相机系 `[right, down, forward]`，即 `[x, -z, y + distance]`
- `image_plane`：`{x, y, u, v, depth}`，`u/v` 为左上角原点的像素坐标，`depth = camera_position[2]`

并在行上写 `camera_position_convention` 说明该批数据用的约定与内参。

## 内禀通道（三张图）

`render.passes.enabled: true` 时，每个样本额外的 `passes/` 目录：

```text
passes/
├── albedo.exr          # Cycles Diffuse Color（无光照反照率）
├── normal_camera.exr   # 相机空间单位法线（OpenCV：x右 y下 z前）
├── valid_mask.png      # albedo >= eps 且法线非零的像素
├── material_audit.json # 贴图 / Base Color 连接情况（含缺失贴图清单）
└── irradiance/         # DiffuseDirect + DiffuseIndirect
    ├── ambient.exr
    ├── dark.exr
    ├── ambient_diffuse.exr # ambient irradiance - dark irradiance
    ├── light_000.exr ...
    └── fixture_000.exr
```

定义（与 datacompose 相同）：

```text
albedo(p)        = Cycles Diffuse Color(p)
irradiance_L(p)  = (DiffuseDirect_L + DiffuseIndirect_L)(p)   # E/pi
normal_camera(p) = R_cam^T · N_world(p)
valid(p)         = albedo(p) >= eps 且 ||N_world(p)|| > 0
```

要点：

- `albedo` / `normal_world` 用 `pass_samples`（默认 1）单独渲染一次参考帧，`film_transparent` 打开，
  因此与光照渲染无关，`valid_mask` 在背景处为 0。
- `irradiance` **不额外渲染**：与分量图同一次渲染顺带写出 `Diffuse Color/Direct/Indirect`，
  在线性空间相加，原始 pass 用完即删。
- `passes.definition.irradiance` 标记为 `cycles_diffuse_direct_plus_indirect_v2`。
  `passes/irradiance/ambient_diffuse.exr` 是 World 的辐照度增量。根目录的 `ambient_diffuse.exr` 保存漫反射辐亮度增量。
- `require_textures: true` 时，贴图缺失或 Base Color 未接线会让该样本直接报错（默认只记录在
  `material_audit.json` 与 `quality` 里）。
- `ambient_diffuse.exr` 始终导出，`passes.enabled` 控制内禀通道输出。

## 输出

`ambient_diffuse.exr` 保存 World 照明的直接与间接漫反射贡献 `D`。使用 World 强度为 1 和 0 的 Cycles pass 重建各自的漫反射。在未去噪的 Combined 中拆出这个差值和剩余项，再对两个非负分量使用相同的 albedo 和 normal 引导进行去噪。禁用去噪时直接保存拆分后的非负分量。

```text
F = Diffuse Color × (Diffuse Direct + Diffuse Indirect)
D_raw = F(world_on) - F(world_off)
R_raw = Combined_raw(world_on) - D_raw
ambient = D + R
target = R + diffuse_scale × D
```

新渲染的 manifest 使用 `world_on_minus_world_off_split_denoise_v2`。AIN 的 World 增量在有效像素上用处理后的 D 除以参考 albedo。

已有数据可在 Blender 中运行 `tools/repair_diffuse.py`，传入数据目录和含原始 D 的备份目录。离线迁移用现有 albedo 和 normal 去噪原始 D，再逐通道限制到 `[0, ambient]`。迁移保留已有的 ambient，更新 D、AIN World 增量和对应元数据，定义标记为 `world_on_minus_world_off_offline_denoised_v2`。

```text
<render_output_root>/
├── components/<scene_id>/
│   ├── ambient.exr  dark.exr
│   ├── point_lights/light_XXX.exr
│   ├── ambient_diffuse.exr
│   ├── in_scene_lights/fixture_XXX_on.exr + fixture_XXX_mask.png
│   ├── passes/…                # 仅 passes.enabled=true
│   └── metadata.json
├── render_workers/worker_XXX/{train,validation,test}.jsonl
├── manifests/{train,validation,test}.jsonl
└── render_errors.jsonl
```

`scene_id = <资产名>_<相对路径 sha1 前 10 位>_v<视角序号>`。

## 排查渲染错误

单个样本的异常不会中断整批，但**默认只把 `repr(error)` 写进 `render_errors.jsonl`**，看不到行号。所以：

- 每个 worker 的**第一条异常**会把完整 traceback 写到
  `<render_output_root>/render_first_error.worker_XXX.txt`，同时打到 stdout；
- `render_errors.jsonl` 的每条记录除 `asset/view/error` 外还带 `traceback` 字段；
- 想立刻在终端看到堆栈：`fail_fast: true` + `asset_limit: 1` + `gpu_ids: [0]` + `workers_per_gpu: 1`，
  只跑 1 个资产、1 个 worker，首个异常直接抛出，父进程会打印该 worker 的末尾输出。

```bash
# 最小复现
python render_assets.py --config configs/debug.yaml   # 上面四个键的临时配置
```

## 说明

- 每个样本是**单物体**，没有 `base_scene_id` / `composition`（那是场景合成的字段）。
- `overwrite: false` 时复用带有当前 `ambient_diffuse_definition` 且 EXR 文件存在的样本。旧定义或缺少 `D` 的样本会重新渲染。
- 多卡：`gpu_ids: [0,1]` + `workers_per_gpu: 2` → 最多并发 4 个 Blender 进程，每个空闲位置领取下一个资产，父进程合并清单。
