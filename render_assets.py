"""Render linear TokenLight components from standalone 3D assets.

Run with the regular project Python. This process reads config.yaml and starts
Blender with an internal JSON snapshot, so Blender does not need PyYAML.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Queue
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import traceback


SUPPORTED_ASSETS = {".glb", ".gltf", ".fbx", ".obj", ".blend"}
SUPPORTED_HDRIS = {".hdr", ".exr"}
PROGRESS_PREFIX = "__TOKENLIGHT_PROGRESS__"
POINT_LIGHT_SAMPLING = "directional_v2"
AMBIENT_DIFFUSE_DEFINITION = "world_on_minus_world_off_split_denoise_v2"


def parse_outer_args():
    parser = argparse.ArgumentParser(description="Render TokenLight components using the single config.yaml")
    parser.add_argument("--config", required=True)
    parser.add_argument("--repair-list", type=Path, help="已确认异常的 scene ID，每行一个")
    parser.add_argument("--repair-output", type=Path, help="存放定向重渲染结果的新目录")
    parser.add_argument("--rerender-all", type=Path, metavar="NEW_DIR",
                        help="按原 manifest 重渲染所有已收录视角到新目录")
    args = parser.parse_args()
    if args.rerender_all and (args.repair_list or args.repair_output):
        parser.error("--rerender-all 需要单独使用")
    if (args.repair_list is None) != (args.repair_output is None):
        parser.error("--repair-list 和 --repair-output 需要一起使用")
    return args


def auto_worker_threads(worker_count: int) -> int:
    """Divide the job's CPU budget among the Blender workers."""
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if allocation := os.environ.get("SLURM_CPUS_PER_TASK"):
        if allocation.isdecimal() and int(allocation) > 0:
            cpus = min(cpus, int(allocation))
    root = Path("/sys/fs/cgroup")
    try:
        groups = Path("/proc/self/cgroup").read_text().splitlines()
        relative = next((row[3:] for row in groups if row.startswith("0::")), "/")
        group = root / relative.lstrip("/")
        for directory in (group, *group.parents):
            if directory != root and root not in directory.parents:
                break
            quota_file = directory / "cpu.max"
            if quota_file.is_file():
                quota, period = quota_file.read_text().split()
                if quota != "max":
                    cpus = min(cpus, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return max(1, cpus // worker_count)


def selected_repair_jobs(list_path: Path | None, source_root: Path, assets: list[Path], asset_root: Path):
    requested = set(list_path.read_text(encoding="utf-8").split()) if list_path is not None else None
    if list_path is not None and not requested:
        raise ValueError("待修复的 scene ID 清单为空")
    indices = {asset.relative_to(asset_root).as_posix(): i for i, asset in enumerate(assets)}
    jobs = {}
    for split in ("train", "validation", "test"):
        manifest = source_root / "manifests" / f"{split}.jsonl"
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        for row in read_jsonl(manifest):
            sid = row["id"]
            if requested is None or sid in requested:
                index = indices[row["asset"]]
                view = int(sid.rsplit("_v", 1)[1])
                if make_scene_id(assets[index], asset_root, view) != sid or sid in jobs:
                    raise ValueError(f"原 manifest 中的场景标识冲突: {sid}")
                jobs[sid] = (index, str(assets[index]), view, split)
    if requested is not None and (missing := requested.difference(jobs)):
        raise ValueError(f"原 manifest 中找不到这些 scene ID: {sorted(missing)}")
    if not jobs:
        raise ValueError("原 manifest 中没有待重渲染的视角")
    return sorted(jobs.values())


def launch_blender(config_path: str, repair_list: Path | None = None, repair_output: Path | None = None) -> None:
    import yaml

    source = Path(config_path).expanduser().resolve()
    with source.open("r", encoding="utf-8") as handle:
        full_config = yaml.safe_load(handle)
    runtime = dict(full_config["render"])
    runtime.update(
        {
            "asset_root": full_config["paths"]["object_root"],
            "hdri_root": full_config["paths"].get("hdri_root"),
            "output_root": full_config["paths"]["render_output_root"],
            "source_config": str(source),
        }
    )
    output_root = Path(runtime["output_root"]).expanduser().resolve()
    if repair_output is not None:
        source_root = output_root
        # Replay scene generation with the original settings, even if the current
        # YAML has different sampling or lighting ranges.
        original = json.loads((source_root / "render_config.snapshot.json").read_text(encoding="utf-8"))
        output_root = repair_output.expanduser().resolve()
        for key in ("asset_root", "hdri_root", "blender_executable", "gpu_ids", "workers_per_gpu", "threads_per_worker"):
            if key in runtime:
                original[key] = runtime[key]
        runtime = original
        runtime.update(output_root=str(output_root), repair_source=str(source_root))
    asset_root = Path(runtime["asset_root"]).expanduser().resolve()
    assets = scan_files(asset_root, SUPPORTED_ASSETS)
    limit = runtime.get("asset_limit")
    if limit is not None:
        assets = assets[: int(limit)]
    if not assets:
        raise RuntimeError(f"没有找到支持的 3D asset: {asset_root}")
    gpu_ids = runtime.get("gpu_ids")
    if not isinstance(gpu_ids, list) or not gpu_ids:
        raise ValueError("render.gpu_ids 必须是非空 GPU 编号列表")
    gpu_ids = [int(gpu_id) for gpu_id in gpu_ids]
    if len(set(gpu_ids)) != len(gpu_ids) or any(gpu_id < 0 for gpu_id in gpu_ids):
        raise ValueError("render.gpu_ids 必须包含互不重复的非负 GPU 编号")
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu_devices = {gpu_id: str(gpu_id) for gpu_id in gpu_ids}
    if visible_devices is not None and str(runtime["device"]).upper() == "GPU":
        devices = [device.strip() for device in visible_devices.split(",") if device.strip()]
        if any(gpu_id >= len(devices) for gpu_id in gpu_ids):
            raise ValueError(
                f"gpu_ids {gpu_ids} 超出 CUDA_VISIBLE_DEVICES={visible_devices!r} 的可见范围"
            )
        gpu_devices = {gpu_id: devices[gpu_id] for gpu_id in gpu_ids}
    workers_per_gpu = int(runtime.get("workers_per_gpu", 1))
    if workers_per_gpu < 1:
        raise ValueError("render.workers_per_gpu 必须大于等于 1")
    if repair_output is not None:
        jobs = selected_repair_jobs(repair_list, source_root, assets, asset_root)
    else:
        split_by_asset = assign_splits(assets, runtime)
        jobs = [(index, str(asset), view, split_by_asset[asset])
                for index, asset in enumerate(assets)
                for view in range(int(runtime["views_per_asset"]))]
    by_asset = defaultdict(list)
    for job in jobs:
        by_asset[job[1]].append(job)
    if not by_asset:
        raise ValueError("没有待渲染的视角")
    worker_count = min(len(gpu_ids) * workers_per_gpu, len(by_asset))
    threads_per_worker = runtime.get("threads_per_worker", "auto")
    if str(threads_per_worker).lower() == "auto":
        threads_per_worker = auto_worker_threads(worker_count)
    else:
        threads_per_worker = int(threads_per_worker)
        if threads_per_worker < 1:
            raise ValueError("render.threads_per_worker 必须为 auto 或大于等于 1 的整数")

    output_root.mkdir(parents=True, exist_ok=repair_output is None)
    snapshot = output_root / "render_config.snapshot.json"
    snapshot.write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    failures = run_asset_workers(runtime, output_root, by_asset, gpu_ids, gpu_devices,
                                 worker_count, threads_per_worker)
    merge_worker_outputs(output_root, worker_count)
    if repair_output is not None and failures:
        raise RuntimeError(f"{failures} 个场景修复失败，详见 {output_root / 'render_errors.jsonl'}")


def run_asset_workers(runtime, output_root, by_asset, gpu_ids, gpu_devices, worker_count, threads):
    from tqdm.auto import tqdm

    pending = iter(by_asset.values())
    # New scenes sample the same sorted HDRI library; scan it once for the batch.
    hdri_paths = []
    if "repair_source" not in runtime and runtime.get("hdri_root"):
        library = Path(runtime["hdri_root"]).expanduser()
        hdri_paths = [str(path) for path in scan_files(library, SUPPORTED_HDRIS)]
    processes = {}
    events = Queue()
    recent_output = [deque(maxlen=80) for _ in range(worker_count)]
    totals = [defaultdict(list) for _ in range(worker_count)]
    failures = 0
    with TemporaryDirectory(prefix="render-asset-results-") as temporary, tqdm(
        total=sum(map(len, by_asset.values())), desc="render", unit="scene", dynamic_ncols=True
    ) as progress:
        def start_next(slot):
            batch = next(pending, None)
            if batch is None:
                return
            gpu_id = gpu_ids[slot % len(gpu_ids)]
            result_dir = Path(temporary) / str(batch[0][0])
            worker_config = {
                **runtime,
                "threads_per_worker": threads,
                "worker_index": slot,
                "worker_count": worker_count,
                "assigned_gpu_id": gpu_id,
                "asset_jobs": batch,
                "hdri_paths": hdri_paths,
                "report_first_error": not totals[slot].get("render_errors"),
            }
            snapshot = output_root / f"render_config.worker_{slot:03d}.snapshot.json"
            snapshot.write_text(json.dumps(worker_config, indent=2) + "\n", encoding="utf-8")
            command = [str(runtime["blender_executable"]), "--background", "--threads", str(threads),
                       "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--",
                       "--runtime-config", str(snapshot), "--result-dir", str(result_dir)]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu_devices[gpu_id]
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                env[key] = str(threads)
            recent_output[slot].clear()
            process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1, errors="replace")
            processes[slot] = (process, batch, result_dir)
            tqdm.write(f"Blender PID {process.pid} · GPU {gpu_id} · worker {slot} · {batch[0][1]} ({len(batch)} views)")
            Thread(target=forward_output, args=(slot, process, events), daemon=True).start()

        try:
            for slot in range(worker_count):
                start_next(slot)
            while processes:
                kind, slot, value = events.get()
                if kind == "done":
                    _, batch, result_dir = processes.pop(slot)
                    if value:
                        raise RuntimeError(f"Blender worker {slot} 失败 ({batch[0][1]}, code={value}):\n"
                                           + "\n".join(recent_output[slot]))
                    count = 0
                    for name in ("train", "validation", "test", "render_errors"):
                        path = result_dir / f"{name}.jsonl"
                        if not path.is_file():
                            raise FileNotFoundError(path)
                        rows = read_jsonl(path)
                        count += len(rows)
                        totals[slot][name].extend(rows)
                    if count != len(batch):
                        raise RuntimeError(f"{batch[0][1]}: 收到 {count}/{len(batch)} 个视角结果")
                    start_next(slot)
                    continue
                recent_output[slot].append(value.rstrip())
                if not value.startswith(PROGRESS_PREFIX):
                    if value.startswith("Cycles GPU:") or "Cycles GPU 初始化失败" in value:
                        tqdm.write(f"[worker {slot}] {value.rstrip()}")
                    continue
                event = json.loads(value[len(PROGRESS_PREFIX):])
                if event["event"] == "advance":
                    if event.get("failed"):
                        failures += 1
                        tqdm.write(f"FAILED worker {slot} {event['scene']}: {event['error']}")
                    progress.update(1)
                progress.set_postfix(worker=slot, scene=event["scene"], stage=event.get("stage", "done"), failed=failures)
        finally:
            for process, _, _ in processes.values():
                if process.poll() is None:
                    process.terminate()
            for process, _, _ in processes.values():
                process.wait()

    for slot, result in enumerate(totals):
        directory = output_root / "render_workers" / f"worker_{slot:03d}"
        for name, rows in result.items():
            write_jsonl(directory / f"{name}.jsonl", rows)
    return failures


def forward_output(worker_index: int, process: subprocess.Popen, events: Queue) -> None:
    assert process.stdout is not None
    with process.stdout as stream:
        for line in stream:
            events.put(("line", worker_index, line))
    events.put(("done", worker_index, process.wait()))


def merge_worker_outputs(output_root: Path, worker_count: int) -> None:
    rows = {"train": [], "validation": [], "test": []}
    errors = []
    for worker_index in range(worker_count):
        worker_root = output_root / "render_workers" / f"worker_{worker_index:03d}"
        for split in rows:
            rows[split].extend(read_jsonl(worker_root / f"{split}.jsonl"))
        errors.extend(read_jsonl(worker_root / "render_errors.jsonl"))
    for split, split_rows in rows.items():
        write_jsonl(
            output_root / "manifests" / f"{split}.jsonl",
            sorted(split_rows, key=lambda row: row["id"]),
        )
    write_jsonl(output_root / "render_errors.jsonl", errors)
    print(
        f"Done: {len(rows['train'])} train, {len(rows['validation'])} validation, "
        f"{len(rows['test'])} test, {len(errors)} failed",
        flush=True,
    )


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def blender_main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-config", required=True)
    parser.add_argument("--result-dir", type=Path)
    args = parser.parse_args(argv)
    config = json.loads(Path(args.runtime_config).read_text(encoding="utf-8"))
    asset_root = Path(config["asset_root"]).expanduser().resolve()
    output_root = Path(config["output_root"]).expanduser().resolve()
    configure_render(config)
    worker_index = int(config.get("worker_index", 0))
    worker_count = int(config.get("worker_count", 1))
    # Environment probe: answers Blender-version / API questions without a rerun.
    try:
        probe_scene = bpy.context.scene
        (output_root / f"blender_env.worker_{worker_index:03d}.json").write_text(
            json.dumps(
                {
                    "blender": bpy.app.version_string,
                    "python": sys.version.split()[0],
                    "scene_has_use_nodes": hasattr(probe_scene, "use_nodes"),
                    "scene_has_node_tree": hasattr(probe_scene, "node_tree"),
                    "scene_has_compositing_node_group": hasattr(
                        probe_scene, "compositing_node_group"
                    ),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    except Exception:
        pass
    hdri_paths = [Path(path) for path in config.get("hdri_paths", [])]
    if "hdri_paths" not in config and "repair_source" not in config and config.get("hdri_root"):
        hdri_paths = scan_files(Path(config["hdri_root"]).expanduser(), SUPPORTED_HDRIS)
    jobs = config.get("asset_jobs", config.get("repair_jobs"))
    if jobs is None:
        assets = scan_files(asset_root, SUPPORTED_ASSETS)
        if config.get("asset_limit") is not None:
            assets = assets[: int(config["asset_limit"])]
        if not assets:
            raise RuntimeError(f"没有找到支持的 3D asset: {asset_root}")
        split_by_asset = assign_splits(assets, config)
        jobs = [
            (index, assets[index], view, split_by_asset[assets[index]])
            for index in range(worker_index, len(assets), worker_count)
            for view in range(int(config["views_per_asset"]))
        ]
    if len({job[1] for job in jobs}) > 1:
        raise ValueError("一个 Blender 进程只接收一个物体。请用 bash data.sh 启动多物体任务。")
    rows = {"train": [], "validation": [], "test": []}
    errors = []
    wrote_trace = not config.get("report_first_error", True)
    seed = int(config["split_seed"])
    for asset_index, path, view_index, split in jobs:
        asset_path = Path(path)
        rng = random.Random(seed + asset_index * 1000 + view_index)
        try:
            previous = None
            if "repair_source" in config:
                sid = make_scene_id(asset_path, asset_root, view_index)
                source_path = Path(config["repair_source"]) / "components" / sid / "metadata.json"
                previous = json.loads(source_path.read_text(encoding="utf-8"))
            metadata = render_scene(asset_path, asset_root, output_root, hdri_paths, view_index, config, rng, previous)
            if previous is not None:
                for key in ("asset", "asset_scale", "hdri", "camera", "canonical", "point_lights", "in_scene_lights"):
                    if metadata[key] != previous[key]:
                        raise ValueError(f"{sid}: 重渲染的 {key} 与原标签不一致")
            rows[split].append(metadata)
            emit_progress("advance", scene=metadata["id"], split=split, failed=False)
        except Exception as error:
            formatted = traceback.format_exc()
            record = {
                "asset": str(asset_path),
                "view": view_index,
                "error": repr(error),
                "traceback": formatted,
            }
            errors.append(record)
            if not wrote_trace:
                # One full traceback per worker: the parent only forwards
                # progress lines, so persist it next to the snapshots.
                wrote_trace = True
                try:
                    trace_path = (
                        output_root
                        / f"render_first_error.worker_{worker_index:03d}.txt"
                    )
                    trace_path.write_text(
                        f"asset: {asset_path}\nview: {view_index}\n\n{formatted}",
                        encoding="utf-8",
                    )
                except OSError:
                    pass
                print(formatted, flush=True)
            emit_progress(
                "advance",
                scene=f"{asset_path.name}:v{view_index:02d}",
                split=split,
                failed=True,
                error=repr(error),
            )
            if bool(config.get("fail_fast", False)):
                raise
    worker_root = args.result_dir or (output_root / "render_workers" / f"worker_{worker_index:03d}")
    for split, split_rows in rows.items():
        write_jsonl(worker_root / f"{split}.jsonl", split_rows)
    write_jsonl(worker_root / "render_errors.jsonl", errors)
    print(
        f"Done: {len(rows['train'])} train, {len(rows['validation'])} validation, "
        f"{len(rows['test'])} test, {len(errors)} failed",
        flush=True,
    )


def emit_progress(event: str, **payload) -> None:
    print(PROGRESS_PREFIX + json.dumps({"event": event, **payload}), flush=True)


def scan_files(root: Path, suffixes: set[str]) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(root)
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in suffixes)


def assign_splits(assets: list[Path], config: dict) -> dict[Path, str]:
    fractions = [float(config["train_fraction"]), float(config["validation_fraction"]), float(config["test_fraction"])]
    if not math.isclose(sum(fractions), 1.0, abs_tol=1e-6):
        raise ValueError("render train/validation/test fraction 之和必须为 1")
    shuffled = list(assets)
    random.Random(int(config["split_seed"])).shuffle(shuffled)
    validation_count = round(len(assets) * fractions[1])
    test_count = round(len(assets) * fractions[2])
    validation = set(shuffled[:validation_count])
    test = set(shuffled[validation_count : validation_count + test_count])
    return {asset: "validation" if asset in validation else "test" if asset in test else "train" for asset in assets}


def clear_scene() -> None:
    # Release the Cycles session while its image datablocks are still alive.
    # The next GLB import can reuse their addresses for different packed textures.
    render = bpy.context.scene.render
    if render.use_persistent_data:
        render.use_persistent_data = False
        render.use_persistent_data = True
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for collection in (
        bpy.data.worlds, bpy.data.meshes, bpy.data.armatures, bpy.data.curves,
        bpy.data.materials, bpy.data.images, bpy.data.lights, bpy.data.cameras,
    ):
        for block in list(collection):
            if block.users == 0:
                collection.remove(block)


def import_asset(path: Path):
    before = set(bpy.data.objects)
    suffix = path.suffix.lower()
    if suffix in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif suffix == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    elif suffix == ".obj":
        (bpy.ops.wm.obj_import if hasattr(bpy.ops.wm, "obj_import") else bpy.ops.import_scene.obj)(filepath=str(path))
    elif suffix == ".blend":
        with bpy.data.libraries.load(str(path), link=False) as (source, target):
            target.objects = source.objects
        for obj in target.objects:
            if obj is not None:
                bpy.context.collection.objects.link(obj)
    imported = [obj for obj in bpy.data.objects if obj not in before]
    for obj in [item for item in imported if item.type in {"LIGHT", "CAMERA"}]:
        bpy.data.objects.remove(obj, do_unlink=True)
    imported = [obj for obj in imported if obj.name in bpy.data.objects]
    meshes = [obj for obj in imported if obj.type == "MESH"]
    if not meshes:
        raise ValueError("asset 不包含 mesh")
    return imported, meshes


def world_bounds(meshes):
    points = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    minimum = Vector(tuple(min(point[index] for point in points) for index in range(3)))
    maximum = Vector(tuple(max(point[index] for point in points) for index in range(3)))
    return minimum, maximum


def normalize_asset(objects, meshes, size: float) -> float:
    root = bpy.data.objects.new("AssetRoot", None)
    bpy.context.collection.objects.link(root)
    for obj in objects:
        if obj.parent is None:
            matrix = obj.matrix_world.copy()
            obj.parent = root
            obj.matrix_world = matrix
    minimum, maximum = world_bounds(meshes)
    center = (minimum + maximum) * 0.5
    extent = max(maximum[index] - minimum[index] for index in range(3))
    if extent <= 1e-8:
        raise ValueError("asset bounding box 为零")
    scale = size / extent
    root.scale = (scale,) * 3
    root.location = -center * scale
    bpy.context.view_layer.update()
    minimum, _ = world_bounds(meshes)
    root.location.z -= minimum.z
    bpy.context.view_layer.update()
    return scale


def add_stage(config: dict) -> None:
    size = float(config["ground_size"])
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, 0))
    material = bpy.data.materials.new("StageMaterial")
    material.diffuse_color = tuple(config["stage_color"])
    bpy.context.object.data.materials.append(material)
    if config["add_back_wall"]:
        bpy.ops.mesh.primitive_plane_add(
            size=size, location=(0, size * 0.25, size * 0.25), rotation=(math.pi / 2, 0, 0)
        )
        bpy.context.object.data.materials.append(material)


def look_at(obj, target) -> None:
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def add_camera(config: dict, rng: random.Random):
    distance = float(config["camera_distance"])
    yaw = math.radians(rng.uniform(*config["camera_yaw_degrees"]))
    pitch = math.radians(rng.uniform(*config["camera_pitch_degrees"]))
    target = Vector((0, 0, float(config["camera_target_height"])))
    location = target + Vector(
        (distance * math.sin(yaw) * math.cos(pitch), -distance * math.cos(yaw) * math.cos(pitch), distance * math.sin(pitch))
    )
    camera_data = bpy.data.cameras.new("Camera")
    camera = bpy.data.objects.new("Camera", camera_data)
    bpy.context.collection.objects.link(camera)
    camera.location = location
    camera_data.lens = float(config["camera_focal_length"])
    look_at(camera, target)
    bpy.context.scene.camera = camera
    return camera, target


def camera_to_world(camera, target, position):
    forward = (target - camera.location).normalized()
    right = forward.cross(Vector((0, 0, 1))).normalized()
    up = right.cross(forward).normalized()
    return target + right * position[0] + forward * position[1] + up * position[2]


def configure_world(hdri: Path | None):
    world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes.clear()
    output = world.node_tree.nodes.new("ShaderNodeOutputWorld")
    background = world.node_tree.nodes.new("ShaderNodeBackground")
    background.inputs["Strength"].default_value = 1.0
    if hdri:
        environment = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
        environment.image = bpy.data.images.load(str(hdri), check_existing=True)
        world.node_tree.links.new(environment.outputs["Color"], background.inputs["Color"])
    else:
        background.inputs["Color"].default_value = (0.18, 0.18, 0.18, 1)
    world.node_tree.links.new(background.outputs["Background"], output.inputs["Surface"])
    return background


def configure_render(config: dict) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT" if config["engine"] == "EEVEE" else "CYCLES"
    scene.render.resolution_x = scene.render.resolution_y = int(config["resolution"])
    scene.render.resolution_percentage = 100
    threads_per_worker = config.get("threads_per_worker", "auto")
    if str(threads_per_worker).lower() == "auto":
        scene.render.threads_mode = "AUTO"
    else:
        scene.render.threads_mode = "FIXED"
        scene.render.threads = int(threads_per_worker)
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "16"
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    scene.render.use_persistent_data = bool(config.get("persistent_data", True))
    if scene.render.engine == "CYCLES":
        scene.cycles.samples = int(config["samples"])
        scene.cycles.use_denoising = bool(config["denoise"])
        if str(config["device"]).upper() == "GPU":
            try:
                preferences = bpy.context.preferences.addons["cycles"].preferences
                compute_device_type = str(config["compute_device_type"]).upper()
                preferences.compute_device_type = compute_device_type
                preferences.get_devices()
                enabled_devices = []
                for device in preferences.devices:
                    device.use = device.type == compute_device_type
                    if device.use:
                        enabled_devices.append(device.name)
                if not enabled_devices:
                    raise RuntimeError(f"没有找到 Cycles {compute_device_type} 设备")
                scene.cycles.device = "GPU"
                scene.cycles.denoising_use_gpu = scene.cycles.use_denoising and bool(
                    config.get("denoising_use_gpu", False)
                )
                print(f"Cycles GPU: {', '.join(enabled_devices)}", flush=True)
            except Exception as error:
                if bool(config.get("require_gpu", False)):
                    raise RuntimeError(f"Cycles GPU 初始化失败且 require_gpu=true: {error}") from error
                print(f"Cycles GPU 初始化失败，回退 CPU: {error}", flush=True)
                scene.cycles.device = "CPU"


PASS_SOCKETS = {
    # Blender 4.5 renamed the Render Layers passes to short identifiers:
    # "Diffuse Color" -> "DiffCol", "Diffuse Direct" -> "DiffDir",
    # "Diffuse Indirect" -> "DiffInd".  Every key lists its known spellings and
    # the first available socket wins, so 4.2-4.5 all resolve.
    "albedo": ("Diffuse Color", "DiffCol"),
    "normal_world": ("Normal",),
    "object_index": ("IndexOB", "Object Index"),
    "direct": ("Diffuse Direct", "DiffDir"),
    "indirect": ("Diffuse Indirect", "DiffInd"),
    "color": ("Diffuse Color", "DiffCol"),
}


def _compositor_tree():
    """Return ``(node_tree, source)`` for the scene compositor, across versions.

    Blender 4.5+/5.x moved the scene compositor to ``compositing_node_group``;
    older releases use ``Scene.node_tree`` behind ``Scene.use_nodes``.
    """
    scene = bpy.context.scene
    tree = getattr(scene, "compositing_node_group", None)
    if tree is not None:
        return tree, "compositing_node_group"
    if hasattr(scene, "use_nodes"):
        scene.use_nodes = True
    tree = getattr(scene, "node_tree", None)
    if tree is None:
        raise RuntimeError(
            "cannot resolve the compositor node tree on Blender "
            f"{bpy.app.version_string}: neither scene.compositing_node_group nor "
            "scene.node_tree is available"
        )
    return tree, "node_tree"


def _set_file_output_prefix(node, path: str) -> str:
    """Set a File Output node's filename prefix, across Blender versions.

    ``file_slots`` was replaced by ``file_output_items`` in newer releases, so
    both are probed instead of assuming one.
    """
    slots = getattr(node, "file_slots", None)
    if slots is not None and len(slots):
        slots[0].path = path
        return "file_slots"
    items = getattr(node, "file_output_items", None)
    if items is not None and len(items):
        items[0].path = path
        return "file_output_items"
    raise RuntimeError(
        f"{node.bl_idname} exposes neither file_slots nor file_output_items on "
        f"Blender {bpy.app.version_string}"
    )


def _render_layer_socket(layers, candidates):
    """Resolve a render-layer pass socket, tolerating renamed sockets.

    ``candidates`` is either one name or a sequence of accepted spellings; the
    first socket that exists wins.  Failing that, the message lists the names
    the node really exposes.
    """
    if isinstance(candidates, str):
        candidates = (candidates,)
    for name in candidates:
        socket = layers.outputs.get(name)
        if socket is not None:
            return socket
    available = ", ".join(output.name for output in layers.outputs)
    raise RuntimeError(
        f"none of the render layer passes {tuple(candidates)} is available on "
        f"Blender {bpy.app.version_string}; available: {available}"
    )


def configure_passes() -> None:
    """Enable Cycles passes and build the compositor outputs that write them.

    Only ``CompositorNodeOutputFile`` is used, so the graph stays compatible
    across Blender versions: every derived quantity (irradiance, camera-space
    normals) is computed in Python from the raw passes instead of with
    compositor maths.
    """
    scene = bpy.context.scene
    view_layer = scene.view_layers[0]
    view_layer.use_pass_diffuse_color = True
    view_layer.use_pass_diffuse_direct = True
    view_layer.use_pass_diffuse_indirect = True
    view_layer.use_pass_normal = True
    view_layer.use_pass_object_index = True
    tree, _source = _compositor_tree()
    if tree is None:
        raise RuntimeError("compositor node tree is unavailable")
    if hasattr(tree, "nodes"):
        for node in list(tree.nodes):
            if node.name.startswith("LC_PASS_"):
                tree.nodes.remove(node)
    layers = next((node for node in tree.nodes if node.type == "R_LAYERS"), None)
    if layers is None:
        layers = tree.nodes.new("CompositorNodeRLayers")
    for key, socket in PASS_SOCKETS.items():
        output = tree.nodes.new("CompositorNodeOutputFile")
        output.name = f"LC_PASS_{key}"
        output.base_path = str(Path(bpy.context.blend_data.filepath or ".").parent)
        image_format = getattr(output, "format", None)
        if image_format is not None:
            image_format.file_format = "OPEN_EXR"
            image_format.color_depth = "16"
            image_format.color_mode = "RGB"
        _set_file_output_prefix(output, f"{key}_")
        output.mute = True
        if not len(output.inputs):
            raise RuntimeError(
                f"{output.bl_idname} has no input socket on Blender "
                f"{bpy.app.version_string}"
            )
        tree.links.new(_render_layer_socket(layers, socket), output.inputs[0])


def _pass_outputs():
    try:
        tree, _source = _compositor_tree()
    except RuntimeError:
        return []
    if tree is None or not hasattr(tree, "nodes"):
        return []
    return [
        node
        for node in tree.nodes
        if node.name.startswith("LC_PASS_") and node.type == "OUTPUT_FILE"
    ]


def _mute_all_passes() -> None:
    for node in _pass_outputs():
        node.mute = True


def render_with_passes(
    passes_dir: Path,
    keys,
    *,
    combined_path: Path | None = None,
    samples: int | None = None,
    film_transparent: bool | None = None,
) -> dict[str, Path]:
    """Render one still and return the requested raw Cycles passes.

    ``combined_path`` writes the normal combined image as well; when it is
    ``None`` only the passes reach disk.  ``keys`` must be a subset of
    :data:`PASS_SOCKETS`.
    """
    scene = bpy.context.scene
    outputs = {node.name[len("LC_PASS_") :]: node for node in _pass_outputs()}
    missing = [key for key in keys if key not in outputs]
    if missing:
        raise RuntimeError(
            f"pass outputs are not configured (missing {missing}); call configure_passes first"
        )
    passes_dir.mkdir(parents=True, exist_ok=True)
    if combined_path is not None:
        combined_path.parent.mkdir(parents=True, exist_ok=True)
    saved = {
        "filepath": scene.render.filepath,
        "film_transparent": scene.render.film_transparent,
        "samples": scene.cycles.samples if scene.render.engine == "CYCLES" else None,
        "denoising": scene.cycles.use_denoising if scene.render.engine == "CYCLES" else None,
    }
    try:
        if samples is not None and scene.render.engine == "CYCLES":
            scene.cycles.samples = int(samples)
        if film_transparent is not None:
            scene.render.film_transparent = bool(film_transparent)
        active = set(keys)
        for key, node in outputs.items():
            node.mute = key not in active
            node.base_path = str(passes_dir)
            _set_file_output_prefix(node, f"{key}_")
        scene.render.filepath = str(
            combined_path if combined_path is not None else passes_dir / "_unused.exr"
        )
        bpy.ops.render.render(write_still=combined_path is not None)
        result: dict[str, Path] = {}
        for key in keys:
            matches = sorted(passes_dir.glob(f"{key}_*.exr"))
            if not matches:
                raise RuntimeError(f"pass {key!r} was not written to {passes_dir}")
            target = passes_dir / f"{key}.exr"
            if target.exists():
                target.unlink()
            matches[-1].rename(target)
            for leftover in matches[:-1]:
                leftover.unlink(missing_ok=True)
            result[key] = target
        return result
    finally:
        scene.render.filepath = saved["filepath"]
        scene.render.film_transparent = saved["film_transparent"]
        if scene.render.engine == "CYCLES":
            if saved["samples"] is not None:
                scene.cycles.samples = saved["samples"]
            if saved["denoising"] is not None:
                scene.cycles.use_denoising = saved["denoising"]
        _mute_all_passes()


_INTRINSIC_MODULE = None


def _load_intrinsic_module():
    """Load the sibling ``intrinsic.py`` without importing a package.

    The Blender-side renderer is executed by path, so the script directory is not
    necessarily on ``sys.path``.  Loading the pure-NumPy helpers by file keeps a
    single implementation of the irradiance maths.
    """
    global _INTRINSIC_MODULE
    if _INTRINSIC_MODULE is None:
        import importlib.util as _importlib_util

        module_path = Path(__file__).resolve().parent / "intrinsic.py"
        spec = _importlib_util.spec_from_file_location(
            "datasimplecompose_intrinsic", module_path
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load intrinsic helpers: {module_path}")
        module = _importlib_util.module_from_spec(spec)
        # dataclasses resolves annotations through sys.modules[cls.__module__],
        # so the module must be registered before exec_module runs.
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(spec.name, None)
            raise
        _INTRINSIC_MODULE = module
    return _INTRINSIC_MODULE


_COORDINATES_MODULE = None


def _load_coordinates_module():
    """Load the sibling ``coordinates.py`` (camera-space and image-plane maths)."""
    global _COORDINATES_MODULE
    if _COORDINATES_MODULE is None:
        import importlib.util as _importlib_util

        module_path = Path(__file__).resolve().parent / "coordinates.py"
        spec = _importlib_util.spec_from_file_location(
            "datasimplecompose_coordinates", module_path
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load coordinate helpers: {module_path}")
        module = _importlib_util.module_from_spec(spec)
        # coordinates.py defines frozen dataclasses and dataclasses looks the
        # class module up in sys.modules while processing them, so register the
        # module first (otherwise None.__dict__ is raised).
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(spec.name, None)
            raise
        _COORDINATES_MODULE = module
    return _COORDINATES_MODULE


PASSES_DEFAULTS = {
    "enabled": False,
    "albedo": True,
    "normal": True,
    "irradiance": True,
    "irradiance_mode": "derived",
    "normal_space": "camera",
    "save_normal_world": False,
    "pass_samples": 1,
    "eps": 0.001,
    "denoise_passes": False,
    "require_textures": False,
    "min_base_color_linked_ratio": 0.9,
    "max_magenta_ratio": None,
}


def passes_config(config: dict) -> dict:
    """Merge ``render.passes`` with the defaults above."""
    value = config.get("passes") or {}
    if not isinstance(value, dict):
        raise TypeError("render.passes 必须是 mapping")
    return {**PASSES_DEFAULTS, **value}


def camera_intrinsics(camera) -> dict:
    """Pinhole intrinsics for the OpenCV camera frame.

    ``u = fx * X / Z + cx`` and ``v = fy * Y / Z + cy`` with ``X`` right, ``Y``
    down and ``Z`` the forward depth.  Blender's ``shift_x``/``shift_y`` move the
    frame instead of rotating the camera, so they offset the principal point.
    """
    scene = bpy.context.scene
    render = scene.render
    width = render.resolution_x * render.resolution_percentage // 100
    height = render.resolution_y * render.resolution_percentage // 100
    frame = camera.data.view_frame(scene=scene)
    left, right = sorted({corner.x / -corner.z for corner in frame})
    bottom, top = sorted({corner.y / -corner.z for corner in frame})
    fx = width / (right - left)
    fy = height / (top - bottom)
    return {
        "width": width,
        "height": height,
        "fx": fx,
        "fy": fy,
        "cx": -left * fx,
        "cy": top * fy,
    }


def camera_block(camera, target) -> dict:
    """Camera metadata shared by the renderer and the coordinate converter."""
    return {
        "location": [float(value) for value in camera.location],
        "rotation_euler": [float(value) for value in camera.rotation_euler],
        "focal_length": float(camera.data.lens),
        "target": [float(value) for value in target],
        "coordinate_space": "blender_world_meter",
        "strategy": "generated_target_visible",
        "shift_x": float(camera.data.shift_x),
        "shift_y": float(camera.data.shift_y),
        "sensor_width": float(camera.data.sensor_width),
        "sensor_fit": str(camera.data.sensor_fit),
        "angle_x": float(camera.data.angle_x),
        "angle_y": float(camera.data.angle_y),
        "resolution": {
            "width": int(bpy.context.scene.render.resolution_x),
            "height": int(bpy.context.scene.render.resolution_y),
        },
        "intrinsics": camera_intrinsics(camera),
    }


def canonical_block(target, size: float) -> dict:
    return {
        "origin": [float(value) for value in target],
        "asset_size": float(size),
        "position_axes": "x=right,y=camera-forward,z=up",
        "units": "meter",
    }


def render_pass_reference(
    directory: Path,
    config: dict,
    *,
    save: tuple[str, ...] = ("albedo", "normal_world"),
) -> dict[str, Path]:
    """Render the unlit reference passes (albedo + world normals) once.

    ``pass_samples`` (default 1) and ``film_transparent`` keep this reference
    independent of the lighting render so ``albedo`` equals Cycles' Diffuse
    Color and empty background pixels stay at zero for ``valid_mask``.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    keys = [key for key in save if key in PASS_SOCKETS]
    return render_with_passes(
        directory,
        keys,
        samples=int(config.get("pass_samples", 1)),
        film_transparent=True,
    )


def read_linear_image(path: Path):
    """Load an EXR as a top-down float32 HxWx3 array (Blender stores rows bottom-up)."""
    import numpy as np

    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        image.colorspace_settings.name = "Non-Color"
        width, height = image.size
        if width == 0 or height == 0:
            raise ValueError(f"cannot read image size from {path}")
        buffer = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(buffer)
        pixels = buffer.reshape(height, width, 4)
        return np.flipud(pixels)[:, :, :3].copy()
    finally:
        bpy.data.images.remove(image)


def save_linear_image(path: Path, array) -> None:
    """Write a top-down float32 HxWx3 array as a 16-bit linear EXR."""
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(array, dtype=np.float32)
    if data.ndim != 3 or data.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got {data.shape}")
    height, width = data.shape[:2]
    rgba = np.ones((height, width, 4), dtype=np.float32)
    rgba[:, :, :3] = data
    image = bpy.data.images.new(path.stem, width=width, height=height, alpha=False, float_buffer=True)
    try:
        image.colorspace_settings.name = "Non-Color"
        image.pixels.foreach_set(np.flipud(rgba).ravel())
        image.file_format = "OPEN_EXR"
        image.filepath_raw = str(path)
        image.save()
    finally:
        bpy.data.images.remove(image)


def save_mask_image(path: Path, mask) -> None:
    """Write a boolean/sampled mask as an 8-bit grayscale PNG."""
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(mask).astype(np.float32)
    if values.ndim != 2:
        raise ValueError(f"expected HxW mask, got {values.shape}")
    height, width = values.shape
    rgba = np.ones((height, width, 4), dtype=np.float32)
    rgba[:, :, :3] = values[:, :, None]
    image = bpy.data.images.new(path.stem, width=width, height=height, alpha=False)
    try:
        image.colorspace_settings.name = "Non-Color"
        image.pixels.foreach_set(np.flipud(rgba).ravel())
        image.file_format = "PNG"
        image.filepath_raw = str(path)
        image.save()
    finally:
        bpy.data.images.remove(image)


def _reachable_image_node(principled):
    """Return the first Image Texture node feeding ``principled`` Base Color.

    Walks upstream through node links so a Base Color driven by a small node
    group still resolves to its image.  Returns ``None`` when the chain does not
    end at an image (e.g. a pure colour or an opaque node group).
    """
    base = principled.inputs.get("Base Color") if principled is not None else None
    if base is None or not base.is_linked:
        return None
    seen = set()
    stack = [link.from_node for link in base.links]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.type == "TEX_IMAGE":
            return node
        for socket in getattr(node, "inputs", []):
            for link in socket.links:
                stack.append(link.from_node)
    return None


def _image_state(image) -> tuple[bool, list[int]]:
    """Return ``(exists, [width, height])`` for a Blender image datablock."""
    path = bpy.path.abspath(image.filepath) if image.filepath else ""
    exists = bool(image.packed_file) or (bool(path) and Path(path).is_file())
    return exists, [int(image.size[0]), int(image.size[1])]


def audit_materials() -> dict:
    """Summarise whether materials actually link their textures.

    A material counts as *textured* when its node tree contains an Image Texture
    node.  ``base_color_linked_ratio`` is computed over that subset only, so
    deliberately flat materials never look like failures.  ``base_color_linked``
    additionally requires the Base Color image to exist on disk with a non-zero
    size, treating a missing/empty placeholder as "not connected".
    """
    rows: list[dict] = []
    textured = 0
    base_linked = 0
    linked_without_image = 0
    unknown = 0
    missing: list[dict] = []
    for material in bpy.data.materials:
        entry: dict = {"material": material.name, "has_nodes": bool(material.use_nodes)}
        if not material.use_nodes or material.node_tree is None:
            rows.append(entry)
            continue
        nodes = material.node_tree.nodes
        image_nodes = [node for node in nodes if node.type == "TEX_IMAGE"]
        principled = next((node for node in nodes if node.type == "BSDF_PRINCIPLED"), None)
        for node in image_nodes:
            image = node.image
            if image is None:
                continue
            exists, _size = _image_state(image)
            if not exists:
                path = bpy.path.abspath(image.filepath) if image.filepath else ""
                missing.append({"material": material.name, "path": path})
        base_node = _reachable_image_node(principled)
        base_image = base_node.image if base_node is not None else None
        image_exists = None
        image_size = None
        linked = False
        if base_image is not None:
            image_exists, image_size = _image_state(base_image)
            linked = bool(image_exists and image_size[0] > 0 and image_size[1] > 0)
            if not linked:
                path = bpy.path.abspath(base_image.filepath) if base_image.filepath else ""
                missing.append({"material": material.name, "path": path})
        elif principled is not None and principled.inputs.get("Base Color") is not None and principled.inputs["Base Color"].is_linked:
            # Base Color is driven by something we cannot resolve to an image.
            unknown += 1
        if image_nodes:
            textured += 1
            if linked:
                base_linked += 1
        elif linked:
            linked_without_image += 1

        def input_linked(name: str) -> bool:
            socket = principled.inputs.get(name) if principled is not None else None
            return bool(socket is not None and socket.is_linked)

        entry.update(
            {
                "principled": principled is not None,
                "base_color_linked": linked,
                "base_color_image": base_image.name if base_image is not None else None,
                "image_exists": image_exists,
                "image_size": image_size,
                "textured": bool(image_nodes),
                "normal_linked": input_linked("Normal"),
                "metallic_linked": input_linked("Metallic"),
                "roughness_linked": input_linked("Roughness"),
            }
        )
        rows.append(entry)
    denominator = max(textured - unknown, 0)
    return {
        "materials": len(bpy.data.materials),
        "textured": textured,
        "textured_materials": textured,
        "base_color_linked": base_linked,
        "base_color_linked_ratio": (base_linked / denominator) if denominator else None,
        "unknown_materials": unknown,
        "linked_without_image": linked_without_image,
        "missing_image_files": len(missing),
        "missing_examples": [item["path"] for item in missing[:10]],
        "rows": rows,
    }


def add_light(name: str, kind: str, location, energy: float, radius: float):
    data = bpy.data.lights.new(name, kind)
    data.energy = energy
    if kind == "POINT":
        data.shadow_soft_size = radius
    else:
        data.shape = "DISK"
        data.size = radius
    light = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(light)
    light.location = location
    return light


def add_fixture(name: str, location, size: float):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=size, location=location)
    fixture = bpy.context.object
    fixture.name = name
    material = bpy.data.materials.new(f"{name}Material")
    material.use_nodes = True
    principled = material.node_tree.nodes.get("Principled BSDF")
    principled.inputs["Base Color"].default_value = (0.08, 0.08, 0.08, 1.0)
    principled.inputs["Roughness"].default_value = 0.35
    set_fixture_emission(material, (1.0, 1.0, 1.0, 1.0), 0.0)
    fixture.data.materials.append(material)
    return fixture, material


def set_fixture_emission(material, color, strength: float) -> None:
    principled = material.node_tree.nodes.get("Principled BSDF")
    color_input = principled.inputs.get("Emission Color")
    if color_input is None:
        color_input = principled.inputs.get("Emission")
    strength_input = principled.inputs.get("Emission Strength")
    if color_input is None:
        raise RuntimeError("当前 Blender Principled BSDF 没有 emission 输入")
    color_input.default_value = color if strength > 0 else (0.0, 0.0, 0.0, 1.0)
    if strength_input is not None:
        strength_input.default_value = strength


def create_fixtures(camera, target, config: dict, rng: random.Random) -> list[dict]:
    from itertools import product

    from bpy_extras.object_utils import world_to_camera_view

    scene = bpy.context.scene
    bpy.context.view_layer.update()
    origin = camera.matrix_world.translation
    rotation = camera.matrix_world.to_3x3()
    radius = float(config["in_scene_fixture_size"])
    corners = [rotation @ Vector(offset) * radius for offset in product((-1, 1), repeat=3)]
    fixtures = []
    ranges = config["in_scene_position_ranges"]

    def clear_in_view(center, depsgraph):
        if center.z <= radius:
            return False
        projected = [world_to_camera_view(scene, camera, center + corner) for corner in corners]
        if any(
            not (0 <= p.x <= 1 and 0 <= p.y <= 1 and camera.data.clip_start < p.z < camera.data.clip_end)
            for p in projected
        ):
            return False
        # Probe the projected sphere from the camera, including near its edge.
        # Trace through the sphere volume to reject intersecting geometry too.
        bounds = [(min(p[i] for p in projected), max(p[i] for p in projected)) for i in (0, 1)]
        frame = camera.data.view_frame(scene=scene)
        left, right = sorted({p.x / -p.z for p in frame})
        bottom, top = sorted({p.y / -p.z for p in frame})
        delta = center - origin
        for i, j in product(range(13), repeat=2):
            u = bounds[0][0] + (bounds[0][1] - bounds[0][0]) * i / 12
            v = bounds[1][0] + (bounds[1][1] - bounds[1][0]) * j / 12
            ray = (rotation @ Vector((left + (right - left) * u, bottom + (top - bottom) * v, -1))).normalized()
            along = delta.dot(ray)
            discriminant = radius ** 2 - (delta - along * ray).length_squared
            if discriminant >= 0 and scene.ray_cast(depsgraph, origin, ray, distance=along + math.sqrt(discriminant))[0]:
                return False
        return True

    for index in range(int(config["in_scene_lights_per_scene"])):
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for _ in range(128):
            canonical = [rng.uniform(*ranges[axis]) for axis in ("x", "y", "z")]
            world_position = camera_to_world(camera, target, canonical)
            if clear_in_view(world_position, depsgraph):
                break
        else:
            raise ValueError(f"No fully visible in-scene fixture position for fixture {index} in configured ranges")
        mesh, material = add_fixture(f"Fixture{index:03d}", world_position, radius)
        bpy.context.view_layer.update()
        fixtures.append(
            {
                "mesh": mesh,
                "material": material,
                "position": canonical,
                "world_position": world_position,
            }
        )
    return fixtures


def remove_light(light) -> None:
    data = light.data
    bpy.data.objects.remove(light, do_unlink=True)
    if data.users == 0:
        bpy.data.lights.remove(data)


def sample_point_lights(meshes, camera, config, rng, count):
    """Sample directional point lights with clearance from scene surfaces."""
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils.bvhtree import BVHTree

    def build_bvh(objects):
        vertices, faces = [], []
        for obj in objects:
            evaluated = obj.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh()
            try:
                offset = len(vertices)
                vertices.extend(evaluated.matrix_world @ v.co for v in mesh.vertices)
                faces.extend(tuple(offset + i for i in face.vertices) for face in mesh.polygons)
            finally:
                evaluated.to_mesh_clear()
        return BVHTree.FromPolygons(vertices, faces)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    asset = build_bvh(meshes)
    stage = build_bvh(obj for obj in bpy.context.scene.objects if obj.type == "MESH" and obj not in meshes)
    low, high = world_bounds(meshes)
    center, half = (high + low) * 0.5, (high - low) * 0.5
    size = max(high - low)
    up = Vector((0, 0, 1))
    front = camera.location - center
    front.z = 0
    front.normalize()
    right = up.cross(front)
    axes = dict(front=front, back=-front, left=-right, right=right, top=up, bottom=-up)
    radius_min, radius_max = config["point_light_radius_range"]
    lights = []

    def add_candidate(point, label, radius):
        clearance = radius + 0.01 * size
        if point.z < clearance or any(
            tree.find_nearest(point, clearance)[0] is not None for tree in (asset, stage)
        ):
            return False
        if any((point - previous).length < 0.06 * size for previous, _, _ in lights):
            return False
        lights.append((point, radius, label))
        return True

    def outside(direction, radius, distance):
        support = min(half[i] / abs(direction[i]) for i in range(3) if abs(direction[i]) > 1e-8)
        return center + direction * (support + radius + distance)

    for distance_range in ((0.12, 0.27), (0.35, 0.65)):
        for label, axis in axes.items():
            for _ in range(64):
                if len(lights) == count:
                    return lights
                radius = rng.uniform(radius_min, radius_max)
                distance = size * rng.uniform(*distance_range)
                direction = (axis + Vector(tuple(rng.uniform(-0.25, 0.25) for _ in range(3)))).normalized()
                point = outside(direction, radius, distance)
                if label == "bottom":
                    point = Vector((center.x + rng.uniform(-0.8, 0.8) * half.x,
                                    center.y + rng.uniform(-0.8, 0.8) * half.y, radius + distance))
                    hit, normal, _, _ = asset.ray_cast(point, up)
                    if point.z >= center.z or hit is None or normal.dot(up) > -0.25:
                        continue
                if add_candidate(point, label, radius):
                    break

    def lit_wall_visible(point, hit, normal):
        to_camera = camera.location - hit
        if normal.dot(to_camera) <= 0:
            return False
        projected = world_to_camera_view(bpy.context.scene, camera, hit)
        if not (camera.data.clip_start <= projected.z <= camera.data.clip_end
                and 0 <= projected.x <= 1 and 0 <= projected.y <= 1):
            return False
        # The asset ray from the light already reached this wall first.
        # Check stage occlusion along that path, then visibility from the camera.
        epsilon = size * 1e-5
        to_wall = hit - point
        if stage.ray_cast(point, to_wall.normalized(), to_wall.length - epsilon)[0] is not None:
            return False
        return all(
            tree.ray_cast(camera.location, -to_camera.normalized(), to_camera.length - epsilon)[0] is None
            for tree in (asset, stage)
        )

    interior_limit = len(lights) + min(2, max(0, count - 12))
    for _ in range(512):
        if len(lights) >= min(count, interior_limit):
            break
        point = center + Vector(tuple(rng.uniform(-0.9, 0.9) * value for value in half))
        hits = [asset.ray_cast(point, axis, size) for axis in axes.values()]
        walls = [(hit, normal) for hit, normal, _, _ in hits if hit is not None]
        if len(walls) < 5 or any(normal.dot(point - hit) <= 0 for hit, normal in walls):
            continue
        if not any(lit_wall_visible(point, hit, normal) for hit, normal in walls):
            continue
        add_candidate(point, "interior", rng.uniform(radius_min, min(radius_max, radius_min + 0.04 * size)))

    for _ in range(max(256, count * 32)):
        if len(lights) == count:
            return lights
        direction = (front * rng.choice((-1, 1)) + right * rng.choice((-1, 1))
                     + up * rng.uniform(0.3, 1.2)).normalized()
        radius = rng.uniform(radius_min, radius_max)
        add_candidate(outside(direction, radius, size * rng.uniform(0.15, 0.85)), "diagonal", radius)
    raise RuntimeError(f"Only {len(lights)} collision-free point lights found for {count} requested")


def render_exr(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _mute_all_passes()
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def render_diffuse_passes(path: Path):
    """Render Combined and return same-frame diffuse color, direct and indirect RGB."""
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ("color", "direct", "indirect")
    with TemporaryDirectory(prefix="_diffuse_", dir=path.parent) as raw_dir:
        raw = render_with_passes(Path(raw_dir), keys, combined_path=path)
        return tuple(read_linear_image(raw[key]) for key in keys)


def denoise_diffuse_layers(layers, albedo, normal, directory, threads):
    """Denoise linear RGB layers with shared guides in a temporary compositor scene."""
    import numpy as np

    window = bpy.context.window
    original_scene = window.scene
    scene = bpy.data.scenes.new("Diffuse layer denoising")
    window.scene = scene
    camera_data = bpy.data.cameras.new("Diffuse layer camera")
    camera = bpy.data.objects.new("Diffuse layer camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    height, width = albedo.shape[:2]
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.threads_mode = "AUTO" if str(threads).lower() == "auto" else "FIXED"
    if scene.render.threads_mode == "FIXED":
        scene.render.threads = int(threads)
    images = []
    try:
        tree, _ = _compositor_tree()
        tree.nodes.clear()
        with TemporaryDirectory(prefix="diffuse_oidn_", dir=directory) as work:
            work = Path(work)

            def image_socket(name, value):
                path = work / f"{name}.exr"
                save_linear_image(path, value)
                image = bpy.data.images.load(str(path))
                images.append(image)
                image.colorspace_settings.name = "Non-Color"
                node = tree.nodes.new("CompositorNodeImage")
                node.image = image
                return node.outputs["Image"]

            albedo_socket = image_socket("guide_albedo", albedo)
            normal_socket = image_socket("guide_normal", normal)
            for name, array in layers.items():
                denoise = tree.nodes.new("CompositorNodeDenoise")
                denoise.use_hdr = True
                denoise.prefilter = "ACCURATE"
                tree.links.new(image_socket(name, np.maximum(array, 0)), denoise.inputs["Image"])
                tree.links.new(albedo_socket, denoise.inputs["Albedo"])
                tree.links.new(normal_socket, denoise.inputs["Normal"])
                output = tree.nodes.new("CompositorNodeOutputFile")
                output.base_path = str(work)
                output.format.file_format = "OPEN_EXR"
                output.format.color_depth = "32"
                output.format.color_mode = "RGB"
                _set_file_output_prefix(output, f"clean_{name}_")
                tree.links.new(denoise.outputs["Image"], output.inputs[0])
            bpy.ops.render.render()
            return {
                name: np.maximum(read_linear_image(next(work.glob(f"clean_{name}_*.exr"))), 0)
                for name in layers
            }
    finally:
        window.scene = original_scene
        bpy.data.scenes.remove(scene)
        bpy.data.objects.remove(camera, do_unlink=True)
        bpy.data.cameras.remove(camera_data)
        for image in images:
            bpy.data.images.remove(image)


def irradiance_from_diffuse(diffuse, albedo, valid, eps):
    import numpy as np

    usable = valid & np.all(albedo >= eps, axis=2)
    return np.divide(
        diffuse, np.maximum(albedo, eps), out=np.zeros_like(diffuse), where=usable[..., None]
    )


def render_fixture_mask(path: Path, fixture, mask_samples: int) -> bool:
    """Save the visible pixels of the fixture using the scene's object index pass."""
    path.parent.mkdir(parents=True, exist_ok=True)
    original_index = fixture.pass_index
    used_indices = {obj.pass_index for obj in bpy.context.scene.objects if obj != fixture}
    # Integers through 2048 are exactly representable in the half-float EXR.
    fixture_index = next(index for index in range(1, 2049) if index not in used_indices)
    fixture.pass_index = fixture_index
    try:
        with TemporaryDirectory(prefix="_fixture_mask_", dir=path.parent) as raw_dir:
            passes = render_with_passes(Path(raw_dir), ("object_index",), samples=mask_samples)
            mask = read_linear_image(passes["object_index"])[..., 0] == fixture_index
            if not mask.any():
                return False
            save_mask_image(path, mask)
            return True
    finally:
        fixture.pass_index = original_index


def restore_layout(previous):
    c = previous["camera"]
    bpy.ops.object.camera_add(location=c["location"], rotation=c["rotation_euler"])
    camera = bpy.context.object
    bpy.context.scene.camera = camera
    camera.data.lens = c["focal_length"]
    for key in ("sensor_fit", "sensor_width", "shift_x", "shift_y"):
        setattr(camera.data, key, c[key])
    fixtures = []
    for index, light in enumerate(previous["in_scene_lights"]):
        center = Vector(light["renderer_position"])
        mesh, material = add_fixture(f"Fixture{index:03d}", center, light["fixture_size"])
        fixtures.append(dict(mesh=mesh, material=material, world_position=center, position=light["position"]))
    bpy.context.view_layer.update()
    return camera, Vector(c["target"]), fixtures, Path(previous["hdri"]) if previous["hdri"] else None


def render_scene(asset_path, asset_root, output_root, hdris, view_index, config, rng, previous=None):
    sid = make_scene_id(asset_path, asset_root, view_index)
    directory = output_root / "components" / sid
    metadata_path = directory / "metadata.json"
    if metadata_path.is_file() and not config["overwrite"]:
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        diffuse_path = existing.get("ambient_diffuse")
        if (
            existing.get("ambient_diffuse_definition") == AMBIENT_DIFFUSE_DEFINITION
            and existing.get("point_light_sampling") == POINT_LIGHT_SAMPLING
            and existing.get("camera_label_version") == 3
            and diffuse_path
            and (output_root / diffuse_path).is_file()
        ):
            return existing
    clear_scene()
    objects, meshes = import_asset(asset_path)
    asset_scale = normalize_asset(objects, meshes, float(config["canonical_size"]))
    add_stage(config)
    if previous is None:
        camera, target = add_camera(config, rng)
        fixtures = create_fixtures(camera, target, config, rng)
        hdri = rng.choice(hdris) if hdris else None
    else:
        camera, target, fixtures, hdri = restore_layout(previous)
    background = configure_world(hdri)
    passes = passes_config(config)
    passes_enabled = bool(passes.get("enabled", False))
    eps = float(passes.get("eps", 0.001))
    intrinsic = _load_intrinsic_module() if passes_enabled else None
    coordinates = _load_coordinates_module() if passes_enabled else None
    canonical = canonical_block(target, config["canonical_size"])
    camera_meta = camera_block(camera, target)
    passes_dir = directory / "passes"
    passes_meta = None
    configure_passes()
    if passes_enabled:
        passes_dir.mkdir(parents=True, exist_ok=True)
        material_audit = audit_materials()
        (passes_dir / "material_audit.json").write_text(
            json.dumps(material_audit, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        problems = intrinsic.evaluate_material_audit(
            material_audit,
            min_base_color_linked_ratio=float(passes["min_base_color_linked_ratio"]),
            require_textures=bool(passes.get("require_textures", False)),
        )
        reference = render_pass_reference(passes_dir, passes)
        albedo_image = read_linear_image(reference["albedo"])
        normal_world = read_linear_image(reference["normal_world"])
        frame = coordinates.CameraFrame.from_row(
            {"canonical": canonical, "camera": camera_meta}
        )
        normal_camera = intrinsic.world_normals_to_camera(normal_world, frame)
        valid = intrinsic.valid_mask(albedo_image, normal_world, eps=eps)
        quality = intrinsic.albedo_quality(albedo_image)
        # Optional magenta gate: Blender renders missing textures as magenta.
        magenta_limit = passes.get("max_magenta_ratio")
        if magenta_limit is not None and float(quality["magenta_ratio"]) > float(magenta_limit):
            problems.append(
                "magenta placeholder pixels "
                f"{float(quality['magenta_ratio']):.4f} > {float(magenta_limit):.4f}"
            )
        if problems:
            raise ValueError(f"{sid}: material audit failed: " + "; ".join(problems))
        save_linear_image(passes_dir / "normal_camera.exr", normal_camera)
        save_mask_image(passes_dir / "valid_mask.png", valid.astype("float32"))
        if not bool(passes.get("save_normal_world", False)):
            (passes_dir / "normal_world.exr").unlink(missing_ok=True)
        passes_meta = {
            "definition": {
                "albedo": "cycles_diffuse_color",
                "irradiance": "cycles_diffuse_direct_plus_indirect_v2",
                "normal": "camera_space_unit_opencv",
                "eps": eps,
            },
            "albedo": (passes_dir / "albedo.exr").relative_to(output_root).as_posix(),
            "normal_camera": (passes_dir / "normal_camera.exr")
            .relative_to(output_root)
            .as_posix(),
            "valid_mask": (passes_dir / "valid_mask.png").relative_to(output_root).as_posix(),
            "material_audit": (passes_dir / "material_audit.json")
            .relative_to(output_root)
            .as_posix(),
            "quality": {
                "base_color_linked_ratio": material_audit.get("base_color_linked_ratio"),
                "magenta_ratio": float(quality["magenta_ratio"]),
                "textured_pixel_ratio": float(quality["textured_pixel_ratio"]),
            },
            "irradiance": {},
        }
        if bool(passes.get("save_normal_world", False)):
            passes_meta["normal_world"] = (passes_dir / "normal_world.exr").relative_to(
                output_root
            ).as_posix()

    save_irradiance = passes_meta is not None and bool(passes.get("irradiance", True))

    def save_irradiance_pass(label, value):
        path = passes_dir / "irradiance" / f"{label}.exr"
        save_linear_image(path, value)
        passes_meta["irradiance"][label] = path.relative_to(output_root).as_posix()

    def render_component(path: Path, label: str):
        if not save_irradiance:
            render_exr(path)
            return
        _, direct, indirect = render_diffuse_passes(path)
        save_irradiance_pass(label, intrinsic.derive_irradiance(direct, indirect))

    import numpy as np

    ambient_path = directory / "ambient.exr"
    dark_path = directory / "dark.exr"
    ambient_diffuse_path = directory / "ambient_diffuse.exr"
    scene = bpy.context.scene
    denoise = scene.cycles.use_denoising
    color_depth = scene.render.image_settings.color_depth
    try:
        scene.cycles.use_denoising = False
        scene.render.image_settings.color_depth = "32"
        with TemporaryDirectory(prefix="ambient_raw_", dir=directory) as work:
            raw_ambient_path = Path(work) / "ambient.exr"
            emit_progress("stage", scene=sid, stage="ambient")
            raw = render_with_passes(
                Path(work), ("color", "direct", "indirect", "normal_world"),
                combined_path=raw_ambient_path,
            )
            color_on, direct_on, indirect_on, normal_on = (
                read_linear_image(raw[key]) for key in ("color", "direct", "indirect", "normal_world")
            )
            ambient_raw = read_linear_image(raw_ambient_path)
    finally:
        scene.cycles.use_denoising = denoise
        scene.render.image_settings.color_depth = color_depth

    background.inputs["Strength"].default_value = 0
    emit_progress("stage", scene=sid, stage="dark")
    color_off, direct_off, indirect_off = render_diffuse_passes(dark_path)
    ambient_irradiance = direct_on + indirect_on
    dark_irradiance = direct_off + indirect_off
    diffuse = color_on * ambient_irradiance - color_off * dark_irradiance
    residual = ambient_raw - diffuse
    if denoise:
        clean = denoise_diffuse_layers(
            {"diffuse": diffuse, "residual": residual}, color_on, normal_on,
            directory, config.get("threads_per_worker", "auto"),
        )
        diffuse, residual = clean["diffuse"], clean["residual"]
    else:
        diffuse, residual = np.maximum(diffuse, 0), np.maximum(residual, 0)

    save_linear_image(ambient_path, residual + diffuse)
    save_linear_image(ambient_diffuse_path, diffuse)
    if save_irradiance:
        save_irradiance_pass("ambient", ambient_irradiance)
        save_irradiance_pass("dark", dark_irradiance)
        save_irradiance_pass("ambient_diffuse", irradiance_from_diffuse(diffuse, albedo_image, valid, eps))
        passes_meta["definition"]["ambient_diffuse_irradiance"] = "processed_diffuse_over_reference_albedo"
    del color_on, direct_on, indirect_on, normal_on, color_off, direct_off, indirect_off
    del ambient_raw, ambient_irradiance, dark_irradiance, diffuse, residual
    in_scene_components = []
    fixture_energy = float(config["in_scene_light_energy"])
    fixture_radius = float(config["in_scene_light_radius"])
    fixture_light = (
        add_light("FixtureLight", "POINT", fixtures[0]["world_position"], 0.0, fixture_radius)
        if fixtures else None
    )
    try:
        for index, fixture in enumerate(fixtures):
            mask_path = directory / "in_scene_lights" / f"fixture_{index:03d}_mask.png"
            emit_progress("stage", scene=sid, stage=f"fixture-mask {index + 1}/{len(fixtures)}")
            if not render_fixture_mask(mask_path, fixture["mesh"], int(config.get("mask_samples", 1))):
                raise RuntimeError(f"{sid}: placed fixture {index} has an empty visibility mask")
            set_fixture_emission(
                fixture["material"],
                (1.0, 1.0, 1.0, 1.0),
                float(config["in_scene_emission_strength"]),
            )
            fixture_light.location = fixture["world_position"]
            fixture_light.data.energy = fixture_energy
            bpy.context.view_layer.update()
            component_path = directory / "in_scene_lights" / f"fixture_{index:03d}_on.exr"
            emit_progress("stage", scene=sid, stage=f"in-scene-light {index + 1}/{len(fixtures)}")
            render_component(component_path, f"fixture_{index:03d}")
            fixture_light.data.energy = 0.0
            set_fixture_emission(fixture["material"], (1.0, 1.0, 1.0, 1.0), 0.0)
            in_scene_components.append(
                {
                    "path": component_path.relative_to(output_root).as_posix(),
                    "mask": mask_path.relative_to(output_root).as_posix(),
                    "position": fixture["position"],
                    "renderer_position": list(fixture["world_position"]),
                    "base_energy": fixture_energy,
                    "diffuse": fixture_radius,
                    "fixture_size": float(config["in_scene_fixture_size"]),
                }
            )
    finally:
        if fixture_light is not None:
            remove_light(fixture_light)
    energy = float(config["point_light_base_energy"])
    point_components = []
    point_light_count = int(config["point_lights_per_scene"])
    if previous is None:
        placements = sample_point_lights(meshes, camera, config, rng, point_light_count) if point_light_count else []
    else:
        placements = [(Vector(light["renderer_position"]), light["diffuse"], light["region"])
                      for light in previous["point_lights"]]
    point_light = add_light("PointLight", "POINT", (0, 0, 0), energy, 0.0) if placements else None
    forward = (target - camera.location).normalized()
    right = forward.cross(Vector((0, 0, 1))).normalized()
    up = right.cross(forward).normalized()
    try:
        for index, (world_position, radius, region) in enumerate(placements):
            offset = world_position - target
            position = [offset.dot(axis) for axis in (right, forward, up)]
            point_light.location = world_position
            point_light.data.shadow_soft_size = radius
            bpy.context.view_layer.update()
            path = directory / "point_lights" / f"light_{index:03d}.exr"
            emit_progress("stage", scene=sid, stage=f"point-light {index + 1}/{point_light_count}")
            render_component(path, f"light_{index:03d}")
            point_components.append(
                {"path": path.relative_to(output_root).as_posix(), "position": position,
                 "renderer_position": list(world_position), "base_energy": energy, "diffuse": radius, "region": region}
            )
    finally:
        if point_light is not None:
            remove_light(point_light)
    metadata = {
        "id": sid,
        "asset_uid": asset_path.stem,
        "asset": asset_path.relative_to(asset_root).as_posix(),
        "asset_scale": asset_scale,
        "hdri": str(hdri) if hdri else None,
        "ambient": ambient_path.relative_to(output_root).as_posix(),
        "dark": dark_path.relative_to(output_root).as_posix(),
        "point_lights": point_components,
        "point_light_sampling": POINT_LIGHT_SAMPLING,
        "ambient_diffuse": ambient_diffuse_path.relative_to(output_root).as_posix(),
        "ambient_diffuse_definition": AMBIENT_DIFFUSE_DEFINITION,
        "in_scene_lights": in_scene_components,
        "camera": camera_meta,
        "camera_label_version": 3,
        "canonical": canonical,
    }
    if passes_meta is not None:
        metadata["passes"] = passes_meta
    # Add camera-space positions and image-plane pixels for every light, using
    # the same implementation the composition manifests rely on.
    metadata, _, _ = _load_coordinates_module().convert_row(
        metadata, require_intrinsics=True
    )
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def make_scene_id(asset: Path, root: Path, view: int) -> str:
    relative = asset.relative_to(root).as_posix()
    digest = hashlib.sha1(relative.encode("utf-8")).hexdigest()[:10]
    return f"{asset.stem}_{digest}_v{view:02d}"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


try:
    import bpy
    from mathutils import Vector
except ImportError:
    bpy = None


if __name__ == "__main__":
    if bpy is None:
        args = parse_outer_args()
        launch_blender(args.config, args.repair_list, args.rerender_all or args.repair_output)
    else:
        blender_main()
