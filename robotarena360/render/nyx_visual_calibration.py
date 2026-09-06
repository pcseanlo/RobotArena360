"""Fixed-pose Nyx visual calibration, table-bounce A/Bs, and search artifacts.

This module is deliberately usable in two ways:

* ``robotarena360/evaluator.py`` imports the small evaluator integration
  helpers to capture a built scene before policy construction.
* Running this file launches isolated search setups and aggregates their
  artifacts under ``visual_search_results``.

The module keeps visual experimentation out of the policy evaluator while
still exercising the evaluator's exact scene, material, and compositor paths.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


INITIAL_PROFILE: dict[str, Any] = {
    "nyx_env_brightness": 0.45,
    "nyx_point_intensity": 30.0,
    "nyx_point_z_offset": 4.75,
    "nyx_tone_mapper": "Neutral",
    "nyx_texture_brightness": 1.10,
    "nyx_texture_saturation": 1.05,
    "nyx_texture_gamma": 2.0,
    "nyx_robot_bright_material_scale": 0.68,
    "nyx_robot_bright_material_gamma": 1.25,
    "nyx_robot_dark_material_scale": 0.65,
    "nyx_robot_dark_material_gamma": 1.10,
    "nyx_robot_specular_scale": 0.40,
    "nyx_robot_shininess_scale": 0.50,
    "nyx_max_path_depth": 2,
    "nyx_table_bounce_fallback_intensity": 0.0,
}


def add_evaluator_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the minimal evaluator-facing calibration interface."""
    parser.add_argument(
        "--nyx-visual-calibration-output",
        default=None,
        help="Save a policy-free fixed-pose visual diagnostic into this setup directory.",
    )
    parser.add_argument(
        "--nyx-visual-calibration-reference",
        default=None,
        help="Optional reference RGB image used for foreground visual metrics.",
    )
    parser.add_argument(
        "--nyx-visual-calibration-exit",
        action="store_true",
        help="Exit after the fixed-pose calibration capture, before policy construction.",
    )


def calibration_enabled(args: Any) -> bool:
    return bool(getattr(args, "nyx_visual_calibration_output", None))


def _numpy(value: Any) -> np.ndarray:
    try:
        import torch
    except Exception:  # pragma: no cover - torch is present in evaluator runs
        torch = None
    if torch is not None and isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _rgb_u8(value: Any) -> np.ndarray:
    array = _numpy(value)
    while array.ndim > 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=-1)
    if array.shape[-1] > 3:
        array = array[..., :3]
    if np.issubdtype(array.dtype, np.floating):
        array = np.nan_to_num(array.astype(np.float32))
        if float(array.max(initial=0.0)) <= 1.5:
            array *= 255.0
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def _segmentation_map(camera: Any) -> np.ndarray:
    if getattr(camera, "_attached_link", None) is not None:
        camera.move_to_attach()
    rendered = camera.render(
        rgb=False,
        depth=False,
        segmentation=True,
        colorize_seg=False,
        normal=False,
    )
    segmentation = rendered[2] if isinstance(rendered, tuple) else rendered
    segmentation = np.squeeze(_numpy(segmentation))
    scale = max(1, int(getattr(camera, "_eden_matte_scale", 1)))
    if scale > 1:
        height, width = segmentation.shape
        if height % scale or width % scale:
            raise ValueError(f"Cannot downsample segmentation shape {segmentation.shape} at {scale}x")
        blocks = segmentation.reshape(height // scale, scale, width // scale, scale)
        center = min(scale - 1, scale // 2)
        segmentation = blocks[:, center, :, center]
    return segmentation


def _entity_segmentation_ids(env: Any, entity_names: list[str]) -> np.ndarray:
    entity_indices = {
        int(env.entities[name].idx)
        for name in entity_names
        if name in env.entities
    }
    ids: list[int] = []
    for segmentation_id, scene_element in env.scene.segmentation_idx_dict.items():
        entity_idx = scene_element[0] if isinstance(scene_element, (tuple, list)) else scene_element
        if int(entity_idx) in entity_indices:
            ids.append(int(segmentation_id))
    return np.asarray(sorted(set(ids)), dtype=np.int64)


def _render_clean_gaussian(renderer: Any, segmentation_camera: Any, camera_name: str) -> Any:
    if renderer is None:
        return None
    if getattr(segmentation_camera, "_attached_link", None) is not None:
        segmentation_camera.move_to_attach()
    transform = segmentation_camera.get_transform()
    return renderer.render(camera_name, transform[:3, 3], transform[:3, :3])


def _render_with_compositor(compositor: Any) -> tuple[Any, Any, Any, np.ndarray]:
    """Render one raw Nyx pass and apply the installed compositor exactly once."""
    raw = compositor._original_render_rgb()
    segmentation = compositor.segmentation_map()
    clean = compositor._render_clean_background()
    if compositor.geometry_mode == "native-catcher":
        final = compositor._compose_native_catcher(raw, clean, segmentation)
    elif compositor.geometry_mode == "gaussian-depth":
        final = compositor._compose_gaussian_depth(raw, clean, segmentation)
    elif compositor.geometry_mode == "gaussian-gbuffer":
        final = compositor._compose_gaussian_gbuffer(raw, clean, segmentation)
    elif compositor.geometry_mode == "plane-catcher":
        final = compositor._compose_plane_catcher(raw, clean, segmentation)
    else:
        final = compositor.compose(raw)
    return raw, clean, final, segmentation


def _linear_rgb(rgb_u8: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb_u8, dtype=np.float32) / 255.0
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _visual_metrics(
    final: np.ndarray,
    raw: np.ndarray,
    clean: np.ndarray,
    foreground: np.ndarray,
    reference_path: str | None,
) -> dict[str, Any]:
    mask = np.asarray(foreground, dtype=bool)
    if not mask.any():
        mask = np.ones(final.shape[:2], dtype=bool)
    linear = _linear_rgb(final)
    luminance = linear @ np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
    selected_rgb = np.asarray(final, dtype=np.float32)[mask] / 255.0
    selected_luma = luminance[mask]
    chroma = selected_rgb.max(axis=1) - selected_rgb.min(axis=1)
    metrics: dict[str, Any] = {
        "foreground_pixels": int(mask.sum()),
        "foreground_fraction": float(mask.mean()),
        "foreground_luminance_mean": float(selected_luma.mean()),
        "foreground_luminance_std": float(selected_luma.std()),
        "foreground_saturation_mean": float(chroma.mean()),
        "foreground_highlight_clip_fraction": float((selected_rgb.max(axis=1) >= 250.0 / 255.0).mean()),
        "raw_final_mean_abs_rgb": float(
            np.abs(np.asarray(raw, dtype=np.float32) - np.asarray(final, dtype=np.float32))[mask].mean()
        ),
        "clean_final_mean_abs_rgb": float(
            np.abs(np.asarray(clean, dtype=np.float32) - np.asarray(final, dtype=np.float32))[mask].mean()
        ),
    }
    if reference_path and os.path.exists(reference_path):
        reference = Image.open(reference_path).convert("RGB").resize(
            (final.shape[1], final.shape[0]), Image.Resampling.LANCZOS
        )
        reference_u8 = np.asarray(reference)
        reference_linear = _linear_rgb(reference_u8)
        reference_luma = reference_linear @ np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
        metrics.update(
            {
                "reference_mean_abs_rgb": float(
                    np.abs(reference_u8.astype(np.float32) - final.astype(np.float32))[mask].mean() / 255.0
                ),
                "reference_luminance_mean": float(reference_luma[mask].mean()),
                "reference_luminance_mean_error": float(
                    abs(reference_luma[mask].mean() - selected_luma.mean())
                ),
                "reference_luminance_std_error": float(
                    abs(reference_luma[mask].std() - selected_luma.std())
                ),
            }
        )
    metrics["ranking_score"] = float(
        metrics.get("reference_mean_abs_rgb", 0.0)
        + 0.25 * metrics.get("reference_luminance_mean_error", 0.0)
        + 0.10 * metrics.get("reference_luminance_std_error", 0.0)
        + 0.50 * metrics["foreground_highlight_clip_fraction"]
    )
    return metrics


def _effective_parameters(args: Any) -> dict[str, Any]:
    names = [
        "scene_name",
        "nyx_shadow_mode",
        "nyx_max_path_depth",
        "nyx_env_brightness",
        "nyx_point_intensity",
        "nyx_point_x_offset",
        "nyx_point_y_offset",
        "nyx_point_z_offset",
        "nyx_tone_mapper",
        "nyx_texture_brightness",
        "nyx_texture_saturation",
        "nyx_texture_gamma",
        "nyx_robot_bright_material_scale",
        "nyx_robot_bright_material_gamma",
        "nyx_robot_dark_material_scale",
        "nyx_robot_dark_material_gamma",
        "nyx_robot_specular_scale",
        "nyx_robot_shininess_scale",
        "nyx_table_bounce_fallback_intensity",
        "nyx_spp",
        "nyx_denoise",
    ]
    parameters = {name: getattr(args, name) for name in names if hasattr(args, name)}
    try:
        from gs_nyx_plugin.nyx_camera_options import NyxCameraOptions

        parameters["nyx_max_path_depth_supported"] = "max_pt_depth" in NyxCameraOptions.model_fields
    except Exception:
        parameters["nyx_max_path_depth_supported"] = False
    return parameters


def capture_fixed_pose(
    *,
    env: Any,
    args: Any,
    gaussian_renderer: Any,
    segmentation_camera: Any,
    foreground_names: list[str],
    receiver_names: list[str],
) -> dict[str, Any]:
    """Capture and save one fixed-pose calibration setup."""
    output_dir = Path(args.nyx_visual_calibration_output)
    output_dir.mkdir(parents=True, exist_ok=True)
    compositor = next(
        (
            item
            for item in getattr(env, "_nyx_shadow_compositors", [])
            if item.camera_name == "camera"
        ),
        None,
    )
    if compositor is not None:
        raw_value, clean_value, final_value, segmentation = _render_with_compositor(compositor)
    else:
        camera = env.cameras["camera"]
        raw_value = camera.render_rgb()
        final_value = raw_value
        segmentation = _segmentation_map(segmentation_camera)
        clean_value = _render_clean_gaussian(gaussian_renderer, segmentation_camera, "camera")
        if clean_value is None:
            clean_value = final_value

    raw = _rgb_u8(raw_value)
    clean = _rgb_u8(clean_value)
    final = _rgb_u8(final_value)
    foreground_ids = _entity_segmentation_ids(env, foreground_names)
    receiver_ids = _entity_segmentation_ids(env, receiver_names)
    foreground = np.isin(segmentation, foreground_ids)
    receiver = np.isin(segmentation, receiver_ids)

    Image.fromarray(final).save(output_dir / "main_final.png")
    Image.fromarray(raw).save(output_dir / "main_raw_receiver.png")
    Image.fromarray(clean).save(output_dir / "main_clean_gaussian.png")
    Image.fromarray((foreground.astype(np.uint8) * 255), mode="L").save(output_dir / "foreground_mask.png")
    Image.fromarray((receiver.astype(np.uint8) * 255), mode="L").save(output_dir / "receiver_mask.png")

    metrics = _visual_metrics(
        final,
        raw,
        clean,
        foreground,
        getattr(args, "nyx_visual_calibration_reference", None),
    )
    metrics["receiver_pixels"] = int(receiver.sum())
    parameters_path = output_dir / "parameters.json"
    parameters: dict[str, Any] = {}
    if parameters_path.exists():
        try:
            parameters = json.loads(parameters_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            parameters = {}
    parameters.update(_effective_parameters(args))
    parameters["foreground_entities"] = foreground_names
    parameters["receiver_entities"] = receiver_names
    parameters_path.write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def _profile_args(profile: dict[str, Any]) -> list[str]:
    result: list[str] = []
    for name, value in profile.items():
        result.extend([_flag(name), str(value)])
    return result


def _search_setups(search: str, range_profile: str = "bold") -> list[dict[str, Any]]:
    setups: list[dict[str, Any]] = []
    if search in {"bounce", "all"}:
        setups.extend(
            [
                {"name": "bounce_receiver_off_depth2", "nyx_shadow_mode": "off", "nyx_max_path_depth": 2},
                {"name": "bounce_receiver_on_depth1", "nyx_shadow_mode": "native-catcher", "nyx_max_path_depth": 1},
                {"name": "bounce_receiver_on_depth2", "nyx_shadow_mode": "native-catcher", "nyx_max_path_depth": 2},
            ]
        )
    if search in {"environment", "all"}:
        environment_values = (
            ((0.10, 0.45, 0.90), (15.0, 45.0, 80.0))
            if range_profile == "bold"
            else ((0.35, 0.50, 0.65), (24.0, 30.0, 36.0))
        )
        for env_brightness in environment_values[0]:
            for point_intensity in environment_values[1]:
                setups.append(
                    {
                        "name": f"environment_e{env_brightness:.2f}_k{point_intensity:.0f}",
                        "nyx_shadow_mode": "native-catcher",
                        "nyx_max_path_depth": 2,
                        "nyx_env_brightness": env_brightness,
                        "nyx_point_intensity": point_intensity,
                    }
                )
    if search in {"franka", "all"}:
        if range_profile == "bold":
            # The installed Nyx path showed no pixel response to the MJCF
            # specular/shininess scales. Search the effective color transform
            # instead, across a deliberately wide range.
            franka_values = (
                (0.35, 0.68, 1.00),
                (0.75, 1.25, 1.80),
            )
            for bright_scale in franka_values[0]:
                for bright_gamma in franka_values[1]:
                    setups.append(
                        {
                            "name": f"franka_b{bright_scale:.2f}_g{bright_gamma:.2f}",
                            "nyx_shadow_mode": "native-catcher",
                            "nyx_robot_bright_material_scale": bright_scale,
                            "nyx_robot_bright_material_gamma": bright_gamma,
                        }
                    )
        else:
            for bright_scale in (0.62, 0.68, 0.74):
                for specular, shininess in ((0.25, 0.35), (0.40, 0.50), (0.55, 0.65)):
                    setups.append(
                        {
                            "name": f"franka_b{bright_scale:.2f}_s{specular:.2f}_h{shininess:.2f}",
                            "nyx_shadow_mode": "native-catcher",
                            "nyx_robot_bright_material_scale": bright_scale,
                            "nyx_robot_specular_scale": specular,
                            "nyx_robot_shininess_scale": shininess,
                        }
                    )
    if search in {"texture", "all"}:
        texture_values = (
            ((0.65, 1.15, 1.70), (0.50, 1.10, 1.70))
            if range_profile == "bold"
            else ((1.0, 1.1, 1.2), (1.0, 1.05))
        )
        for brightness in texture_values[0]:
            for saturation in texture_values[1]:
                setups.append(
                    {
                        "name": f"texture_b{brightness:.2f}_s{saturation:.2f}",
                        "nyx_shadow_mode": "native-catcher",
                        "nyx_texture_brightness": brightness,
                        "nyx_texture_saturation": saturation,
                    }
                )
    return setups


def _unique_run_dir(output_root: Path, scene: str, search: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = output_root / scene / f"{timestamp}_{search}"
    candidate = base
    suffix = 1
    while candidate.exists():
        candidate = Path(f"{base}_{suffix:02d}")
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def _extract_reference(video_path: Path, output_path: Path) -> None:
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not read first reference frame from {video_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), frame):
        raise RuntimeError(f"Could not write reference frame to {output_path}")


def _prepare_reference(
    scene_dir: Path,
    output_path: Path,
    explicit_image: str | None = None,
) -> Path:
    """Copy the preferred real frame, falling back to video when necessary."""
    image_candidates = [
        Path(explicit_image).expanduser() if explicit_image else None,
        scene_dir / "images0" / "1.jpg",
        scene_dir / "images0" / "0.jpg",
    ]
    attempted: list[str] = []
    for candidate in image_candidates:
        if candidate is None:
            continue
        attempted.append(str(candidate))
        if not candidate.is_file():
            continue
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(candidate) as image:
            image.convert("RGB").save(output_path)
        return candidate

    video_path = scene_dir / "video1.mp4"
    attempted.append(str(video_path))
    if video_path.is_file():
        try:
            _extract_reference(video_path, output_path)
            return video_path
        except RuntimeError:
            pass
    raise RuntimeError(
        "Could not resolve a reference image. Tried: " + ", ".join(attempted)
    )


def _write_contact_sheet(run_dir: Path, records: list[dict[str, Any]]) -> None:
    tile_width, tile_height, label_height = 320, 180, 42
    columns = min(3, max(1, len(records)))
    rows = (len(records) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_width, rows * (tile_height + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, record in enumerate(records):
        row, column = divmod(index, columns)
        x, y = column * tile_width, row * (tile_height + label_height)
        image_path = run_dir / record["directory"] / "main_final.png"
        if image_path.exists():
            image = Image.open(image_path).convert("RGB")
            image.thumbnail((tile_width, tile_height), Image.Resampling.LANCZOS)
            sheet.paste(image, (x + (tile_width - image.width) // 2, y))
        else:
            draw.rectangle((x, y, x + tile_width - 1, y + tile_height - 1), outline="gray")
            draw.text((x + 8, y + 8), record.get("status", "planned"), fill="gray", font=font)
        score = record.get("metrics", {}).get("ranking_score")
        label = record["name"] + (f"  score={score:.4f}" if score is not None else "")
        draw.text((x + 6, y + tile_height + 6), label[:52], fill="black", font=font)
    sheet.save(run_dir / "contact_sheet.png")


def _setup_image_delta(run_dir: Path, first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any] | None:
    first_path = run_dir / first["directory"] / "main_raw_receiver.png"
    second_path = run_dir / second["directory"] / "main_raw_receiver.png"
    mask_path = run_dir / second["directory"] / "foreground_mask.png"
    if not first_path.exists() or not second_path.exists() or not mask_path.exists():
        return None
    first_rgb = np.asarray(Image.open(first_path).convert("RGB"), dtype=np.float32)
    second_rgb = np.asarray(Image.open(second_path).convert("RGB"), dtype=np.float32)
    mask = np.asarray(Image.open(mask_path).convert("L")) > 0
    if first_rgb.shape != second_rgb.shape or not mask.any():
        return None
    signed = (second_rgb - first_rgb)[mask]
    first_luma = (_linear_rgb(first_rgb.astype(np.uint8)) @ np.asarray([0.2126, 0.7152, 0.0722]))[mask]
    second_luma = (_linear_rgb(second_rgb.astype(np.uint8)) @ np.asarray([0.2126, 0.7152, 0.0722]))[mask]
    return {
        "first": first["name"],
        "second": second["name"],
        "foreground_mean_abs_rgb_255": float(np.abs(signed).mean()),
        "foreground_mean_signed_rgb_255": [float(value) for value in signed.mean(axis=0)],
        "foreground_mean_linear_luminance_delta": float((second_luma - first_luma).mean()),
        "foreground_changed_pixel_fraction": float((np.max(np.abs(signed), axis=1) >= 1.0).mean()),
    }


def _aggregate(run_dir: Path, records: list[dict[str, Any]]) -> None:
    rows: list[dict[str, Any]] = []
    for record in records:
        setup_dir = run_dir / record["directory"]
        parameters = json.loads((setup_dir / "parameters.json").read_text(encoding="utf-8"))
        metrics_path = setup_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        record["parameters"] = parameters
        record["metrics"] = metrics
        rows.append({"setup": record["directory"], "name": record["name"], **parameters, **metrics})
    fieldnames = sorted({key for row in rows for key in row})
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    ranked = sorted(
        [record for record in records if "ranking_score" in record.get("metrics", {})],
        key=lambda item: item["metrics"]["ranking_score"],
    )
    ranking_payload: dict[str, Any] = {
        "ranking": [
            {
                "setup": item["directory"],
                "name": item["name"],
                "score": item["metrics"]["ranking_score"],
            }
            for item in ranked
        ]
    }
    by_name = {item["name"]: item for item in records}
    receiver_off = by_name.get("bounce_receiver_off_depth2")
    receiver_depth1 = by_name.get("bounce_receiver_on_depth1")
    receiver_depth2 = by_name.get("bounce_receiver_on_depth2")
    if receiver_off is not None and receiver_depth2 is not None:
        ranking_payload["receiver_effect_off_to_on"] = _setup_image_delta(
            run_dir, receiver_off, receiver_depth2
        )
    if receiver_depth1 is not None and receiver_depth2 is not None:
        ranking_payload["requested_path_depth_effect"] = _setup_image_delta(
            run_dir, receiver_depth1, receiver_depth2
        )
    depth1 = by_name.get("bounce_receiver_on_depth1", {}).get("metrics", {}).get("ranking_score")
    depth2 = by_name.get("bounce_receiver_on_depth2", {}).get("metrics", {}).get("ranking_score")
    depth_records = [
        item
        for item in records
        if item["name"] in {"bounce_receiver_on_depth1", "bounce_receiver_on_depth2"}
    ]
    depth_supported = bool(depth_records) and all(
        bool(item.get("parameters", {}).get("nyx_max_path_depth_supported"))
        for item in depth_records
    )
    if depth_records:
        ranking_payload["nyx_max_path_depth_supported"] = depth_supported
    if depth1 is not None and depth2 is not None and depth_supported:
        ranking_payload["native_bounce_recommended"] = bool(depth2 < depth1)
        ranking_payload["native_bounce_score_delta_depth2_minus_depth1"] = float(depth2 - depth1)
    elif depth1 is not None and depth2 is not None:
        ranking_payload["native_bounce_recommended"] = None
        ranking_payload["native_bounce_assessment"] = (
            "unsupported: installed NyxCameraOptions ignores max_pt_depth; "
            "do not interpret the depth-1/depth-2 delta as table bounce"
        )
    (run_dir / "ranking.json").write_text(json.dumps(ranking_payload, indent=2) + "\n", encoding="utf-8")
    _write_contact_sheet(run_dir, records)


def _resolve_evaluator_python(requested: str | None, script_dir: Path) -> Path:
    candidates = [
        requested,
        os.environ.get("EDEN_PYTHON"),
        str(Path(os.environ["VIRTUAL_ENV"]) / "bin" / "python")
        if os.environ.get("VIRTUAL_ENV")
        else None,
        str(script_dir.parent / "Eden" / ".venv" / "bin" / "python"),
        str(script_dir.parent / "Eden-polaris" / ".venv" / "bin" / "python"),
        sys.executable,
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            # Preserve a virtual-environment symlink: resolving it would lose
            # the adjacent pyvenv.cfg and therefore the Eden site-packages.
            return Path(candidate).absolute()
    raise FileNotFoundError("Could not find an executable Python for the Eden evaluator")


def run_search(args: argparse.Namespace) -> Path:
    script_dir = Path(__file__).resolve().parent
    evaluator_python = _resolve_evaluator_python(args.evaluator_python, script_dir)
    output_root = Path(args.output_root).resolve()
    run_dir = _unique_run_dir(output_root, args.scene, args.search)
    reference_path = run_dir / "reference" / "real_frame_000.png"
    scene_dir = Path(args.scene_data_dir) / "DROID" / args.scene
    reference_source = _prepare_reference(scene_dir, reference_path, args.reference_image)

    setups = _search_setups(args.search, args.range_profile)
    records: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {
        "scene": args.scene,
        "search": args.search,
        "range_profile": args.range_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "reference_source": str(reference_source),
        "reference_frame": str(reference_path),
        "initial_profile": INITIAL_PROFILE,
        "evaluator_python": str(evaluator_python),
        "dry_run": bool(args.dry_run),
        "setups": records,
    }
    launcher = script_dir / "evaluate_with_nyxsplat.sh"
    for index, overrides in enumerate(setups):
        setup_dir = run_dir / f"setup_{index:03d}"
        setup_dir.mkdir()
        effective = {**INITIAL_PROFILE, **overrides}
        name = str(effective.pop("name"))
        parameters = {"search_name": name, **effective}
        (setup_dir / "parameters.json").write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")

        command = ["bash", str(launcher), args.scene, "pi"]
        command.extend(_profile_args(effective))
        if effective["nyx_shadow_mode"] == "off":
            command.append("--no-nyx-render-operation-surface")
        command.extend(
            [
                "--nyx-visual-calibration-output",
                str(setup_dir),
                "--nyx-visual-calibration-reference",
                str(reference_path),
                "--nyx-visual-calibration-exit",
            ]
        )
        record: dict[str, Any] = {
            "index": index,
            "directory": setup_dir.name,
            "name": name,
            "status": "planned",
            "command": command,
        }
        records.append(record)

    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    evaluator_env = os.environ.copy()
    evaluator_env["PATH"] = str(evaluator_python.parent) + os.pathsep + evaluator_env.get("PATH", "")
    for record in records:
        setup_dir = run_dir / record["directory"]
        command = record["command"]
        log_path = setup_dir / "run.log"
        if args.dry_run:
            log_path.write_text(shlex.join(command) + "\n", encoding="utf-8")
            continue
        record["status"] = "running"
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with log_path.open("w", encoding="utf-8") as log_handle:
            completed = subprocess.run(
                command,
                cwd=script_dir,
                env=evaluator_env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        record["returncode"] = int(completed.returncode)
        record["status"] = "complete" if completed.returncode == 0 else "failed"
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if completed.returncode != 0 and not args.continue_on_error:
            break

    _aggregate(run_dir, records)
    manifest["completed_at"] = datetime.now().astimezone().isoformat()
    manifest["status"] = "planned" if args.dry_run else (
        "complete" if all(item["status"] == "complete" for item in records) else "partial"
    )
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return run_dir


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    search = subparsers.add_parser("search", help="Run or plan an isolated Nyx visual search.")
    search.add_argument("--scene", required=True)
    search.add_argument(
        "--search",
        choices=["bounce", "environment", "franka", "texture", "all"],
        default="bounce",
    )
    search.add_argument(
        "--range",
        dest="range_profile",
        choices=["bold", "standard"],
        default="bold",
        help="Parameter range. bold is the default; standard reproduces the original conservative grid.",
    )
    search.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parent / "visual_search_results"),
    )
    search.add_argument(
        "--scene-data-dir",
        default="/home/pangchil/user_data/scene_generation/data",
    )
    search.add_argument(
        "--reference-image",
        default=None,
        help="Optional reference image override. Defaults to images0/1.jpg, then images0/0.jpg, then video1.mp4.",
    )
    search.add_argument(
        "--evaluator-python",
        default=None,
        help="Python containing Genesis/Eden; auto-detected from EDEN_PYTHON or the workspace venv.",
    )
    search.add_argument("--dry-run", action="store_true")
    search.add_argument("--continue-on-error", action="store_true")
    return parser


def main() -> None:
    args = build_cli().parse_args()
    if args.command == "search":
        run_dir = run_search(args)
        print(run_dir)


if __name__ == "__main__":
    main()
