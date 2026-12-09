#!/usr/bin/env python3
"""
render_colab.py — 100% Self-Contained Production Headless GPU Renderer for Google Colab
(Blender 5.2.0 LTS on Linux NVIDIA T4 / L4 / A100 / H100, with automatic OPTIX -> CUDA -> METAL -> CPU fallback).

Requires ONLY `singapore_marina_bay.blend` and this script on Colab (zero external repo imports needed!).
Optionally place `singapore_fpv_soundtrack_beauty.wav` alongside for automatic 256kbps AAC audio muxing.

Examples:
  # 1. Dry-run health, packed asset, camera, preset & GPU check:
  blender --background singapore_marina_bay.blend --python render_colab.py -- --dry-run

  # 2. Render all 8 Singapore hero cameras in 4K Blue Hour Fireworks (F420) at 256 samples:
  blender --background singapore_marina_bay.blend --python render_colab.py -- \
    --preset blue_hour --res 4k --samples 256 --cameras all --output ./outputs

  # 3. Render Peak Festival Night Grand Finale (F456) or Daylight (F085) or Both:
  blender --background singapore_marina_bay.blend --python render_colab.py -- \
    --preset festival_night --res 4k --samples 256 --cameras all --output ./outputs

  # 4. Render 180-frame aerial Marina Bay flythrough MP4 video:
  blender --background singapore_marina_bay.blend --python render_colab.py -- \
    --preset blue_hour --res 1080p --samples 96 --animation --output ./outputs

  # 5. Render 480-frame (20.00s @ 24fps, or 1200f @ 60fps) 4K Scored FPV Day-to-Night Fireworks MP4:
  blender --background singapore_marina_bay.blend --python render_colab.py -- \
    --fpv --res 4k --fps 24 --samples 48 --audio ./singapore_fpv_soundtrack_beauty.wav --output ./outputs

  # 6. Render Standalone Alabaster Clay + Dark-Ink Wireframe Interwoven VFX Breakdown MP4:
  blender --background singapore_marina_bay.blend --python render_colab.py -- \
    --fpv-breakdown --res 1080p --fps 24 --clay-samples 10 --output ./outputs
"""

from __future__ import annotations

import argparse
import math
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import bpy
import numpy as np

RES_PRESETS = {
    "4k": (3840, 2160),
    "2k": (2560, 1440),
    "1080p": (1920, 1080),
    "720p": (1280, 720),
    "540p": (960, 540),
    "480p": (856, 480),
}

HERO_CAMERAS = [
    "Cam_01_Merlion_Hero_Panorama",
    "Cam_02_Aerial_MarinaBay_Fireworks",
    "Cam_03_MBS_To_CBD_Skyline",
    "Cam_04_Helix_FPV_Tunnel",
    "Cam_05_Gardens_Supertree_Rhapsody",
    "Cam_06_BayEast_Golden_Skyline",
    "Cam_07_SkyPark_BirdsEye_Night",
    "Cam_08_Promontory_Esplanade_Wide",
]

HERO_FIREWORKS_FRAME = 420
FESTIVAL_FINALE_FRAME = 456
DAYLIGHT_HERO_FRAME = 85
FPV_NATIVE_FRAMES = 480  # V4 Tight Director's Cut: 20.00s @ 24fps

PRESET_DEFAULT_FRAME = {
    "blue_hour": HERO_FIREWORKS_FRAME,
    "festival_night": FESTIVAL_FINALE_FRAME,
    "daylight": DAYLIGHT_HERO_FRAME,
}


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(
        description="Production Google Colab Cycles GPU renderer for Singapore Marina Bay & Fireworks (Blender 5.2.0 LTS)"
    )
    parser.add_argument(
        "--preset",
        default="blue_hour",
        choices=["blue_hour", "daylight", "festival_night", "both"],
        help="Lighting preset: blue_hour (F420), festival_night (F456), daylight (F085), or both (blue_hour+daylight)",
    )
    parser.add_argument(
        "--res",
        default="4k",
        help="Output resolution: 4k (3840x2160), 2k (2560x1440), 1080p (1920x1080), 720p, 480p (856x480), or WxH",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Cycles render samples per pixel (default: 48 for --fpv, 96 for --animation, 256 for stills)",
    )
    parser.add_argument(
        "--frame",
        type=int,
        default=None,
        help="Optional explicit still frame override (defaults to 420 blue_hour, 456 festival_night, 85 daylight)",
    )
    parser.add_argument(
        "--cameras",
        default="all",
        help="'all' for all 8 hero cameras, or comma-separated camera names",
    )
    parser.add_argument(
        "--format",
        default="PNG",
        choices=["PNG", "OPEN_EXR"],
        help="Output file format for stills: lossless 16-bit PNG or 32-bit OPEN_EXR (default: PNG)",
    )
    parser.add_argument("--output", default="./renders", help="Output directory for rendered images/video")
    parser.add_argument("--animation", action="store_true", help="Render 180-frame Cam_Flythrough MP4")
    parser.add_argument(
        "--fpv",
        action="store_true",
        help="Render One-Take FPV Day-to-Night Fireworks Cinema (`Cam_FPV_Singapore_Show`)",
    )
    parser.add_argument(
        "--pass-mode",
        default="beauty",
        choices=["beauty", "clay", "wireframe", "nort"],
        help="FPV render pass mode for --fpv: 'beauty' (Cycles OptiX RT), 'clay' (Pure Porcelain Clay AO), 'wireframe' (Blueprint Cyan Wireframe), or 'nort' (Un-Raytraced Base Shaded No-RT)",
    )
    parser.add_argument(
        "--fpv-breakdown",
        action="store_true",
        help="Render Standalone Alabaster Clay + Dark-Ink Wireframe Interwoven VFX Breakdown MP4",
    )
    parser.add_argument("--clay-samples", type=int, default=12, help="Samples/px for Clay AO pass (default: 12)")
    parser.add_argument("--wire-samples", type=int, default=8, help="Samples/px for Wireframe pass (default: 8)")
    parser.add_argument("--nort-samples", type=int, default=6, help="Samples/px for No-RT Base pass (default: 6)")
    parser.add_argument("--min-samples", type=int, default=16, help="Adaptive sampling min samples floor (default: 16)")
    parser.add_argument("--frame-start", type=int, default=1, help="Animation/FPV start frame (default: 1)")
    parser.add_argument(
        "--frame-end",
        type=int,
        default=None,
        help="Animation/FPV end frame (default: scene.frame_end [576 for V9, 480 for V4] at 24fps, 180 for --animation)",
    )
    parser.add_argument(
        "--frames",
        default=None,
        help="Optional comma-separated probe frame list for --fpv (e.g. '84,165,304,550'); overrides --frame-start/--frame-end and skips MP4 encode",
    )
    parser.add_argument("--fps", type=int, default=None, help="Video FPS (default: 24 for --fpv/--fpv-breakdown, 30 for --animation)")
    parser.add_argument("--audio", default=None, help="Optional 48kHz stereo WAV soundtrack to mux as 256kbps AAC")
    parser.add_argument("--resume", action="store_true", help="Skip already-rendered PNG frames during video rendering")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify GPU detection, packed assets, cameras, lighting controls & FPV readiness without rendering",
    )
    return parser.parse_args(argv)


def parse_resolution(res_str: str):
    key = res_str.lower().strip()
    if key in RES_PRESETS:
        return RES_PRESETS[key]
    if "x" in key:
        parts = key.split("x", 1)
        return (int(parts[0]), int(parts[1]))
    raise ValueError(f"Unsupported resolution '{res_str}'. Use 4k, 2k, 1080p, 720p, or WxH.")


def configure_cycles_gpu(scene, samples: int, adaptive_threshold: float = 0.015, min_samples: int = 16, fast_aerial: bool = False):
    """Auto-detect optimal Cycles backend: OPTIX (T4/L4/A100/H100) -> CUDA -> METAL -> CPU."""
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences

    selected_backend = "CPU"
    selected_devices = []

    for backend in ("OPTIX", "CUDA", "METAL"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            matching = [d for d in prefs.devices if d.type == backend]
            if matching:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                scene.cycles.device = "GPU"
                selected_backend = backend
                selected_devices = [d.name for d in matching]
                break
        except Exception:
            continue

    if selected_backend == "CPU":
        try:
            prefs.compute_device_type = "NONE"
        except Exception:
            pass
        scene.cycles.device = "CPU"
        selected_devices = ["CPU"]

    scene.cycles.samples = int(samples)
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = 42
    if hasattr(scene.cycles, "use_light_tree"):
        scene.cycles.use_light_tree = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = float(adaptive_threshold)
    scene.cycles.adaptive_min_samples = min(int(samples), max(1, int(min_samples)))

    scene.cycles.use_denoising = True
    denoiser_label = "OPENIMAGEDENOISE (RGB_ALBEDO_NORMAL+ACCURATE)"
    if fast_aerial and selected_backend == "OPTIX":
        try:
            scene.cycles.denoiser = "OPTIX"
            scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
            denoiser_label = "OPTIX_HARDWARE (RGB_ALBEDO_NORMAL)"
        except Exception:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
            scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
            if hasattr(scene.cycles, "denoising_prefilter"):
                scene.cycles.denoising_prefilter = "FAST"
            if hasattr(scene.cycles, "denoising_use_gpu"):
                scene.cycles.denoising_use_gpu = True
            denoiser_label = "OPENIMAGEDENOISE (RGB_ALBEDO_NORMAL+FAST)"
    else:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        if hasattr(scene.cycles, "denoising_prefilter"):
            scene.cycles.denoising_prefilter = "FAST" if fast_aerial else "ACCURATE"
        if hasattr(scene.cycles, "denoising_use_gpu"):
            scene.cycles.denoising_use_gpu = (selected_backend in ("OPTIX", "CUDA", "METAL"))
        if fast_aerial:
            denoiser_label = "OPENIMAGEDENOISE (RGB_ALBEDO_NORMAL+FAST)"

    dev_str = " ".join(selected_devices).upper()
    high_vram = any(k in dev_str for k in ("G4", "RTX PRO", "L4", "A100", "H100", "H200", "B200", "4090", "5090", "6000"))
    if hasattr(scene.cycles, "use_auto_tile"):
        if fast_aerial and high_vram:
            scene.cycles.use_auto_tile = False
        else:
            scene.cycles.use_auto_tile = True
            scene.cycles.tile_size = 2048

    # Keep transparent_max_bounces=32 so V2 pyro smoke, fireworks, Spectra lasers/mist, biodomes & dense foliage stay 100% artifact-free!
    if fast_aerial:
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 4
        scene.cycles.transmission_bounces = 6
        scene.cycles.volume_bounces = 0
        scene.cycles.transparent_max_bounces = 32
        scene.cycles.caustics_reflective = False
        scene.cycles.caustics_refractive = False
    else:
        scene.cycles.max_bounces = 10
        scene.cycles.diffuse_bounces = 4
        scene.cycles.glossy_bounces = 6
        scene.cycles.transmission_bounces = 8
        scene.cycles.volume_bounces = 0
        scene.cycles.transparent_max_bounces = 32
    scene.cycles.sample_clamp_direct = 36.0
    scene.cycles.sample_clamp_indirect = 10.0

    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = True

    print(f"[render_colab] Cycles Backend : {selected_backend} ({selected_devices})")
    print(
        f"[render_colab] Denoiser       : {denoiser_label}, Adaptive={adaptive_threshold}, "
        f"min_samples={scene.cycles.adaptive_min_samples}, bounces={scene.cycles.max_bounces}/transp={scene.cycles.transparent_max_bounces}, "
        f"auto_tile={getattr(scene.cycles, 'use_auto_tile', True)}, anim_seed=False"
    )
    return selected_backend, selected_devices


def iter_action_fcurves(action):
    """Yield all FCurves from a Blender 5.2 slotted Action (with legacy fallback)."""
    if action is None:
        return
    layers = getattr(action, "layers", None)
    if layers is not None:
        for layer in layers:
            for strip in getattr(layer, "strips", []):
                for bag in getattr(strip, "channelbags", []):
                    for fc in getattr(bag, "fcurves", []):
                        yield fc
    elif hasattr(action, "fcurves"):
        for fc in action.fcurves:
            yield fc


def _find_fpv_camera():
    for name in ("Cam_FPV_Singapore_Show", "Cam_FPV_DayToNight"):
        obj = bpy.data.objects.get(name)
        if obj is not None and obj.type == "CAMERA":
            return obj
    for obj in bpy.data.objects:
        if obj.type == "CAMERA" and "fpv" in obj.name.lower():
            return obj
    return None


def _find_fpv_world():
    for name in ("World_DayToNight_FPV", "World_FPV_Singapore", "World_Singapore_FPV", "World_FPV_Show"):
        w = bpy.data.worlds.get(name)
        if w is not None:
            return w
    for w in bpy.data.worlds:
        if w.get("_fpv_world") or "fpv" in w.name.lower() or "daytonight" in w.name.lower():
            return w
    return None


def _set_fpv_d2n_mute(mute: bool, skip_camera: bool = False) -> int:
    """Mute or unmute all FPV Day-to-Night lighting/exposure/compositor/world F-Curves."""
    cam = _find_fpv_camera() if skip_camera else None
    cam_act = cam.animation_data.action if (cam and cam.animation_data) else None
    count = 0
    for act in bpy.data.actions:
        if skip_camera and (act == cam_act or "cam_fpv" in act.name.lower()):
            continue
        if act.get("_fpv_d2n") or act.get("_fpv_show") or act.get("_fpv_singapore"):
            for fc in iter_action_fcurves(act):
                fc.mute = bool(mute)
                count += 1
    return count


def _is_wordmark_obj(obj) -> bool:
    if obj.get("_fpv_only_wordmark"):
        return True
    low = obj.name.lower()
    return "singapore_wordmark" in low or "wordmark_singapore" in low


def _is_spectacle_show_obj(obj) -> bool:
    """Return True for Fireworks bursts/launches/smoke/lights & Spectra lasers/fountains (hidden in daylight!)."""
    low = obj.name.lower()
    if any(k in low for k in (
        "fw_launch", "fw_smoke", "fw_burst", "light_fw_",
        "spectra_laser", "laser_", "spectra_mist", "spectra_fountain", "spectra_curtain",
    )):
        return True
    for col in obj.users_collection:
        cn = col.name.lower()
        if any(k in cn for k in (
            "fw_bursts", "fw_launches", "fw_smokebloom", "fw_burstlights",
            "spectra_lasers", "spectra_fountains",
        )):
            return True
    return False


def _ensure_prototype_collections_hidden():
    """Keep ALL Geometry Nodes prototype collections permanently hidden in render."""
    for col in bpy.data.collections:
        cn = col.name
        if cn in ("BayEnv_Tree_Prototypes", "LivingCity_Prototypes", "Gardens_Foliage_Prototypes") or cn.startswith("LC_SG_"):
            col.hide_render = True
            col.hide_viewport = True


def _set_spectra_uplights_active(active: bool) -> int:
    """Enable or cleanly zero ALL 7 Spectra SPOT uplights (muting pulsing energy F-curves in daylight)."""
    count = 0
    for obj in bpy.data.objects:
        if obj.type != "LIGHT" or obj.data is None:
            continue
        if not obj.name.startswith("Light_Spectra_Uplight_"):
            continue
        ld = obj.data
        act = ld.animation_data.action if ld.animation_data else None
        if act is not None:
            for fc in iter_action_fcurves(act):
                fc.mute = not active
        if active:
            obj.hide_render = False
            obj.hide_viewport = False
            if ld.energy < 1.0:
                ld.energy = 42000.0
        else:
            ld.energy = 0.0
            obj.hide_render = True
            obj.hide_viewport = True
        count += 1
    return count


def apply_scene_preset(scene, preset: str, frame: Optional[int] = None) -> int:
    """Self-contained preset switcher aligned 1:1 with `build_lighting_cams.py`:
      - blue_hour      : World_BlueHour_MarinaBay (NF=1.00, Show=1.00, exp=+0.08, default F420)
      - festival_night : World_Festival_Night_MarinaBay (NF=1.00, Show=1.15, exp=+0.04, default F456)
      - daylight       : World_Tropical_Daylight (NF=0.05, Show=0.00, exp=-0.14, default F085)
    """
    preset = preset.lower().strip()
    is_day = (preset == "daylight")
    is_festival = (preset == "festival_night")
    is_night = not is_day
    target_frame = int(frame) if frame is not None else PRESET_DEFAULT_FRAME.get(preset, HERO_FIREWORKS_FRAME)

    # 0. Mute FPV Day-to-Night curves & disable motion blur for static hero renders
    _set_fpv_d2n_mute(True, skip_camera=False)
    scene.render.use_motion_blur = False
    scene.render.frame_map_old = 100
    scene.render.frame_map_new = 100
    _ensure_prototype_collections_hidden()

    # 1. Switch World cleanly (matches exact names in build_lighting_cams.py)
    world_candidates = {
        "daylight": ("World_Tropical_Daylight", "World_Daylight", "World_Singapore_Daylight"),
        "blue_hour": ("World_BlueHour_MarinaBay", "World_BlueHour", "World_Singapore_BlueHour"),
        "festival_night": ("World_Festival_Night_MarinaBay", "World_FestivalNight", "World_BlueHour_MarinaBay", "World_BlueHour"),
    }.get(preset, ("World_BlueHour_MarinaBay", "World_BlueHour"))
    target_world = None
    for wn in world_candidates:
        target_world = bpy.data.worlds.get(wn)
        if target_world is not None:
            break
    if target_world is not None:
        scene.world = target_world
    else:
        print(f"[render_colab] WARNING: World for '{preset}' not found in .blend; keeping active world.")

    # 2. Update ALL Singapore_Lighting_Control node groups (Night_Factor + Show_Intensity!)
    nf_val = 0.05 if is_day else 1.00
    show_val = 0.00 if is_day else (1.15 if is_festival else 1.00)
    for ng in bpy.data.node_groups:
        if ng.bl_idname == "ShaderNodeTree" and ng.name.startswith("Singapore_Lighting_Control"):
            v_nf = ng.nodes.get("Night_Factor")
            if v_nf is not None and len(v_nf.outputs) > 0:
                v_nf.outputs[0].default_value = nf_val
            v_sh = ng.nodes.get("Show_Intensity")
            if v_sh is not None and len(v_sh.outputs) > 0:
                v_sh.outputs[0].default_value = show_val

    # 3. Zero/restore all 7 Spectra SPOT uplights cleanly
    n_spectra = _set_spectra_uplights_active(not is_day)

    # 4. Hide FPV-only SINGAPORE wordmark; toggle suns, fireworks & static night lights cleanly!
    night_mult = 1.12 if is_festival else 1.0
    for obj in bpy.data.objects:
        if _is_wordmark_obj(obj):
            obj.hide_render = True
            obj.hide_viewport = True
            continue
        if obj.type == "LIGHT" and obj.data is not None:
            role = str(obj.get("_preset_role", "")).lower()
            nm = obj.name
            if role == "fpv_sunset_only" or nm == "Sun_FPV_Sunset":
                obj.hide_render = True
                obj.hide_viewport = True
            elif role == "daylight_only" or nm in ("Sun_Tropical_Daylight", "Sun_Daylight"):
                obj.hide_render = not is_day
                obj.hide_viewport = not is_day
                obj.data.energy = float(obj.data.get("_base_energy", 4.2)) if is_day else 0.0
            elif role == "blue_hour_only" or nm in ("Sun_BlueHour_Rim", "Sun_BlueHour"):
                obj.hide_render = is_day or is_festival
                obj.hide_viewport = is_day or is_festival
                obj.data.energy = 0.03 if (not is_day and not is_festival) else 0.0
            elif nm.startswith("Light_Spectra_Uplight_"):
                continue  # Handled by _set_spectra_uplights_active
            elif nm.startswith("Light_FW_"):
                obj.hide_render = is_day
                obj.hide_viewport = is_day
            elif obj.data.type != "SUN":
                base_e = float(obj.data.get("_base_energy", obj.data.energy))
                if "_base_energy" not in obj.data:
                    obj.data["_base_energy"] = base_e
                obj.data.energy = 0.0 if is_day else (base_e * night_mult)
                obj.hide_render = is_day
                obj.hide_viewport = is_day
            continue
        if _is_spectacle_show_obj(obj):
            obj.hide_render = is_day
            continue
        if obj.get("_night_only") or "LightTrails" in obj.name:
            obj.hide_render = is_day

    # 5. AgX Color Management & Zero-Seam Alpha+Environment Mist Compositor in-place update
    scene.render.use_compositing = True
    scene.render.film_transparent = True
    for vl in scene.view_layers:
        vl.use_pass_mist = True
        vl.use_pass_z = True
        vl.use_pass_environment = True

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    default_exp = -0.14 if is_day else (0.04 if is_festival else 0.08)
    exp_key = {
        "daylight": "_sg_daylight_exposure",
        "blue_hour": "_sg_bluehour_exposure",
        "festival_night": "_sg_festival_exposure",
    }.get(preset, "_sg_bluehour_exposure")
    scene.view_settings.exposure = float(scene.get(exp_key, default_exp))

    ng = getattr(scene, "compositing_node_group", None)
    if ng is not None:
        rx = max(640, scene.render.resolution_x)
        ry = max(360, scene.render.resolution_y)
        blue_col = tuple(float(c) for c in scene.get("_sg_mist_blue_rgba", (0.022, 0.028, 0.056, 1.0)))
        fest_col = tuple(float(c) for c in scene.get("_sg_mist_festival_rgba", (0.013, 0.017, 0.036, 1.0)))
        day_col = tuple(float(c) for c in scene.get("_sg_mist_day_rgba", (0.56, 0.65, 0.76, 1.0)))
        mist_col = day_col if is_day else (fest_col if is_festival else blue_col)
        g_th, g_st, g_sz = (3.20, 0.10, 0.50) if is_day else ((1.75, 0.42, 0.54) if is_festival else (1.95, 0.36, 0.52))
        h_th, h_st = (5.00, 0.04) if is_day else ((2.80, 0.20) if is_festival else (3.20, 0.16))
        for node in ng.nodes:
            if node.name == "Mist_Atmosphere_Mix" and len(node.inputs) > 7:
                node.inputs[7].default_value = mist_col
            elif node.name == "Mist_Strength" and len(node.inputs) > 1:
                node.inputs[1].default_value = 1.00
            elif node.bl_idname == "CompositorNodeGlare":
                if node.name == "Glare_Atmo_Halation":
                    if "Threshold" in node.inputs:
                        node.inputs["Threshold"].default_value = h_th
                    if "Strength" in node.inputs:
                        node.inputs["Strength"].default_value = h_st
                else:
                    if "Threshold" in node.inputs:
                        node.inputs["Threshold"].default_value = g_th
                    if "Strength" in node.inputs:
                        node.inputs["Strength"].default_value = g_st
                    if "Size" in node.inputs:
                        node.inputs["Size"].default_value = g_sz
            elif node.bl_idname == "CompositorNodeBlur" and "Size" in node.inputs:
                node.inputs["Size"].default_value = (rx * 0.18, ry * 0.18)

    scene.frame_set(target_frame)
    scene["lighting_preset"] = preset
    print(
        f"[render_colab] Active Preset  : {preset} (NF={nf_val:.2f}, Show={show_val:.2f}, "
        f"world={scene.world.name if scene.world else None}, spectra={'OFF' if is_day else 'ON'}[{n_spectra}], Frame=F{target_frame:03d})"
    )
    return target_frame


def configure_output_format(scene, fmt: str):
    img = scene.render.image_settings
    if fmt == "OPEN_EXR":
        img.file_format = "OPEN_EXR"
        img.color_mode = "RGBA"
        img.color_depth = "32"
        img.exr_codec = "ZIP"
        return ".exr"
    img.file_format = "PNG"
    img.color_mode = "RGB"
    img.color_depth = "16"
    img.compression = 15
    return ".png"


def activate_fpv_mode_colab(scene, fps: int = 24) -> int:
    """Self-contained activation of Singapore FPV Day-to-Night Fireworks rig (`Cam_FPV_Singapore_Show`)."""
    _ensure_prototype_collections_hidden()
    unmuted = _set_fpv_d2n_mute(False, skip_camera=False)

    w_fpv = _find_fpv_world()
    if w_fpv is not None:
        scene.world = w_fpv
    else:
        print("[render_colab] WARNING: Dedicated FPV world not found; using scene active world.")

    cam = _find_fpv_camera()
    if cam is None:
        raise RuntimeError("Cam_FPV_Singapore_Show not found in .blend!")
    scene.camera = cam

    # Restore lights (keeping Sun_Tropical_Daylight hidden — Sun_FPV_Sunset drives daylight+sunset!),
    # unmute Spectra uplights' pulsing energy F-curves, restore spectacle VFX & wordmark eval!
    for obj in bpy.data.objects:
        if obj.type == "LIGHT" and obj.data is not None:
            if obj.name == "Sun_Tropical_Daylight" or obj.get("_preset_role") == "daylight_only":
                obj.hide_render = True
                obj.hide_viewport = True
            else:
                obj.hide_render = False
                obj.hide_viewport = False
                if obj.name.startswith("Light_Spectra_Uplight_"):
                    act = obj.data.animation_data.action if obj.data.animation_data else None
                    if act is not None:
                        for fc in iter_action_fcurves(act):
                            fc.mute = False
        elif _is_spectacle_show_obj(obj):
            obj.hide_render = False
        elif _is_wordmark_obj(obj):
            obj.hide_viewport = False
            if obj.type == "EMPTY":
                obj.hide_render = False

    scene.render.film_transparent = True
    scene.render.fps = int(fps)
    if int(fps) != 24:
        scene.render.frame_map_old = 24
        scene.render.frame_map_new = int(fps)
    else:
        scene.render.frame_map_old = 100
        scene.render.frame_map_new = 100

    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.30
    scene.render.use_compositing = True
    for vl in scene.view_layers:
        vl.use_pass_mist = True
        vl.use_pass_z = True
        vl.use_pass_environment = True

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"

    ng = getattr(scene, "compositing_node_group", None)
    if ng is not None:
        rx = max(640, scene.render.resolution_x)
        ry = max(360, scene.render.resolution_y)
        for node in ng.nodes:
            if node.bl_idname == "CompositorNodeBlur" and "Size" in node.inputs:
                node.inputs["Size"].default_value = (rx * 0.18, ry * 0.18)

    print(
        f"[render_colab] FPV Mode Active: cam={cam.name} | world={scene.world.name if scene.world else 'None'} | "
        f"unmuted_fcurves={unmuted} | fps={fps} (map {scene.render.frame_map_old}->{scene.render.frame_map_new})"
    )
    return unmuted


def _relocate_mp4_faststart(mp4_path: Path):
    raw = mp4_path.read_bytes()
    atoms = []
    pos, n = 0, len(raw)
    while pos + 8 <= n:
        sz, tp = struct.unpack(">I4s", raw[pos:pos + 8])
        if sz == 1:
            sz = struct.unpack(">Q", raw[pos + 8:pos + 16])[0]
        elif sz == 0:
            sz = n - pos
        atoms.append((tp.decode("latin1"), pos, sz))
        pos += sz
    names = [a[0] for a in atoms]
    if "moov" not in names or "mdat" not in names or names.index("moov") < names.index("mdat"):
        return
    moov_atom = [a for a in atoms if a[0] == "moov"][0]
    moov_bytes = bytearray(raw[moov_atom[1]:moov_atom[1] + moov_atom[2]])
    shift = len(moov_bytes)
    containers = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf", b"udta"}

    def _patch(buf, start, end, delta):
        p = start
        while p + 8 <= end:
            sz, tp = struct.unpack(">I4s", buf[p:p + 8])
            hdr = 8
            if sz == 1:
                sz = struct.unpack(">Q", buf[p + 8:p + 16])[0]
                hdr = 16
            elif sz == 0:
                sz = end - p
            if tp in containers:
                _patch(buf, p + hdr, p + sz, delta)
            elif tp == b"stco":
                cnt = struct.unpack(">I", buf[p + hdr + 4:p + hdr + 8])[0]
                for i in range(cnt):
                    off = p + hdr + 8 + i * 4
                    struct.pack_into(">I", buf, off, struct.unpack(">I", buf[off:off + 4])[0] + delta)
            elif tp == b"co64":
                cnt = struct.unpack(">I", buf[p + hdr + 4:p + hdr + 8])[0]
                for i in range(cnt):
                    off = p + hdr + 8 + i * 8
                    struct.pack_into(">Q", buf, off, struct.unpack(">Q", buf[off:off + 8])[0] + delta)
            p += sz

    _patch(moov_bytes, 0, len(moov_bytes), shift)
    out = bytearray()
    for t, p, s in atoms:
        if t == "ftyp":
            out.extend(raw[p:p + s])
            out.extend(moov_bytes)
        elif t == "moov":
            continue
        else:
            out.extend(raw[p:p + s])
    mp4_path.write_bytes(out)


def _is_alpha_foliage_material(mat) -> bool:
    """Detect alpha-cutout botanical leaf-sprig shaders so Clay AO & Wireframe preserve crisp leaf silhouettes."""
    if mat is None:
        return False
    if mat.get("_photoreal_alpha_foliage"):
        return True
    nt = getattr(mat, "node_tree", None)
    if nt is not None:
        has_leaf_img = any(
            n.type == "TEX_IMAGE" and n.image is not None and "leaf" in n.image.name.lower()
            for n in nt.nodes
        )
        has_transp = any(n.type == "BSDF_TRANSPARENT" for n in nt.nodes)
        if has_leaf_img and has_transp:
            return True
    return False


def _find_packed_leaf_image():
    for im in bpy.data.images:
        if "leaf" in im.name.lower():
            return im
    return None


def _is_vfx_mist_or_transparent_material(mat) -> bool:
    """Detect volumetric/transparent mist, spray-halo, foam, smoke, wake & laser shaders so they
    NEVER turn into solid gray/cyan blob cones in Clay AO, Wireframe, or No-RT Base passes!"""
    if mat is None:
        return False
    nl = mat.name.lower()
    return any(
        k in nl
        for k in (
            "mistveil",
            "splashhalo",
            "sprayfan",
            "splashfoam",
            "smokeglow",
            "watermist",
            "wake_foam",
            "vfx_firework_",
            "vfx_spectra_laser",
            "vfx_spectra_watermist",
        )
    )


def _is_vfx_helper_for_tech_pass(obj) -> bool:
    """Return True for lights, firework smoke/bursts/crackle/launches, Spectra lasers & water mist,
    and Merlion splash-foam clouds that must be hidden in Clay AO, Wireframe & No-RT Base passes.
    Preserves physical architecture: FW_Barges, Spectra_Stage_And_Prism, Merlion_Statue_Hero (27k tris),
    Merlion_Cub_Statue, Merlion_Water_Spout_Arc (mist slots stripped to transparent), 328 spectators,
    Google_3DTiles_Outer, MBS_Hero, Gardens_Bay, CBD_Skyline & all 9 solid SINGAPORE monoliths!"""
    if obj.type == "LIGHT":
        return True
    if obj.get("_night_only") or "LightTrails" in obj.name:
        return True
    nl = obj.name.lower()
    if nl in ("spectra_water_fountains", "merlion_water_splash_foam"):
        return True
    if any(
        k in nl
        for k in (
            "fw_smoke",
            "fw_burst",
            "fw_crackle",
            "fw_launch",
            "fw_pistil",
            "light_fw_",
            "light_spectra_",
            "spectra_mist",
            "spectra_laser",
            "laser_skypark",
            "spectra_wf_",
        )
    ):
        return True
    for col in obj.users_collection:
        cn = col.name.lower()
        if cn in (
            "fw_smokebloom",
            "fw_bursts",
            "fw_crackle",
            "fw_launches",
            "fw_burstlights",
            "spectra_lasers",
            "spectra_lights",
        ):
            return True
    return False


def _unmute_camera_and_wordmark_actions_only_sg() -> int:
    """Mute Day-to-Night lighting/world/exposure/compositor F-Curves while keeping `Cam_FPV_Singapore_Show`
    (location, rotation, lens!), Singapore Flyer rotor/capsules, and all 9 solid `SINGAPORE_Wordmark_*`
    monoliths 100% synced with Beauty!"""
    _set_fpv_d2n_mute(True, skip_camera=True)
    unmuted = 0
    for act in bpy.data.actions:
        nm = act.name
        if (
            nm in ("Cam_FPV_Singapore_Show_Path", "Flyer_Wheel_RotorAction")
            or nm.startswith("FPV_SG_Monolith_")
            or nm.startswith("Flyer_Capsule_")
        ):
            for fc in iter_action_fcurves(act):
                fc.mute = False
                unmuted += 1
    return unmuted


def _build_invisible_transparent_material():
    mat = bpy.data.materials.get("Mat_VFX_TechPass_HideTransparent") or bpy.data.materials.new(
        "Mat_VFX_TechPass_HideTransparent"
    )
    if getattr(mat, "node_tree", None) is None and hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(tr.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _swap_scene_materials_for_tech_pass(base_mat, leaf_mat, hide_mat):
    """Replace mesh material slots across scene objects AND Geometry Nodes prototypes:
    - Volumetric mist/foam/spray halos -> pure transparent `hide_mat` (zero solid blobs!)
    - Alpha-cutout foliage -> `leaf_mat`
    - All architectural / Google 3D / Merlion / crowd / SINGAPORE geometry -> `base_mat`."""
    swapped_solid = 0
    swapped_leaf = 0
    swapped_hide = 0
    visited_meshes = set()

    def _pick(orig):
        if _is_vfx_mist_or_transparent_material(orig):
            return hide_mat, "hide"
        if _is_alpha_foliage_material(orig):
            return leaf_mat, "leaf"
        return base_mat, "solid"

    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        me = obj.data
        if len(obj.material_slots) == 0:
            if me.name not in visited_meshes:
                me.materials.append(base_mat)
                visited_meshes.add(me.name)
                swapped_solid += 1
            continue
        for idx, slot in enumerate(obj.material_slots):
            target, kind = _pick(slot.material)
            if slot.link == "OBJECT":
                slot.material = target
            elif me.name not in visited_meshes and idx < len(me.materials):
                me.materials[idx] = target
            if kind == "hide":
                swapped_hide += 1
            elif kind == "leaf":
                swapped_leaf += 1
            else:
                swapped_solid += 1
        visited_meshes.add(me.name)

    for me in bpy.data.meshes:
        if me.name in visited_meshes:
            continue
        if len(me.materials) == 0:
            me.materials.append(base_mat)
            swapped_solid += 1
        else:
            for idx in range(len(me.materials)):
                target, kind = _pick(me.materials[idx])
                me.materials[idx] = target
                if kind == "hide":
                    swapped_hide += 1
                elif kind == "leaf":
                    swapped_leaf += 1
                else:
                    swapped_solid += 1
    return swapped_solid, swapped_leaf, swapped_hide


def _build_v9_pure_clay_ao_materials():
    """V9 Museum Warm Porcelain Clay AO shader (`Mat_VFX_PureClay_AO`) + alpha-cutout leaf companion —
    ZERO wireframe lines! Matches Shanghai V11 museum studio maquette aesthetics cleanly."""
    def _build_clay_core(nt, out_bsdf_loc=(280, 0)):
        nodes, links = nt.nodes, nt.links
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = out_bsdf_loc
        bsdf.inputs["Metallic"].default_value = 0.0
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.28

        geom = nodes.new("ShaderNodeNewGeometry")
        sep = nodes.new("ShaderNodeSeparateXYZ")
        links.new(geom.outputs["Position"], sep.inputs["Vector"])

        land_mask = nodes.new("ShaderNodeMapRange")
        land_mask.clamp = True
        land_mask.inputs["From Min"].default_value = 0.12
        land_mask.inputs["From Max"].default_value = 0.45
        links.new(sep.outputs["Z"], land_mask.inputs["Value"])

        ao = nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 8
        ao.inputs["Distance"].default_value = 18.0
        ao_ramp = nodes.new("ShaderNodeValToRGB")
        ao_ramp.color_ramp.elements[0].position = 0.10
        ao_ramp.color_ramp.elements[0].color = (0.30, 0.32, 0.36, 1.0)  # Crisp studio crevice AO
        ao_ramp.color_ramp.elements[1].position = 0.88
        ao_ramp.color_ramp.elements[1].color = (0.76, 0.77, 0.79, 1.0)  # Museum warm porcelain clay
        links.new(ao.outputs["AO"], ao_ramp.inputs["Fac"])

        mix_water = nodes.new("ShaderNodeMix")
        mix_water.data_type = "RGBA"
        mix_water.inputs[6].default_value = (0.48, 0.54, 0.60, 1.0)
        links.new(land_mask.outputs["Result"], mix_water.inputs[0])
        links.new(ao_ramp.outputs["Color"], mix_water.inputs[7])
        links.new(mix_water.outputs[2], bsdf.inputs["Base Color"])

        r_map = nodes.new("ShaderNodeMapRange")
        r_map.clamp = True
        r_map.inputs["To Min"].default_value = 0.18
        r_map.inputs["To Max"].default_value = 0.68
        links.new(land_mask.outputs["Result"], r_map.inputs["Value"])
        links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])
        return bsdf

    mat_solid = bpy.data.materials.get("Mat_VFX_PureClay_AO") or bpy.data.materials.new("Mat_VFX_PureClay_AO")
    if getattr(mat_solid, "node_tree", None) is None and hasattr(mat_solid, "use_nodes"):
        mat_solid.use_nodes = True
    nt = mat_solid.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (580, 0)
    bsdf = _build_clay_core(nt)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    mat_leaf = bpy.data.materials.get("Mat_VFX_PureClay_AO_LeafCutout") or bpy.data.materials.new("Mat_VFX_PureClay_AO_LeafCutout")
    if getattr(mat_leaf, "node_tree", None) is None and hasattr(mat_leaf, "use_nodes"):
        mat_leaf.use_nodes = True
    nt_l = mat_leaf.node_tree
    nt_l.nodes.clear()
    out_l = nt_l.nodes.new("ShaderNodeOutputMaterial")
    out_l.location = (860, 0)
    bsdf_l = _build_clay_core(nt_l, out_bsdf_loc=(220, 80))
    leaf_img = _find_packed_leaf_image()
    if leaf_img is not None:
        tc = nt_l.nodes.new("ShaderNodeTexCoord")
        tex = nt_l.nodes.new("ShaderNodeTexImage")
        tex.image = leaf_img
        tex.extension = "CLIP"
        nt_l.links.new(tc.outputs["UV"], tex.inputs["Vector"])
        amap = nt_l.nodes.new("ShaderNodeMapRange")
        amap.clamp = True
        amap.inputs["From Min"].default_value = 0.26
        amap.inputs["From Max"].default_value = 0.54
        nt_l.links.new(tex.outputs["Alpha"], amap.inputs["Value"])
        transp = nt_l.nodes.new("ShaderNodeBsdfTransparent")
        mix_a = nt_l.nodes.new("ShaderNodeMixShader")
        nt_l.links.new(amap.outputs["Result"], mix_a.inputs["Fac"])
        nt_l.links.new(transp.outputs["BSDF"], mix_a.inputs[1])
        nt_l.links.new(bsdf_l.outputs["BSDF"], mix_a.inputs[2])
        nt_l.links.new(mix_a.outputs["Shader"], out_l.inputs["Surface"])
    else:
        nt_l.links.new(bsdf_l.outputs["BSDF"], out_l.inputs["Surface"])
    mat_leaf["_photoreal_alpha_foliage"] = True
    return mat_solid, mat_leaf


def _build_v9_tech_wireframe_materials():
    """V9 Dark Blueprint Glowing Cyan Wireframe shader (`Mat_VFX_Tech_Wireframe`) + leaf companion.
    Attenuates bay water/ground grid (0.46x) so MBS, Helix DNA cage, Supertrees, sculpted 27k-tri
    Merlion scales, 328 spectators & 930 Google 3D tiles glow razor-crisp!"""
    def _build_wire_core(nt, edge_boost=2.4, wire_size=1.22):
        nodes, links = nt.nodes, nt.links
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (220, 60)
        bsdf.inputs["Base Color"].default_value = (0.032, 0.046, 0.072, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Roughness"].default_value = 0.82
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.15

        geom = nodes.new("ShaderNodeNewGeometry")
        sep = nodes.new("ShaderNodeSeparateXYZ")
        links.new(geom.outputs["Position"], sep.inputs["Vector"])

        arch_boost = nodes.new("ShaderNodeMapRange")
        arch_boost.clamp = True
        arch_boost.inputs["From Min"].default_value = 0.25
        arch_boost.inputs["From Max"].default_value = 3.80
        arch_boost.inputs["To Min"].default_value = 0.46
        arch_boost.inputs["To Max"].default_value = 1.00
        links.new(sep.outputs["Z"], arch_boost.inputs["Value"])

        wf = nodes.new("ShaderNodeWireframe")
        wf.use_pixel_size = True
        wf.inputs["Size"].default_value = float(wire_size)

        em_str = nodes.new("ShaderNodeMath")
        em_str.operation = "MULTIPLY"
        links.new(wf.outputs["Fac"], em_str.inputs[0])
        links.new(arch_boost.outputs["Result"], em_str.inputs[1])

        em_gain = nodes.new("ShaderNodeMath")
        em_gain.operation = "MULTIPLY"
        em_gain.inputs[1].default_value = float(edge_boost)
        links.new(em_str.outputs["Value"], em_gain.inputs[0])

        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (0.42, 0.88, 1.00, 1.0)
        if "Emission Strength" in bsdf.inputs:
            links.new(em_gain.outputs["Value"], bsdf.inputs["Emission Strength"])
        return bsdf

    mat_solid = bpy.data.materials.get("Mat_VFX_Tech_Wireframe") or bpy.data.materials.new("Mat_VFX_Tech_Wireframe")
    if getattr(mat_solid, "node_tree", None) is None and hasattr(mat_solid, "use_nodes"):
        mat_solid.use_nodes = True
    nt = mat_solid.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (560, 0)
    bsdf = _build_wire_core(nt, edge_boost=2.4, wire_size=1.22)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    mat_leaf = bpy.data.materials.get("Mat_VFX_Tech_Wireframe_LeafCutout") or bpy.data.materials.new("Mat_VFX_Tech_Wireframe_LeafCutout")
    if getattr(mat_leaf, "node_tree", None) is None and hasattr(mat_leaf, "use_nodes"):
        mat_leaf.use_nodes = True
    nt_l = mat_leaf.node_tree
    nt_l.nodes.clear()
    out_l = nt_l.nodes.new("ShaderNodeOutputMaterial")
    out_l.location = (860, 0)
    bsdf_l = nt_l.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_l.location = (220, 80)
    bsdf_l.inputs["Base Color"].default_value = (0.035, 0.068, 0.095, 1.0)
    bsdf_l.inputs["Roughness"].default_value = 0.85
    if "Emission Color" in bsdf_l.inputs:
        bsdf_l.inputs["Emission Color"].default_value = (0.36, 0.84, 0.96, 1.0)
    leaf_img = _find_packed_leaf_image()
    if leaf_img is not None:
        tc = nt_l.nodes.new("ShaderNodeTexCoord")
        tex = nt_l.nodes.new("ShaderNodeTexImage")
        tex.image = leaf_img
        tex.extension = "CLIP"
        nt_l.links.new(tc.outputs["UV"], tex.inputs["Vector"])
        amap = nt_l.nodes.new("ShaderNodeMapRange")
        amap.clamp = True
        amap.inputs["From Min"].default_value = 0.26
        amap.inputs["From Max"].default_value = 0.54
        nt_l.links.new(tex.outputs["Alpha"], amap.inputs["Value"])
        rim_lo = nt_l.nodes.new("ShaderNodeMapRange")
        rim_lo.clamp = True
        rim_lo.inputs["From Min"].default_value = 0.26
        rim_lo.inputs["From Max"].default_value = 0.82
        rim_lo.inputs["To Min"].default_value = 1.65
        rim_lo.inputs["To Max"].default_value = 0.32
        nt_l.links.new(tex.outputs["Alpha"], rim_lo.inputs["Value"])
        if "Emission Strength" in bsdf_l.inputs:
            nt_l.links.new(rim_lo.outputs["Result"], bsdf_l.inputs["Emission Strength"])
        transp = nt_l.nodes.new("ShaderNodeBsdfTransparent")
        mix_a = nt_l.nodes.new("ShaderNodeMixShader")
        nt_l.links.new(amap.outputs["Result"], mix_a.inputs["Fac"])
        nt_l.links.new(transp.outputs["BSDF"], mix_a.inputs[1])
        nt_l.links.new(bsdf_l.outputs["BSDF"], mix_a.inputs[2])
        nt_l.links.new(mix_a.outputs["Shader"], out_l.inputs["Surface"])
    else:
        if "Emission Strength" in bsdf_l.inputs:
            bsdf_l.inputs["Emission Strength"].default_value = 0.6
        nt_l.links.new(bsdf_l.outputs["BSDF"], out_l.inputs["Surface"])
    mat_leaf["_photoreal_alpha_foliage"] = True
    return mat_solid, mat_leaf


def setup_v9_clay_ao_pass_colab(scene, w: int, h: int, samples: int = 12, fps: int = 24) -> int:
    """V9 Museum Warm Porcelain Clay AO Pass (12 spp, 1 bounce, zero VFX smoke/mist blobs, crisp Merlion & SINGAPORE!)."""
    _ensure_prototype_collections_hidden()
    unmuted = _unmute_camera_and_wordmark_actions_only_sg()
    hidden_vfx = 0
    for obj in bpy.data.objects:
        if _is_vfx_helper_for_tech_pass(obj):
            obj.hide_render = True
            hidden_vfx += 1
        elif _is_wordmark_obj(obj):
            obj.hide_viewport = False
    scene.render.film_transparent = False

    sun_d = bpy.data.lights.new("V9_Clay_Studio_KeySun", type="SUN")
    sun_d.energy = 3.0
    sun_d.color = (1.0, 0.985, 0.95)
    sun_d.angle = math.radians(5.5)
    sun_o = bpy.data.objects.new("V9_Clay_Studio_KeySun", sun_d)
    sun_o.rotation_euler = (math.radians(46.0), math.radians(14.0), math.radians(-38.0))
    scene.collection.objects.link(sun_o)

    w_clay = bpy.data.worlds.new("World_V9_PureClay_Studio")
    if getattr(w_clay, "node_tree", None) is None and hasattr(w_clay, "use_nodes"):
        w_clay.use_nodes = True
    wnt = w_clay.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    wbg = wnt.nodes.new("ShaderNodeBackground")
    wbg.inputs["Strength"].default_value = 1.15
    wtc = wnt.nodes.new("ShaderNodeTexCoord")
    wsep = wnt.nodes.new("ShaderNodeSeparateXYZ")
    wramp = wnt.nodes.new("ShaderNodeValToRGB")
    wramp.color_ramp.elements[0].position = 0.0
    wramp.color_ramp.elements[0].color = (0.76, 0.80, 0.86, 1.0)
    wramp.color_ramp.elements[1].position = 0.45
    wramp.color_ramp.elements[1].color = (0.92, 0.94, 0.97, 1.0)
    wnt.links.new(wtc.outputs["Generated"], wsep.inputs["Vector"])
    wnt.links.new(wsep.outputs["Z"], wramp.inputs["Fac"])
    wnt.links.new(wramp.outputs["Color"], wbg.inputs["Color"])
    wnt.links.new(wbg.outputs["Background"], wout.inputs["Surface"])
    scene.world = w_clay

    mat_solid, mat_leaf = _build_v9_pure_clay_ao_materials()
    mat_hide = _build_invisible_transparent_material()
    n_sol, n_lf, n_hd = _swap_scene_materials_for_tech_pass(mat_solid, mat_leaf, mat_hide)
    for vl in scene.view_layers:
        vl.material_override = None
        vl.use_pass_mist = False

    cam = _find_fpv_camera()
    if cam is None:
        raise RuntimeError("Cam_FPV_Singapore_Show not found in .blend!")
    scene.camera = cam

    scene.cycles.samples = int(samples)
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = 42
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 16

    scene.render.fps = int(fps)
    if int(fps) != 24:
        scene.render.frame_map_old = 24
        scene.render.frame_map_new = int(fps)
    else:
        scene.render.frame_map_old = 100
        scene.render.frame_map_new = 100
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.14
    scene.render.use_compositing = False
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.10
    print(
        f"[render_colab] V9 Pure Clay AO Pass ready ({w}x{h} @ {samples} spp, 1 bounce, transp=16, "
        f"hidden_vfx={hidden_vfx}, swapped solid={n_sol} leaf={n_lf} mist_hidden={n_hd}, unmuted={unmuted})"
    )
    return unmuted


def setup_v9_wireframe_pass_colab(scene, w: int, h: int, samples: int = 8, fps: int = 24) -> int:
    """V9 Dark Blueprint Cyan Glowing Wireframe Pass (8 spp, 1 bounce, zero VFX smoke/mist blobs!)."""
    _ensure_prototype_collections_hidden()
    unmuted = _unmute_camera_and_wordmark_actions_only_sg()
    hidden_vfx = 0
    for obj in bpy.data.objects:
        if _is_vfx_helper_for_tech_pass(obj):
            obj.hide_render = True
            hidden_vfx += 1
        elif _is_wordmark_obj(obj):
            obj.hide_viewport = False
    scene.render.film_transparent = False

    sun_d = bpy.data.lights.new("V9_Wire_RimSun", type="SUN")
    sun_d.energy = 1.2
    sun_d.color = (0.55, 0.78, 1.0)
    sun_d.angle = math.radians(8.0)
    sun_o = bpy.data.objects.new("V9_Wire_RimSun", sun_d)
    sun_o.rotation_euler = (math.radians(42.0), math.radians(16.0), math.radians(-42.0))
    scene.collection.objects.link(sun_o)

    w_wire = bpy.data.worlds.new("World_V9_TechWire_Studio")
    if getattr(w_wire, "node_tree", None) is None and hasattr(w_wire, "use_nodes"):
        w_wire.use_nodes = True
    wnt = w_wire.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    wbg = wnt.nodes.new("ShaderNodeBackground")
    wbg.inputs["Color"].default_value = (0.018, 0.026, 0.042, 1.0)
    wbg.inputs["Strength"].default_value = 1.0
    wnt.links.new(wbg.outputs["Background"], wout.inputs["Surface"])
    scene.world = w_wire

    mat_solid, mat_leaf = _build_v9_tech_wireframe_materials()
    mat_hide = _build_invisible_transparent_material()
    n_sol, n_lf, n_hd = _swap_scene_materials_for_tech_pass(mat_solid, mat_leaf, mat_hide)
    for vl in scene.view_layers:
        vl.material_override = None
        vl.use_pass_mist = False

    cam = _find_fpv_camera()
    if cam is None:
        raise RuntimeError("Cam_FPV_Singapore_Show not found in .blend!")
    scene.camera = cam

    scene.cycles.samples = int(samples)
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = 42
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 16

    scene.render.fps = int(fps)
    if int(fps) != 24:
        scene.render.frame_map_old = 24
        scene.render.frame_map_new = int(fps)
    else:
        scene.render.frame_map_old = 100
        scene.render.frame_map_new = 100
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.12
    scene.render.use_compositing = False
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    print(
        f"[render_colab] V9 Tech Wireframe Pass ready ({w}x{h} @ {samples} spp, 1 bounce, transp=16, "
        f"hidden_vfx={hidden_vfx}, swapped solid={n_sol} leaf={n_lf} mist_hidden={n_hd}, unmuted={unmuted})"
    )
    return unmuted


def setup_v9_nort_base_pass_colab(scene, w: int, h: int, samples: int = 6, fps: int = 24) -> int:
    """V9 Authentic Un-Raytraced Base-Shaded Viewport Pass (`NO-RT BASE` / `不打光追`):
    Preserves ALL 1,035 Google 3D Tile photogrammetry textures, MBS / CBD / Supertree / Merlion /
    328-spectator base colors, turquoise Infinity Pool & 9 matte `SINGAPORE` monoliths while
    stripping EVERY ray-traced phenomenon (0 cast shadows, 0 GI bounces, 0 reflections, 0 neon/pyro,
    0 sunset sky, 0 mist/glare) so wiping No-RT -> Cycles OptiX RT explodes with RT realism!"""
    _ensure_prototype_collections_hidden()
    unmuted = _unmute_camera_and_wordmark_actions_only_sg()

    # Keep daylight base albedo across all Singapore_Lighting_Control nodes (Night=0.05, Show=0.00!)
    for ng in bpy.data.node_groups:
        if ng.bl_idname == "ShaderNodeTree" and ng.name.startswith("Singapore_Lighting_Control"):
            v_nf = ng.nodes.get("Night_Factor")
            if v_nf is not None and len(v_nf.outputs) > 0:
                v_nf.outputs[0].default_value = 0.05
            v_sh = ng.nodes.get("Show_Intensity")
            if v_sh is not None and len(v_sh.outputs) > 0:
                v_sh.outputs[0].default_value = 0.00

    hidden_vfx = 0
    for obj in bpy.data.objects:
        if _is_vfx_helper_for_tech_pass(obj):
            obj.hide_render = True
            hidden_vfx += 1
        elif _is_wordmark_obj(obj):
            obj.hide_viewport = False
    scene.render.film_transparent = False

    # Single SHADOWLESS neutral directional key sun (ZERO cast shadows!)
    sun_d = bpy.data.lights.new("V9_NoRT_Shadowless_KeySun", type="SUN")
    sun_d.energy = 1.8
    sun_d.color = (0.96, 0.98, 1.0)
    sun_d.angle = math.radians(2.0)
    if hasattr(sun_d, "use_shadow"):
        sun_d.use_shadow = False
    sun_o = bpy.data.objects.new("V9_NoRT_Shadowless_KeySun", sun_d)
    sun_o.rotation_euler = (math.radians(48.0), math.radians(12.0), math.radians(-36.0))
    scene.collection.objects.link(sun_o)

    # Flat overcast viewport sky (ZERO golden sunset or night reflections!)
    w_nort = bpy.data.worlds.new("World_V9_NoRT_Viewport")
    if getattr(w_nort, "node_tree", None) is None and hasattr(w_nort, "use_nodes"):
        w_nort.use_nodes = True
    wnt = w_nort.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    wbg = wnt.nodes.new("ShaderNodeBackground")
    wbg.inputs["Color"].default_value = (0.58, 0.64, 0.72, 1.0)
    wbg.inputs["Strength"].default_value = 0.85
    wnt.links.new(wbg.outputs["Background"], wout.inputs["Surface"])
    scene.world = w_nort

    flattened = 0
    for mat in bpy.data.materials:
        nt = getattr(mat, "node_tree", None)
        if nt is None:
            continue
        nm_l = mat.name.lower()

        # Hide volumetric mist / spray halo / wake foam planes cleanly in No-RT too!
        if _is_vfx_mist_or_transparent_material(mat):
            nt.nodes.clear()
            mo = nt.nodes.new("ShaderNodeOutputMaterial")
            tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            tr.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            nt.links.new(tr.outputs["BSDF"], mo.inputs["Surface"])
            flattened += 1
            continue

        # Flat viewport turquoise for MBS SkyPark 150m Infinity Pool (zero mirror reflections!)
        if "infinitypool_water" in nm_l or "pool_ripple" in nm_l:
            nt.nodes.clear()
            mo = nt.nodes.new("ShaderNodeOutputMaterial")
            mb = nt.nodes.new("ShaderNodeBsdfPrincipled")
            mb.inputs["Base Color"].default_value = (0.16, 0.44, 0.56, 1.0)
            mb.inputs["Metallic"].default_value = 0.0
            mb.inputs["Roughness"].default_value = 0.88
            if "Specular IOR Level" in mb.inputs:
                mb.inputs["Specular IOR Level"].default_value = 0.05
            nt.links.new(mb.outputs["BSDF"], mo.inputs["Surface"])
            flattened += 1
            continue

        # Flat matte viewport blue-grey for Marina Bay, Dragonfly Lake, Lotus Pond & Merlion Basin water
        if any(k in nm_l for k in ("marinabay_water", "dragonfly_water", "lotus_pond_water", "basinwater")):
            nt.nodes.clear()
            mo = nt.nodes.new("ShaderNodeOutputMaterial")
            mb = nt.nodes.new("ShaderNodeBsdfPrincipled")
            mb.inputs["Base Color"].default_value = (0.13, 0.21, 0.29, 1.0)
            mb.inputs["Metallic"].default_value = 0.0
            mb.inputs["Roughness"].default_value = 0.90
            if "Specular IOR Level" in mb.inputs:
                mb.inputs["Specular IOR Level"].default_value = 0.05
            nt.links.new(mb.outputs["BSDF"], mo.inputs["Surface"])
            flattened += 1
            continue

        # Keep Merlion water-core jet clean light-blue viewport matte (zero glow/refraction noise)
        if "merlion_watercore" in nm_l or "merlion_waterjet" in nm_l:
            nt.nodes.clear()
            mo = nt.nodes.new("ShaderNodeOutputMaterial")
            mb = nt.nodes.new("ShaderNodeBsdfPrincipled")
            mb.inputs["Base Color"].default_value = (0.62, 0.78, 0.88, 1.0)
            mb.inputs["Metallic"].default_value = 0.0
            mb.inputs["Roughness"].default_value = 0.75
            nt.links.new(mb.outputs["BSDF"], mo.inputs["Surface"])
            flattened += 1
            continue

        # Keep SINGAPORE monoliths clean matte architectural ivory/champagne (zero emissive bloom)
        if mat.name.startswith("Mat_SINGAPORE_"):
            for n in nt.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    n.inputs["Metallic"].default_value = 0.0
                    n.inputs["Roughness"].default_value = 0.80
                    if "Coat Weight" in n.inputs:
                        n.inputs["Coat Weight"].default_value = 0.0
                    if "Emission Strength" in n.inputs:
                        for lk in list(n.inputs["Emission Strength"].links):
                            nt.links.remove(lk)
                        n.inputs["Emission Strength"].default_value = 0.0
            flattened += 1
            continue

        # Preserve Google 3D Tiles photogrammetry Base Color cleanly, just zero specular/emission!
        if mat.name.startswith("Mat_Google3D_"):
            for n in nt.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    if "Roughness" in n.inputs:
                        for lk in list(n.inputs["Roughness"].links):
                            nt.links.remove(lk)
                        n.inputs["Roughness"].default_value = 0.88
                    if "Specular IOR Level" in n.inputs:
                        n.inputs["Specular IOR Level"].default_value = 0.05
                    if "Emission Strength" in n.inputs:
                        for lk in list(n.inputs["Emission Strength"].links):
                            nt.links.remove(lk)
                        n.inputs["Emission Strength"].default_value = 0.0
            flattened += 1
            continue

        # Flatten dark mirror glass & metallic curtain walls to recognizable matte slate-blue viewport albedo
        is_glass = any(k in nm_l for k in ("glass", "curtain", "window", "biodome", "shoppes"))
        for n in list(nt.nodes):
            if n.type == "BSDF_PRINCIPLED":
                for inp_name, val in (
                    ("Metallic", 0.0),
                    ("Roughness", 0.86),
                    ("Specular IOR Level", 0.06),
                    ("Coat Weight", 0.0),
                    ("Transmission Weight", 0.0),
                    ("Emission Strength", 0.0),
                ):
                    if inp_name in n.inputs:
                        for lk in list(n.inputs[inp_name].links):
                            nt.links.remove(lk)
                        n.inputs[inp_name].default_value = val
                if is_glass and "Base Color" in n.inputs and not n.inputs["Base Color"].is_linked:
                    c = n.inputs["Base Color"].default_value
                    lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
                    if lum < 0.14:
                        n.inputs["Base Color"].default_value = (0.16, 0.26, 0.36, 1.0)
                elif is_glass and "Base Color" in n.inputs and n.inputs["Base Color"].is_linked:
                    src_c = n.inputs["Base Color"].links[0].from_socket
                    for lk in list(n.inputs["Base Color"].links):
                        nt.links.remove(lk)
                    mx = nt.nodes.new("ShaderNodeMix")
                    mx.data_type = "RGBA"
                    mx.inputs["Factor"].default_value = 0.42
                    mx.inputs[7].default_value = (0.17, 0.27, 0.38, 1.0)
                    nt.links.new(src_c, mx.inputs[6])
                    nt.links.new(mx.outputs[2], n.inputs["Base Color"])
                flattened += 1
            elif n.type == "EMISSION":
                if "Strength" in n.inputs:
                    for lk in list(n.inputs["Strength"].links):
                        nt.links.remove(lk)
                    n.inputs["Strength"].default_value = 0.0
            elif n.type == "BSDF_GLASS":
                out_lks = list(n.outputs["BSDF"].links)
                if out_lks:
                    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
                    diff.inputs["Color"].default_value = (0.18, 0.29, 0.40, 1.0)
                    for lk in out_lks:
                        to_sock = lk.to_socket
                        nt.links.remove(lk)
                        nt.links.new(diff.outputs["BSDF"], to_sock)

    for vl in scene.view_layers:
        vl.material_override = None
        vl.use_pass_mist = False

    cam = _find_fpv_camera()
    if cam is None:
        raise RuntimeError("Cam_FPV_Singapore_Show not found in .blend!")
    scene.camera = cam

    # Zero RT bounces (0 diffuse, 0 glossy, 0 transmission, 0 volume) + transp=16 for hidden mist planes!
    scene.cycles.samples = int(samples)
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = 42
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 16

    scene.render.fps = int(fps)
    if int(fps) != 24:
        scene.render.frame_map_old = 24
        scene.render.frame_map_new = int(fps)
    else:
        scene.render.frame_map_old = 100
        scene.render.frame_map_new = 100
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.14
    scene.render.use_compositing = False
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.15
    print(
        f"[render_colab] V9 No-RT Base Pass ready ({w}x{h} @ {samples} spp, 0 diff/glossy/trans bounces, "
        f"shadowless key sun, hidden_vfx={hidden_vfx}, flattened_mats={flattened}, unmuted={unmuted})"
    )
    return unmuted


def _build_clay_wireframe_override_material_colab():
    mat = bpy.data.materials.get("Mat_VFX_Alabaster_Clay_Wireframe")
    if mat is None:
        mat = bpy.data.materials.new("Mat_VFX_Alabaster_Clay_Wireframe")
    nt = getattr(mat, "node_tree", None)
    if nt is None and hasattr(mat, "use_nodes"):
        mat.use_nodes = True
        nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.35
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    geom = nodes.new("ShaderNodeNewGeometry")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(geom.outputs["Position"], sep.inputs["Vector"])

    land_mask = nodes.new("ShaderNodeMapRange")
    land_mask.clamp = True
    land_mask.inputs["From Min"].default_value = 0.15
    land_mask.inputs["From Max"].default_value = 0.55
    links.new(sep.outputs["Z"], land_mask.inputs["Value"])

    arch_mask = nodes.new("ShaderNodeMapRange")
    arch_mask.clamp = True
    arch_mask.inputs["From Min"].default_value = 3.6
    arch_mask.inputs["From Max"].default_value = 4.6
    links.new(sep.outputs["Z"], arch_mask.inputs["Value"])

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 22.0
    ao_ramp = nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.12
    ao_ramp.color_ramp.elements[0].color = (0.34, 0.37, 0.43, 1.0)
    ao_ramp.color_ramp.elements[1].position = 0.88
    ao_ramp.color_ramp.elements[1].color = (0.93, 0.92, 0.89, 1.0)
    links.new(ao.outputs["AO"], ao_ramp.inputs["Fac"])

    mix_land_arch = nodes.new("ShaderNodeMix")
    mix_land_arch.data_type = "RGBA"
    mix_land_arch.inputs[6].default_value = (0.64, 0.67, 0.71, 1.0)
    links.new(arch_mask.outputs["Result"], mix_land_arch.inputs[0])
    links.new(ao_ramp.outputs["Color"], mix_land_arch.inputs[7])

    wf = nodes.new("ShaderNodeWireframe")
    wf.use_pixel_size = True
    wf.inputs["Size"].default_value = 1.15
    wf_scale = nodes.new("ShaderNodeMapRange")
    wf_scale.clamp = True
    wf_scale.inputs["To Min"].default_value = 0.22
    wf_scale.inputs["To Max"].default_value = 0.88
    links.new(arch_mask.outputs["Result"], wf_scale.inputs["Value"])

    wf_masked = nodes.new("ShaderNodeMath")
    wf_masked.operation = "MULTIPLY"
    links.new(wf.outputs["Fac"], wf_masked.inputs[0])
    links.new(wf_scale.outputs["Result"], wf_masked.inputs[1])

    mix_ink = nodes.new("ShaderNodeMix")
    mix_ink.data_type = "RGBA"
    mix_ink.inputs[7].default_value = (0.045, 0.068, 0.115, 1.0)
    links.new(wf_masked.outputs["Value"], mix_ink.inputs[0])
    links.new(mix_land_arch.outputs[2], mix_ink.inputs[6])

    mix_water = nodes.new("ShaderNodeMix")
    mix_water.data_type = "RGBA"
    mix_water.inputs[6].default_value = (0.40, 0.49, 0.58, 1.0)
    links.new(land_mask.outputs["Result"], mix_water.inputs[0])
    links.new(mix_ink.outputs[2], mix_water.inputs[7])
    links.new(mix_water.outputs[2], bsdf.inputs["Base Color"])

    r_map = nodes.new("ShaderNodeMapRange")
    r_map.clamp = True
    r_map.inputs["To Min"].default_value = 0.22
    r_map.inputs["To Max"].default_value = 0.78
    links.new(land_mask.outputs["Result"], r_map.inputs["Value"])
    links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])
    return mat


def setup_clay_studio_colab(scene, w: int, h: int, clay_samples: int = 10, fps: int = 24):
    _ensure_prototype_collections_hidden()
    _set_fpv_d2n_mute(True, skip_camera=True)
    for obj in bpy.data.objects:
        if obj.type == "LIGHT" or obj.get("_night_only") or "LightTrails" in obj.name or _is_wordmark_obj(obj) or _is_spectacle_show_obj(obj):
            obj.hide_render = True
    scene.render.film_transparent = False

    sun_d = bpy.data.lights.new("Clay_Studio_KeySun", type="SUN")
    sun_d.energy = 3.2
    sun_d.color = (1.0, 0.98, 0.94)
    sun_d.angle = math.radians(4.5)
    sun_o = bpy.data.objects.new("Clay_Studio_KeySun", sun_d)
    sun_o.rotation_euler = (math.radians(46.0), math.radians(16.0), math.radians(-35.0))
    scene.collection.objects.link(sun_o)

    w_clay = bpy.data.worlds.new("World_VFX_Clay_Studio")
    wnt = getattr(w_clay, "node_tree", None)
    if wnt is None and hasattr(w_clay, "use_nodes"):
        w_clay.use_nodes = True
        wnt = w_clay.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    wbg = wnt.nodes.new("ShaderNodeBackground")
    wbg.inputs["Strength"].default_value = 1.15
    wtc = wnt.nodes.new("ShaderNodeTexCoord")
    wsep = wnt.nodes.new("ShaderNodeSeparateXYZ")
    wramp = wnt.nodes.new("ShaderNodeValToRGB")
    wramp.color_ramp.elements[0].position = 0.0
    wramp.color_ramp.elements[0].color = (0.72, 0.77, 0.84, 1.0)
    wramp.color_ramp.elements[1].position = 0.45
    wramp.color_ramp.elements[1].color = (0.90, 0.93, 0.97, 1.0)
    wnt.links.new(wtc.outputs["Generated"], wsep.inputs["Vector"])
    wnt.links.new(wsep.outputs["Z"], wramp.inputs["Fac"])
    wnt.links.new(wramp.outputs["Color"], wbg.inputs["Color"])
    wnt.links.new(wbg.outputs["Background"], wout.inputs["Surface"])
    scene.world = w_clay

    clay_mat = _build_clay_wireframe_override_material_colab()
    for vl in scene.view_layers:
        vl.material_override = clay_mat
        vl.use_pass_mist = False

    cam = _find_fpv_camera()
    if cam is None:
        raise RuntimeError("Cam_FPV_Singapore_Show not found in .blend!")
    scene.camera = cam

    scene.cycles.samples = int(clay_samples)
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = 42
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 1

    scene.render.fps = int(fps)
    if int(fps) != 24:
        scene.render.frame_map_old = 24
        scene.render.frame_map_new = int(fps)
    else:
        scene.render.frame_map_old = 100
        scene.render.frame_map_new = 100
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.14
    scene.render.use_compositing = False
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.15
    print(f"[render_colab] Singapore Clay+Wireframe Studio ready ({w}x{h} @ {clay_samples} spp, 1 bounce, fps={fps})")


def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / max(1e-6, b - a)))
    return t * t * (3.0 - 2.0 * t)


def _compute_wipe_field_colab(frame: float, uu: np.ndarray, vv: np.ndarray, fps: int = 24):
    """5 unidirectional L->R glowing scanner wipes calibrated 1:1 to V4 480-frame (20.00s) FPV."""
    f = float(frame) * (24.0 / max(1.0, float(fps)))
    diag_lr = 0.80 * uu + 0.20 * (1.0 - vv)
    cyan_rgb = np.array([0.14, 0.92, 1.00], dtype=np.float32)
    gold_rgb = np.array([1.00, 0.74, 0.24], dtype=np.float32)
    magenta_gold_rgb = np.array([1.00, 0.36, 0.78], dtype=np.float32)
    gold_cyan_rgb = np.array([0.58, 0.94, 0.86], dtype=np.float32)

    def _edge(sdist, col):
        b_mask = np.clip((sdist + 0.004) / 0.008, 0.0, 1.0)
        core = np.exp(-((sdist / 0.0032) ** 2))
        halo = np.exp(-((sdist / 0.018) ** 2)) * 0.55
        return b_mask, core, halo, col

    if f <= 20:
        return np.zeros_like(uu), np.zeros_like(uu), np.zeros_like(uu), cyan_rgb
    elif f < 42:
        return _edge((-0.08 + 1.16 * _smoothstep(20, 42, f)) - diag_lr, cyan_rgb)
    elif f <= 118:
        return np.ones_like(uu), np.zeros_like(uu), np.zeros_like(uu), gold_rgb
    elif f < 140:
        return _edge(diag_lr - (-0.08 + 1.16 * _smoothstep(118, 140, f)), gold_rgb)
    elif f <= 164:
        return np.zeros_like(uu), np.zeros_like(uu), np.zeros_like(uu), gold_rgb
    elif f < 186:
        return _edge((-0.08 + 1.16 * _smoothstep(164, 186, f)) - diag_lr, magenta_gold_rgb)
    elif f <= 254:
        return np.ones_like(uu), np.zeros_like(uu), np.zeros_like(uu), cyan_rgb
    elif f < 276:
        return _edge(diag_lr - (-0.08 + 1.16 * _smoothstep(254, 276, f)), cyan_rgb)
    elif f <= 308:
        return np.zeros_like(uu), np.zeros_like(uu), np.zeros_like(uu), gold_cyan_rgb
    elif f < 330:
        return _edge((-0.08 + 1.16 * _smoothstep(308, 330, f)) - diag_lr, gold_cyan_rgb)
    return np.ones_like(uu), np.zeros_like(uu), np.zeros_like(uu), gold_cyan_rgb


def _composite_breakdown_frame_colab(fr: int, beauty_p: Path, clay_p: Path, out_p: Path, uu, vv, fps: int):
    def _load(p):
        im = bpy.data.images.load(str(p), check_existing=False)
        iw, ih = im.size[0], im.size[1]
        buf = np.empty(iw * ih * 4, dtype=np.float32)
        im.pixels.foreach_get(buf)
        bpy.data.images.remove(im)
        return buf.reshape((ih, iw, 4))[..., :3]

    beauty = _load(beauty_p)
    clay = _load(clay_p)
    b_mask, core, halo, col_rgb = _compute_wipe_field_colab(fr, uu, vv, fps=fps)
    comp = clay * (1.0 - b_mask[..., None]) + beauty * b_mask[..., None]
    comp = comp + halo[..., None] * col_rgb[None, None, :] + core[..., None] * (0.45 * col_rgb + 0.55)[None, None, :]
    h, w, _ = comp.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(comp, 0.0, 1.0)
    out_im = bpy.data.images.new(name="_tmp_brk", width=w, height=h, alpha=False)
    out_im.colorspace_settings.name = "sRGB"
    out_im.pixels.foreach_set(rgba.ravel())
    out_im.filepath_raw = str(out_p)
    out_im.file_format = "PNG"
    out_im.save()
    bpy.data.images.remove(out_im)


def encode_mp4(
    frames_dir: Path,
    output_mp4: Path,
    fps: int,
    prefix: str = "frame_",
    f_start: int = 1,
    f_end: int = 180,
    w: int = 1920,
    h: int = 1080,
    audio_path: Optional[Path] = None,
):
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    has_audio = audio_path is not None and Path(audio_path).exists()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg, "-y",
            "-framerate", str(fps),
            "-start_number", str(f_start),
            "-i", str(frames_dir / f"{prefix}%04d.png"),
        ]
        if has_audio:
            cmd.extend(["-i", str(audio_path)])
        cmd.extend([
            "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
        ])
        if has_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2", "-shortest"])
        cmd.extend(["-movflags", "+faststart", str(output_mp4)])
        print(f"[render_colab] Encoding MP4 via ffmpeg (audio={has_audio}): {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        print(f"[render_colab] Saved video -> {output_mp4} ({output_mp4.stat().st_size / (1024*1024):.2f} MB)")
        return True

    pngs = sorted(frames_dir.glob(f"{prefix}*.png"))
    if not pngs:
        print(f"[render_colab] WARNING: No {prefix}*.png frames found in {frames_dir}; skipping MP4 encoding.")
        return False

    vse_scene = bpy.data.scenes.new("SG_Colab_VSE_Encode")
    vse_scene.render.resolution_x = w
    vse_scene.render.resolution_y = h
    vse_scene.render.resolution_percentage = 100
    vse_scene.render.fps = int(fps)
    vse_scene.frame_start = f_start
    vse_scene.frame_end = f_end
    vse_scene.render.use_sequencer = True
    vse_scene.render.use_compositing = False
    vse_scene.view_settings.view_transform = "Standard"
    vse_scene.view_settings.look = "None"
    vse_scene.view_settings.exposure = 0.0
    if hasattr(vse_scene.render.image_settings, "media_type"):
        vse_scene.render.image_settings.media_type = "VIDEO"
    else:
        vse_scene.render.image_settings.file_format = "FFMPEG"
    vse_scene.render.image_settings.color_mode = "RGB"
    vse_scene.render.ffmpeg.format = "MPEG4"
    vse_scene.render.ffmpeg.codec = "H264"
    vse_scene.render.ffmpeg.constant_rate_factor = "HIGH"
    vse_scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    vse_scene.render.ffmpeg.gopsize = max(12, int(fps // 2))
    if has_audio:
        vse_scene.render.ffmpeg.audio_codec = "AAC"
        vse_scene.render.ffmpeg.audio_bitrate = 256
        vse_scene.render.ffmpeg.audio_mixrate = 48000
        vse_scene.render.ffmpeg.audio_channels = "STEREO"
        vse_scene.render.ffmpeg.audio_volume = 1.0
    else:
        vse_scene.render.ffmpeg.audio_codec = "NONE"
    vse_scene.render.use_file_extension = False
    vse_scene.render.filepath = str(output_mp4)

    vse_scene.sequence_editor_create()
    se = vse_scene.sequence_editor
    strips_coll = se.strips if hasattr(se, "strips") else se.sequences
    img_strip = strips_coll.new_image(name="Frames", filepath=str(pngs[0]), channel=1, frame_start=f_start)
    for pf in pngs[1:]:
        img_strip.elements.append(pf.name)
    if has_audio:
        snd_strip = strips_coll.new_sound(name="Soundtrack_48k", filepath=str(audio_path), channel=2, frame_start=f_start)
        snd_strip.volume = 1.0

    bpy.context.window.scene = vse_scene
    bpy.ops.render.render(animation=True, scene=vse_scene.name)
    bpy.data.scenes.remove(vse_scene)
    if not output_mp4.exists():
        cands = sorted(output_mp4.parent.glob(f"{output_mp4.stem}*.mp4"))
        if cands:
            cands[-1].rename(output_mp4)
    _relocate_mp4_faststart(output_mp4)
    print(f"[render_colab] Saved video (Blender VSE +faststart, audio={has_audio}) -> {output_mp4} ({output_mp4.stat().st_size / (1024*1024):.2f} MB)")
    return True


def main():
    args = parse_args()
    w, h = parse_resolution(args.res)
    scene = bpy.context.scene
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100

    is_fpv_any = bool(args.fpv or args.fpv_breakdown)
    pass_mode = args.pass_mode.lower().strip()
    eff_fps = args.fps if args.fps is not None else (24 if is_fpv_any else 30)
    native_fpv = int(scene.frame_end) if int(scene.frame_end) >= 480 else FPV_NATIVE_FRAMES
    if args.frame_end is not None:
        eff_end = int(args.frame_end)
    elif is_fpv_any:
        eff_end = int(round(native_fpv * (eff_fps / 24.0)))
    else:
        eff_end = 180
    eff_start = int(args.frame_start)
    custom_frames = None
    if args.frames:
        custom_frames = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
        if not custom_frames:
            raise ValueError("--frames provided but empty!")
    if args.samples is not None:
        eff_samples = int(args.samples)
    elif args.fpv:
        eff_samples = (
            int(args.clay_samples)
            if pass_mode == "clay"
            else (
                int(args.wire_samples)
                if pass_mode == "wireframe"
                else (int(args.nort_samples) if pass_mode == "nort" else 48)
            )
        )
    else:
        eff_samples = 96 if args.animation else 256
    audio_path = Path(args.audio).resolve() if args.audio else None

    adaptive = 0.025 if (args.fpv and w >= 3840) else (0.02 if args.fpv else (0.025 if (args.fpv_breakdown or args.animation) else 0.015))
    configure_cycles_gpu(
        scene, eff_samples, adaptive_threshold=adaptive, min_samples=args.min_samples, fast_aerial=bool(args.fpv)
    )
    ext = configure_output_format(scene, args.format)

    presets = ["blue_hour", "daylight"] if args.preset == "both" else [args.preset]
    if args.cameras.lower() == "all":
        cam_names = [c for c in HERO_CAMERAS if bpy.data.objects.get(c)]
        if not cam_names:
            cam_names = sorted(
                o.name
                for o in bpy.data.objects
                if o.type == "CAMERA" and "Flythrough" not in o.name and "FPV" not in o.name
            )
    else:
        cam_names = [c.strip() for c in args.cameras.split(",") if c.strip()]

    libs = [lib.filepath for lib in bpy.data.libraries]
    unpacked = [img.name for img in bpy.data.images if img.packed_file is None and img.source == "FILE"]
    mode_label = (
        "FPV_CLAY_WIREFRAME_BREAKDOWN"
        if args.fpv_breakdown
        else (f"FPV_{pass_mode.upper()}" if args.fpv else ("FLYTHROUGH_ANIM" if args.animation else "HERO_STILLS"))
    )
    print(f"[render_colab] Blender        : {bpy.app.version_string}")
    print(f"[render_colab] Mode           : {mode_label}")
    print(f"[render_colab] Resolution     : {w}x{h} | Samples: {eff_samples} | Format: {args.format}")
    if is_fpv_any:
        seq_desc = f"probe frames {custom_frames}" if custom_frames else f"frames {eff_start}..{eff_end}"
        print(
            f"[render_colab] FPV Sequence   : {seq_desc} @ {eff_fps} fps | "
            f"audio={audio_path} (exists={bool(audio_path and audio_path.exists())})"
        )
    else:
        print(f"[render_colab] Presets        : {presets}")
        print(f"[render_colab] Cameras        : {cam_names}")
    print(f"[render_colab] Packed Check   : external_libs={len(libs)}, unpacked_images={len(unpacked)}")

    if args.dry_run:
        if libs or unpacked:
            print(f"[render_colab] ERROR: Scene is NOT 100% packed! libs={libs}, unpacked={unpacked}")
            sys.exit(1)
        if args.fpv_breakdown:
            setup_clay_studio_colab(scene, w, h, clay_samples=args.clay_samples, fps=eff_fps)
            yy, xx = np.mgrid[0:16, 0:16]
            uu, vv = (xx / 15.0).astype(np.float32), (yy / 15.0).astype(np.float32)
            for chk_f in (eff_start, int(round(31 * eff_fps / 24.0)), int(round(129 * eff_fps / 24.0)), int(round(265 * eff_fps / 24.0)), int(round(319 * eff_fps / 24.0)), eff_end):
                scene.frame_set(chk_f)
                bm, _, _, _ = _compute_wipe_field_colab(chk_f, uu, vv, fps=eff_fps)
                print(
                    f"[render_colab] Breakdown Probe F{chk_f:04d}: beauty_frac={float(bm.mean()):.2f} | "
                    f"override={scene.view_layers[0].material_override.name} | cam_z={scene.camera.location.z:.1f}m"
                )
            print("[render_colab] FPV BREAKDOWN DRY RUN PASSED — ready for Colab Clay+Wireframe GPU rendering!")
            return
        if args.fpv:
            if pass_mode == "clay":
                n_unmuted = setup_v9_clay_ao_pass_colab(scene, w, h, samples=eff_samples, fps=eff_fps)
            elif pass_mode == "wireframe":
                n_unmuted = setup_v9_wireframe_pass_colab(scene, w, h, samples=eff_samples, fps=eff_fps)
            elif pass_mode == "nort":
                n_unmuted = setup_v9_nort_base_pass_colab(scene, w, h, samples=eff_samples, fps=eff_fps)
            else:
                n_unmuted = activate_fpv_mode_colab(scene, fps=eff_fps)
            ng = bpy.data.node_groups.get("Singapore_Lighting_Control")
            probes = custom_frames if custom_frames else [
                eff_start,
                int(round(46 * eff_fps / 24.0)),
                int(round(84 * eff_fps / 24.0)),
                int(round(165 * eff_fps / 24.0)),
                int(round(250 * eff_fps / 24.0)),
                int(round(304 * eff_fps / 24.0)),
                int(round(445 * eff_fps / 24.0)),
                int(round(525 * eff_fps / 24.0)),
                int(round(550 * eff_fps / 24.0)),
                eff_end,
            ]
            for chk_f in probes:
                scene.frame_set(chk_f)
                nf_v = ng.nodes["Night_Factor"].outputs[0].default_value if ng and "Night_Factor" in ng.nodes else -1.0
                sh_v = ng.nodes["Show_Intensity"].outputs[0].default_value if ng and "Show_Intensity" in ng.nodes else -1.0
                lens_mm = scene.camera.data.lens if scene.camera and scene.camera.type == "CAMERA" else 0.0
                print(
                    f"[render_colab] FPV({pass_mode}) Probe F{chk_f:04d}: NF={nf_v:.2f} Show={sh_v:.2f} | lens={lens_mm:.1f}mm | "
                    f"exp={scene.view_settings.exposure:+.2f} | cam=({scene.camera.location.x:.1f}, {scene.camera.location.y:.1f}, {scene.camera.location.z:.1f}m)"
                )
            print(f"[render_colab] FPV ({pass_mode.upper()}) DRY RUN PASSED (unmuted={n_unmuted}) — ready for GPU rendering!")
            return
        for p in presets:
            apply_scene_preset(scene, p, frame=args.frame)
        if not args.animation and not cam_names:
            print("[render_colab] ERROR: No cameras found in scene.")
            sys.exit(1)
        missing_cams = [c for c in cam_names if bpy.data.objects.get(c) is None]
        if missing_cams:
            print(f"[render_colab] ERROR: Missing requested cameras: {missing_cams}")
            sys.exit(1)
        if args.animation and bpy.data.objects.get("Cam_Flythrough") is None:
            print("[render_colab] ERROR: Cam_Flythrough not found for animation mode.")
            sys.exit(1)
        print("[render_colab] DRY RUN PASSED — ready for production Colab 4K GPU rendering!")
        return

    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.time()

    if args.fpv_breakdown:
        beauty_dir = out_dir / f"fpv_sg_{w}x{h}_{eff_fps}fps_frames"
        clay_dir = out_dir / f"fpv_sg_clay_{w}x{h}_{eff_fps}fps_frames"
        comp_dir = out_dir / f"fpv_sg_breakdown_{w}x{h}_{eff_fps}fps_frames"
        beauty_dir.mkdir(parents=True, exist_ok=True)
        clay_dir.mkdir(parents=True, exist_ok=True)
        comp_dir.mkdir(parents=True, exist_ok=True)
        total = eff_end - eff_start + 1

        missing_beauty = [
            fnum for fnum in range(eff_start, eff_end + 1)
            if not (beauty_dir / f"fpv_{fnum:04d}.png").exists()
            or (beauty_dir / f"fpv_{fnum:04d}.png").stat().st_size <= 10_000
        ]
        if missing_beauty:
            print(f"[render_colab] [Breakdown] Rendering {len(missing_beauty)} missing Beauty frames first...")
            activate_fpv_mode_colab(scene, fps=eff_fps)
            scene.render.image_settings.file_format = "PNG"
            scene.render.image_settings.color_mode = "RGB"
            scene.render.image_settings.color_depth = "8"
            scene.render.image_settings.compression = 15
            for idx, fnum in enumerate(missing_beauty, start=1):
                scene.frame_set(fnum)
                scene.render.filepath = str(beauty_dir / f"fpv_{fnum:04d}.png")
                bpy.ops.render.render(write_still=True)
                if idx == 1 or idx % 20 == 0 or idx == len(missing_beauty):
                    print(f"[render_colab] [Breakdown Beauty] {idx}/{len(missing_beauty)} (F{fnum:04d})", flush=True)

        setup_clay_studio_colab(scene, w, h, clay_samples=args.clay_samples, fps=eff_fps)
        for idx, fnum in enumerate(range(eff_start, eff_end + 1), start=1):
            clay_p = clay_dir / f"clay_{fnum:04d}.png"
            if args.resume and clay_p.exists() and clay_p.stat().st_size > 8_000:
                continue
            scene.frame_set(fnum)
            scene.render.filepath = str(clay_p)
            t0 = time.time()
            bpy.ops.render.render(write_still=True)
            if idx == 1 or idx % 20 == 0 or idx == total:
                print(
                    f"[render_colab] [Breakdown Clay] Frame {fnum}/{eff_end} ({idx}/{total}) | {time.time()-t0:.2f}s/fr",
                    flush=True,
                )

        yy, xx = np.mgrid[0:h, 0:w]
        uu = (xx / float(max(1, w - 1))).astype(np.float32)
        vv = (yy / float(max(1, h - 1))).astype(np.float32)
        for idx, fnum in enumerate(range(eff_start, eff_end + 1), start=1):
            _composite_breakdown_frame_colab(
                fnum,
                beauty_dir / f"fpv_{fnum:04d}.png",
                clay_dir / f"clay_{fnum:04d}.png",
                comp_dir / f"brk_{fnum:04d}.png",
                uu,
                vv,
                fps=eff_fps,
            )
            if idx == 1 or idx % 50 == 0 or idx == total:
                print(f"[render_colab] [Breakdown Comp] Frame {fnum}/{eff_end} ({idx}/{total})", flush=True)

        res_tag = args.res.lower().strip()
        mp4_path = out_dir / f"singapore_fpv_clay_wireframe_breakdown_{res_tag}_{eff_fps}fps.mp4"
        encode_mp4(comp_dir, mp4_path, eff_fps, prefix="brk_", f_start=eff_start, f_end=eff_end, w=w, h=h, audio_path=audio_path)
        print(f"[render_colab] FPV BREAKDOWN ALL DONE in {time.time() - t_total:.1f}s -> {mp4_path}")
    elif args.fpv:
        if pass_mode == "clay":
            setup_v9_clay_ao_pass_colab(scene, w, h, samples=eff_samples, fps=eff_fps)
            sub_dir_name = f"fpv_clay_{w}x{h}_{eff_fps}fps_frames"
            prefix = "clay_"
            min_ok_bytes = 6_000
        elif pass_mode == "wireframe":
            setup_v9_wireframe_pass_colab(scene, w, h, samples=eff_samples, fps=eff_fps)
            sub_dir_name = f"fpv_wire_{w}x{h}_{eff_fps}fps_frames"
            prefix = "wire_"
            min_ok_bytes = 4_000
        elif pass_mode == "nort":
            setup_v9_nort_base_pass_colab(scene, w, h, samples=eff_samples, fps=eff_fps)
            sub_dir_name = f"fpv_nort_{w}x{h}_{eff_fps}fps_frames"
            prefix = "nort_"
            min_ok_bytes = 6_000
        else:
            activate_fpv_mode_colab(scene, fps=eff_fps)
            sub_dir_name = f"fpv_sg_{w}x{h}_{eff_fps}fps_frames"
            prefix = "fpv_"
            min_ok_bytes = 10_000

        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"
        scene.render.image_settings.compression = 15

        frames_dir = out_dir / sub_dir_name
        frames_dir.mkdir(parents=True, exist_ok=True)
        frame_list = custom_frames if custom_frames else list(range(eff_start, eff_end + 1))
        total = len(frame_list)
        rendered = 0
        t_pass = time.time()
        for idx, fnum in enumerate(frame_list, start=1):
            frame_path = frames_dir / f"{prefix}{fnum:04d}.png"
            if args.resume and frame_path.exists() and frame_path.stat().st_size > min_ok_bytes:
                if idx == 1 or idx % 20 == 0 or idx == total or custom_frames:
                    print(f"[render_colab] [FPV-{pass_mode}] Resume skip frame {fnum} ({idx}/{total})", flush=True)
                continue
            scene.frame_set(fnum)
            scene.render.filepath = str(frame_path)
            t0 = time.time()
            bpy.ops.render.render(write_still=True)
            dt = time.time() - t0
            rendered += 1
            elapsed = time.time() - t_pass
            eta = (elapsed / max(1, rendered)) * (total - idx)
            print(
                f"[render_colab] [FPV-{pass_mode}] Frame {fnum:04d} ({idx}/{total}) | {dt:.1f}s/fr | ETA={eta:.0f}s",
                flush=True,
            )
        res_tag = args.res.lower().strip()
        if pass_mode == "beauty" and not custom_frames:
            mp4_path = out_dir / f"singapore_fpv_fireworks_show_{res_tag}_{eff_fps}fps.mp4"
            encode_mp4(frames_dir, mp4_path, eff_fps, prefix=prefix, f_start=eff_start, f_end=eff_end, w=w, h=h, audio_path=audio_path)
            print(f"[render_colab] FPV ALL DONE in {time.time() - t_total:.1f}s -> {mp4_path}")
        else:
            print(f"[render_colab] FPV-{pass_mode.upper()} FRAMES ALL DONE ({total}f) in {time.time() - t_total:.1f}s -> {frames_dir}")
    elif args.animation:
        fly_cam = bpy.data.objects.get("Cam_Flythrough")
        if fly_cam is None:
            raise RuntimeError("Cam_Flythrough not found in scene!")
        scene.camera = fly_cam
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"

        for preset in presets:
            apply_scene_preset(scene, preset, frame=eff_start)
            frames_dir = out_dir / f"flythrough_{preset}_frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            for fnum in range(eff_start, eff_end + 1):
                frame_path = frames_dir / f"frame_{fnum:04d}.png"
                if args.resume and frame_path.exists() and frame_path.stat().st_size > 10_000:
                    continue
                scene.frame_set(fnum)
                scene.render.filepath = str(frame_path)
                t0 = time.time()
                bpy.ops.render.render(write_still=True)
                print(
                    f"[render_colab] [{preset}] Frame {fnum}/{eff_end} done in {time.time() - t0:.1f}s",
                    flush=True,
                )
            mp4_path = out_dir / f"singapore_flythrough_{preset}_{w}x{h}.mp4"
            encode_mp4(frames_dir, mp4_path, eff_fps, prefix="frame_", f_start=eff_start, f_end=eff_end, w=w, h=h)
    else:
        rendered = []
        for preset in presets:
            fr = apply_scene_preset(scene, preset, frame=args.frame)
            for cam_name in cam_names:
                cam_obj = bpy.data.objects.get(cam_name)
                if cam_obj is None or cam_obj.type != "CAMERA":
                    print(f"[render_colab] WARNING: Camera '{cam_name}' not found, skipping.")
                    continue
                scene.camera = cam_obj
                out_file = out_dir / f"{cam_name}_{preset}_F{fr:03d}_{w}x{h}{ext}"
                scene.render.filepath = str(out_file)
                t0 = time.time()
                print(
                    f"\n[render_colab] >>> Rendering {cam_name} | preset={preset} F{fr:03d} | {w}x{h} @ {eff_samples} spp ...",
                    flush=True,
                )
                bpy.ops.render.render(write_still=True)
                elapsed = time.time() - t0
                print(f"[render_colab] <<< Finished {out_file.name} in {elapsed:.1f}s", flush=True)
                rendered.append(str(out_file))

        print(f"\n[render_colab] ALL DONE: {len(rendered)} image(s) rendered in {time.time() - t_total:.1f}s")
        for r in rendered:
            print(f"  - {r}")


if __name__ == "__main__":
    main()
