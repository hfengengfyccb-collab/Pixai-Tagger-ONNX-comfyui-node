"""Pixai-Tagger-ONNX — 中文 UI 单节点图像反推提示词插件 (ComfyUI V3)。

特性：
- 内置图片选择 / 上传 / 拖拽预览，同时支持可选外接 IMAGE 连线
- 内置提示词文本输出预览框，同时提供提示词等 7 路连线输出端口
- 自动识别 PixAI Tagger (NCHW RGB [-1, 1]) 与 WD14 (NHWC BGR [0, 255])
"""

from __future__ import annotations

import csv
import ctypes
import fnmatch
import gc
import hashlib
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageOps, ImageSequence
from typing_extensions import override

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, io, ui

LOGGER = logging.getLogger("Pixai-Tagger-ONNX")

WEB_DIRECTORY = "./web"

NO_MODEL_PLACEHOLDER = "<未在 models/onnx 中找到 ONNX 打标模型>"
NO_IMAGE_PLACEHOLDER = "<请上传图片或连接外接图像>"
PREFERRED_DEFAULT_MODEL = "pixai-tagger-v1.0/model_int8.onnx"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CATEGORY_MAP = {
    "0": "general",
    "general": "general",
    "1": "artist",
    "artist": "artist",
    "3": "copyright",
    "copyright": "copyright",
    "4": "character",
    "character": "character",
    "5": "meta",
    "meta": "meta",
    "9": "rating",
    "rating": "rating",
}

RATING_TO_WORD = {
    "rating:g": "general",
    "rating:general": "general",
    "general": "general",
    "rating:s": "sensitive",
    "rating:sensitive": "sensitive",
    "sensitive": "sensitive",
    "rating:q": "questionable",
    "rating:questionable": "questionable",
    "questionable": "questionable",
    "rating:e": "explicit",
    "rating:explicit": "explicit",
    "explicit": "explicit",
}

WORD_TO_DANBOORU_RATING = {
    "general": "rating:g",
    "sensitive": "rating:s",
    "questionable": "rating:q",
    "explicit": "rating:e",
}

# 下划线转空格时保留颜文字原本的下划线
KAOMOJI_TAGS = {
    "0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=", ">_<",
    "3_3", "6_9", ">_o", "@_@", "^_^", "o_o", "u_u", "x_x", "|_|", "||_||",
    ";_;", "q_q", "t_t", "v_v", "-_-", "o_0", "0_o", "o_O", "O_o", "^_~",
    "T_T", "U_U", "X_X",
}
KAOMOJI_PATTERN = re.compile(r"^[^a-zA-Z0-9]+$")

PREPROCESS_CHOICES = [
    "自动识别",
    "PixAI (RGB [-1,1] 黑底填充)",
    "WD14 (BGR [0,255] 白底填充)",
    "ImageNet (RGB归一化 黑底填充)",
    "ZeroOne (RGB [0,1] 黑底填充)",
]

PREPROCESS_ALIASES = {
    "自动识别": "auto",
    "auto": "auto",
    "PixAI (RGB [-1,1] 黑底填充)": "pixai",
    "pixai": "pixai",
    "WD14 (BGR [0,255] 白底填充)": "wd14",
    "wd14": "wd14",
    "ImageNet (RGB归一化 黑底填充)": "imagenet",
    "imagenet": "imagenet",
    "ZeroOne (RGB [0,1] 黑底填充)": "zero_one",
    "zero_one": "zero_one",
}

TAG_ORDER_CHOICES = [
    "按分类与置信度 (推荐)",
    "角色优先",
    "按置信度降序",
    "按词表原序",
]

TAG_ORDER_ALIASES = {
    "按分类与置信度 (推荐)": "category_then_score",
    "category_then_score": "category_then_score",
    "角色优先": "character_first",
    "character_first": "character_first",
    "按置信度降序": "score_descending",
    "score_descending": "score_descending",
    "按词表原序": "csv_order",
    "csv_order": "csv_order",
}

RATING_PROMPT_CHOICES = [
    "不写入",
    "Danbooru格式 (rating:g/s/q/e)",
    "英文词汇 (general/sensitive/questionable/explicit)",
]

RATING_MODE_ALIASES = {
    "不写入": "none",
    "none": "none",
    "Danbooru格式 (rating:g/s/q/e)": "danbooru",
    "danbooru": "danbooru",
    "英文词汇 (general/sensitive/questionable/explicit)": "word",
    "word": "word",
}

DEVICE_CHOICES = ["自动选择", "CPU", "CUDA (GPU)"]

DEVICE_ALIASES = {
    "自动选择": "auto",
    "auto": "auto",
    "CPU": "cpu",
    "cpu": "cpu",
    "CUDA (GPU)": "cuda",
    "cuda": "cuda",
}

if "taggers" not in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path(
        "taggers", os.path.join(folder_paths.models_dir, "taggers")
    )


@dataclass
class TagVocab:
    """标签词表及按分类预索引数组。"""

    names: list[str]
    categories: list[str]
    category_indices: dict[str, np.ndarray]

    @property
    def size(self) -> int:
        return len(self.names)


@dataclass
class CachedTagger:
    """ONNX Runtime 会话与词表内存缓存项。"""

    onnx_path: str
    csv_path: str
    provider_mode: str
    onnx_mtime: float
    csv_mtime: float
    session: ort.InferenceSession
    vocab: TagVocab
    active_provider: str


_SESSION_CACHE: CachedTagger | None = None


def _clear_session_cache() -> None:
    """释放已缓存的 ONNX 会话并回收内存。"""
    global _SESSION_CACHE
    if _SESSION_CACHE is not None:
        _SESSION_CACHE = None
        gc.collect()


def _list_input_images() -> list[str]:
    """列出 ComfyUI input 目录下的可选图片文件。"""
    input_dir = folder_paths.get_input_directory()
    if not os.path.isdir(input_dir):
        return [NO_IMAGE_PLACEHOLDER]
    files = [
        f for f in os.listdir(input_dir)
        if os.path.isfile(os.path.join(input_dir, f))
    ]
    files = folder_paths.filter_files_content_types(files, ["image"])
    return sorted(files) if files else [NO_IMAGE_PLACEHOLDER]


def _find_companion_csv(onnx_path: str) -> str | None:
    """查找与 ONNX 模型配套的标签 CSV 文件。"""
    folder = os.path.dirname(onnx_path)
    stem = os.path.splitext(os.path.basename(onnx_path))[0]

    for candidate_name in (f"{stem}.csv", "selected_tags.csv", "tags.csv"):
        candidate = os.path.join(folder, candidate_name)
        if os.path.isfile(candidate):
            return candidate

    try:
        csv_files = [
            os.path.join(folder, f)
            for f in sorted(os.listdir(folder))
            if f.lower().endswith(".csv") and os.path.isfile(os.path.join(folder, f))
        ]
    except OSError:
        return None

    return csv_files[0] if len(csv_files) == 1 else None


def _get_search_roots() -> list[tuple[str, str]]:
    """返回去重后的模型搜索目录列表。"""
    candidates: list[tuple[str, str]] = []

    if "onnx" in folder_paths.folder_names_and_paths:
        for p in folder_paths.get_folder_paths("onnx"):
            candidates.append(("", p))
    candidates.append(("", os.path.join(folder_paths.models_dir, "onnx")))

    if "taggers" in folder_paths.folder_names_and_paths:
        for p in folder_paths.get_folder_paths("taggers"):
            candidates.append(("taggers", p))

    if "wd14_tagger" in folder_paths.folder_names_and_paths:
        for p in folder_paths.get_folder_paths("wd14_tagger"):
            candidates.append(("wd14_tagger", p))
    candidates.append(("wd14_tagger", os.path.join(folder_paths.models_dir, "wd14_tagger")))

    wd14_ext_models = os.path.join(
        folder_paths.base_path, "custom_nodes", "ComfyUI-WD14-Tagger", "models"
    )
    candidates.append(("wd14-ext", wd14_ext_models))

    seen_realpaths: set[str] = set()
    roots: list[tuple[str, str]] = []
    for prefix, path in candidates:
        if not os.path.isdir(path):
            continue
        real = os.path.normcase(os.path.realpath(path))
        if real in seen_realpaths:
            continue
        seen_realpaths.add(real)
        roots.append((prefix, path))
    return roots


def discover_tagger_models() -> tuple[list[str], dict[str, tuple[str, str]]]:
    """扫描 ComfyUI 模型目录中带配套 CSV 的 ONNX 打标模型。"""
    mapping: dict[str, tuple[str, str]] = {}

    for prefix, root in _get_search_roots():
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for fname in sorted(filenames):
                if not fname.lower().endswith(".onnx"):
                    continue
                onnx_path = os.path.join(dirpath, fname)
                try:
                    if os.path.getsize(onnx_path) == 0:
                        continue
                except OSError:
                    continue

                csv_path = _find_companion_csv(onnx_path)
                if csv_path is None:
                    continue

                rel = os.path.relpath(onnx_path, root).replace("\\", "/")
                key = f"[{prefix}] {rel}" if prefix else rel
                if key not in mapping:
                    mapping[key] = (onnx_path, csv_path)

    keys = sorted(mapping.keys(), key=lambda k: (k != PREFERRED_DEFAULT_MODEL, k.lower()))
    if not keys:
        return [NO_MODEL_PLACEHOLDER], {}
    return keys, mapping


def _load_tags_csv(csv_path: str) -> TagVocab:
    """加载 Danbooru / PixAI / WD14 标签 CSV。"""
    names: list[str] = []
    categories: list[str] = []

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        first_line = sample.splitlines()[0].strip().lower() if sample else ""
        has_header = any(tok in first_line for tok in ("name", "tag_id", "category"))

        if has_header:
            reader = csv.DictReader(f)
            fieldnames = {k.strip().lower(): k for k in (reader.fieldnames or [])}
            name_col = fieldnames.get("name") or fieldnames.get("tag")
            cat_col = fieldnames.get("category")
            if name_col is None:
                raise ValueError(f"CSV 缺少 'name' 或 'tag' 列：{csv_path}")

            for row in reader:
                tag_name = (row.get(name_col) or "").strip()
                if not tag_name:
                    continue
                raw_cat = (row.get(cat_col) or "0").strip().lower() if cat_col else "0"
                names.append(tag_name)
                categories.append(CATEGORY_MAP.get(raw_cat, "general"))
        else:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                if len(row) >= 3:
                    tag_name = row[1].strip()
                    raw_cat = row[2].strip().lower()
                elif len(row) == 2:
                    tag_name = row[0].strip()
                    raw_cat = row[1].strip().lower()
                else:
                    tag_name = row[0].strip()
                    raw_cat = "0"
                if not tag_name:
                    continue
                names.append(tag_name)
                categories.append(CATEGORY_MAP.get(raw_cat, "general"))

    if not names:
        raise ValueError(f"CSV 文件中未读取到任何标签：{csv_path}")

    buckets: dict[str, list[int]] = {
        "general": [],
        "character": [],
        "copyright": [],
        "artist": [],
        "meta": [],
        "rating": [],
    }
    for idx, cat in enumerate(categories):
        buckets.setdefault(cat, []).append(idx)

    category_indices = {
        cat: np.array(idxs, dtype=np.int64) for cat, idxs in buckets.items()
    }
    return TagVocab(names=names, categories=categories, category_indices=category_indices)


def _cuda_runtime_ready() -> bool:
    """静默检测 ORT CUDAExecutionProvider 所需的 CUDA 12 / cuDNN 9 依赖是否就绪。"""
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return False
    if os.name != "nt":
        return True
    for dll_name in ("cublasLt64_12.dll", "cudnn64_9.dll"):
        try:
            ctypes.WinDLL(dll_name)
        except OSError:
            return False
    return True


def _select_providers(device_choice: str) -> tuple[list[str], bool]:
    """根据设备选择返回 ORT Provider 列表及是否启用 CPU 线程优化。"""
    mode = DEVICE_ALIASES.get(device_choice, "auto")
    if mode == "cpu":
        return ["CPUExecutionProvider"], True

    cuda_ok = _cuda_runtime_ready()
    if mode == "cuda":
        if not cuda_ok:
            LOGGER.warning(
                "[Pixai-Tagger-ONNX] CUDAExecutionProvider 需要 CUDA 12 与 cuDNN 9 运行库，"
                "当前环境未满足，已自动回退至 CPUExecutionProvider。"
            )
            return ["CPUExecutionProvider"], True
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], False

    if cuda_ok:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], False
    return ["CPUExecutionProvider"], True


def _get_session_and_vocab(
    onnx_path: str,
    csv_path: str,
    device_choice: str,
    keep_model_loaded: bool,
) -> tuple[ort.InferenceSession, TagVocab, str]:
    """加载或复用已缓存的 ONNX Runtime 会话与词表。"""
    global _SESSION_CACHE

    onnx_mtime = os.path.getmtime(onnx_path)
    csv_mtime = os.path.getmtime(csv_path)
    provider_key = DEVICE_ALIASES.get(device_choice, "auto")

    if (
        _SESSION_CACHE is not None
        and _SESSION_CACHE.onnx_path == onnx_path
        and _SESSION_CACHE.csv_path == csv_path
        and _SESSION_CACHE.provider_mode == provider_key
        and _SESSION_CACHE.onnx_mtime == onnx_mtime
        and _SESSION_CACHE.csv_mtime == csv_mtime
    ):
        return (
            _SESSION_CACHE.session,
            _SESSION_CACHE.vocab,
            _SESSION_CACHE.active_provider,
        )

    _clear_session_cache()

    providers, tune_cpu = _select_providers(device_choice)
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if tune_cpu:
        cpu_count = os.cpu_count() or 4
        sess_options.intra_op_num_threads = min(16, max(4, cpu_count // 2))

    vocab = _load_tags_csv(csv_path)
    session = ort.InferenceSession(onnx_path, sess_options=sess_options, providers=providers)
    active_providers = session.get_providers()
    active_provider = active_providers[0] if active_providers else "CPUExecutionProvider"

    output_shape = session.get_outputs()[0].shape
    if len(output_shape) >= 2 and isinstance(output_shape[-1], int):
        if output_shape[-1] != vocab.size:
            raise ValueError(
                f"标签数量不匹配：ONNX 模型输出 {output_shape[-1]} 维，"
                f"但 CSV '{os.path.basename(csv_path)}' 包含 {vocab.size} 行。"
            )

    if keep_model_loaded:
        _SESSION_CACHE = CachedTagger(
            onnx_path=onnx_path,
            csv_path=csv_path,
            provider_mode=provider_key,
            onnx_mtime=onnx_mtime,
            csv_mtime=csv_mtime,
            session=session,
            vocab=vocab,
            active_provider=active_provider,
        )

    return session, vocab, active_provider


def _inspect_input_layout(
    session: ort.InferenceSession,
    vocab: TagVocab,
    onnx_path: str,
    preprocess_mode: str,
) -> dict[str, Any]:
    """解析模型输入张量维度、数据类型与归一化方式。"""
    input_meta = session.get_inputs()[0]
    shape = input_meta.shape
    is_nhwc = len(shape) == 4 and shape[3] == 3

    if is_nhwc:
        target_h = int(shape[1]) if isinstance(shape[1], int) else 448
        target_w = int(shape[2]) if isinstance(shape[2], int) else target_h
    else:
        target_h = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 1008
        target_w = int(shape[3]) if len(shape) == 4 and isinstance(shape[3], int) else target_h

    input_dtype = np.float16 if "float16" in (input_meta.type or "").lower() else np.float32

    resolved = PREPROCESS_ALIASES.get(preprocess_mode)
    if resolved is None:
        lower = preprocess_mode.lower()
        if "pixai" in lower:
            resolved = "pixai"
        elif "wd14" in lower:
            resolved = "wd14"
        elif "imagenet" in lower:
            resolved = "imagenet"
        elif "zero" in lower:
            resolved = "zero_one"
        else:
            resolved = "auto"

    if resolved == "auto":
        if is_nhwc:
            norm_mode = "wd14"
        else:
            has_rich_cats = any(
                len(vocab.category_indices.get(c, ())) > 0
                for c in ("artist", "copyright", "meta")
            )
            if "pixai" in onnx_path.lower() or target_h == 1008 or has_rich_cats:
                norm_mode = "pixai"
            else:
                norm_mode = "imagenet"
    else:
        norm_mode = resolved

    return {
        "input_name": input_meta.name,
        "output_name": session.get_outputs()[0].name,
        "is_nhwc": is_nhwc,
        "target_h": target_h,
        "target_w": target_w,
        "input_dtype": input_dtype,
        "norm_mode": norm_mode,
    }


def _load_builtin_image_batch(image_name: str) -> tuple[np.ndarray, list[dict[str, str]]]:
    """从节点内置选择的 input 图片路径读取图像数组及 UI 预览信息。"""
    if not image_name or image_name == NO_IMAGE_PLACEHOLDER:
        raise FileNotFoundError("请先在节点中选择/上传图片，或连接外接图像输入。")

    image_path = folder_paths.get_annotated_filepath(image_name)
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"找不到输入图片：{image_path}")

    frames: list[np.ndarray] = []
    base_w, base_h = None, None
    with Image.open(image_path) as img:
        for frame in ImageSequence.Iterator(img):
            frame = ImageOps.exif_transpose(frame)
            if frame.mode in ("RGBA", "LA") or "transparency" in frame.info:
                conv = frame.convert("RGBA")
            else:
                conv = frame.convert("RGB")
            if base_w is None:
                base_w, base_h = conv.size
            if conv.size != (base_w, base_h):
                continue
            frames.append(np.asarray(conv, dtype=np.float32) / 255.0)
            if img.format != "GIF" and getattr(img, "n_frames", 1) <= 1:
                break

    if not frames:
        raise ValueError(f"无法从图片文件解码图像帧：{image_path}")

    batch = np.stack(frames, axis=0)

    clean_name, base_dir = folder_paths.annotated_filepath(image_name)
    folder_type = "input"
    if base_dir == folder_paths.get_output_directory():
        folder_type = "output"
    elif base_dir == folder_paths.get_temp_directory():
        folder_type = "temp"
    rel_clean = clean_name.replace("\\", "/")
    subfolder, _, filename = rel_clean.rpartition("/")
    ui_images = [{"filename": filename, "subfolder": subfolder, "type": folder_type}]
    return batch, ui_images


def _preprocess_image(image_hwc: np.ndarray, layout: dict[str, Any]) -> np.ndarray:
    """将单张 float32 [H, W, C] 图像预处理为 ONNX 输入张量。"""
    norm_mode: str = layout["norm_mode"]
    target_h: int = layout["target_h"]
    target_w: int = layout["target_w"]
    is_nhwc: bool = layout["is_nhwc"]
    input_dtype = layout["input_dtype"]

    pad_rgb = (255, 255, 255) if norm_mode == "wd14" else (0, 0, 0)

    img_f = np.clip(image_hwc, 0.0, 1.0)
    if img_f.ndim == 2:
        img_f = np.repeat(img_f[:, :, None], 3, axis=2)
    elif img_f.shape[2] == 1:
        img_f = np.repeat(img_f, 3, axis=2)
    elif img_f.shape[2] == 4:
        alpha = img_f[:, :, 3:4]
        bg = np.array(pad_rgb, dtype=np.float32) / 255.0
        img_f = img_f[:, :, :3] * alpha + bg * (1.0 - alpha)
    elif img_f.shape[2] > 4:
        img_f = img_f[:, :, :3]

    img_u8 = (img_f * 255.0 + 0.5).astype(np.uint8)
    pil_img = Image.fromarray(img_u8, mode="RGB")

    scale = min(target_w / pil_img.width, target_h / pil_img.height)
    new_w = max(1, round(pil_img.width * scale))
    new_h = max(1, round(pil_img.height * scale))
    resampling = Image.Resampling.LANCZOS if norm_mode == "wd14" else Image.Resampling.BICUBIC

    if (new_w, new_h) != pil_img.size:
        pil_img = pil_img.resize((new_w, new_h), resampling)

    canvas = Image.new("RGB", (target_w, target_h), pad_rgb)
    canvas.paste(pil_img, ((target_w - new_w) // 2, (target_h - new_h) // 2))

    arr = np.asarray(canvas, dtype=np.float32)
    if norm_mode == "wd14":
        arr = arr[:, :, ::-1]
    elif norm_mode == "pixai":
        arr = (arr / 255.0 - 0.5) / 0.5
    elif norm_mode == "imagenet":
        arr = (arr / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    else:
        arr = arr / 255.0

    if not is_nhwc:
        arr = arr.transpose(2, 0, 1)

    return np.ascontiguousarray(arr[None, ...], dtype=input_dtype)


def _normalize_match_key(tag: str) -> str:
    """标准化标签用于去重与排除匹配。"""
    cleaned = tag.strip().lower().replace("\\(", "(").replace("\\)", ")")
    return cleaned.replace("_", " ")


def _split_user_tag_list(raw_text: str) -> list[str]:
    """拆分用户输入的逗号分隔标签（同时支持英文逗号和中文逗号）。"""
    if not raw_text or not raw_text.strip():
        return []
    normalized = raw_text.replace("，", ",").replace("\r\n", ",").replace("\n", ",")
    return [part.strip() for part in normalized.split(",") if part.strip()]


def _parse_exclude_patterns(raw_exclude: str) -> tuple[set[str], list[str]]:
    """解析排除标签规则（精确匹配 + 通配符）。"""
    exact: set[str] = set()
    globs: list[str] = []
    for item in _split_user_tag_list(raw_exclude):
        key = _normalize_match_key(item)
        if any(ch in key for ch in ("*", "?", "[")):
            globs.append(key)
        else:
            exact.add(key)
    return exact, globs


def _is_excluded(raw_tag: str, exact: set[str], globs: list[str]) -> bool:
    """判断标签是否命中排除规则。"""
    if not exact and not globs:
        return False
    key = _normalize_match_key(raw_tag)
    if key in exact:
        return True
    raw_lower = raw_tag.strip().lower()
    if raw_lower in exact:
        return True
    return any(fnmatch.fnmatchcase(key, g) or fnmatch.fnmatchcase(raw_lower, g) for g in globs)


def _format_rating_value(raw_tag: str, rating_mode_key: str) -> str:
    """在 Danbooru (rating:s) 与英文词汇 (sensitive) 间转换分级标签。"""
    lower = raw_tag.strip().lower()
    if rating_mode_key == "word":
        return RATING_TO_WORD.get(lower, raw_tag)
    if rating_mode_key == "danbooru":
        word = RATING_TO_WORD.get(lower)
        if word is not None:
            return WORD_TO_DANBOORU_RATING.get(word, raw_tag)
    return raw_tag


def _format_single_tag(
    raw_tag: str,
    category: str,
    replace_underscore: bool,
    escape_parentheses: bool,
    rating_mode_key: str,
) -> str:
    """格式化单个输出标签（颜文字保护 + 可选去下划线 + 括号转义）。"""
    tag = _format_rating_value(raw_tag, rating_mode_key) if category == "rating" else raw_tag

    if replace_underscore:
        if tag not in KAOMOJI_TAGS and not KAOMOJI_PATTERN.match(tag):
            tag = tag.replace("_", " ")

    if escape_parentheses:
        tag = re.sub(r"(?<!\\)\(", r"\\(", tag)
        tag = re.sub(r"(?<!\\)\)", r"\\)", tag)

    return tag


def _join_tags(tags: list[str], trailing_comma: bool) -> str:
    """用逗号拼接标签字符串。"""
    if not tags:
        return ""
    joined = ", ".join(tags)
    return f"{joined}, " if trailing_comma else joined


def _extract_category_hits(
    probs: np.ndarray,
    vocab: TagVocab,
    category: str,
    threshold: float,
    exact_excl: set[str],
    glob_excl: list[str],
) -> list[tuple[int, str, str, float]]:
    """按阈值筛选指定分类的高置信度标签。"""
    indices = vocab.category_indices.get(category)
    if indices is None or indices.size == 0:
        return []

    cat_probs = probs[indices]
    hit_positions = np.flatnonzero(cat_probs >= threshold)
    if hit_positions.size == 0:
        return []

    hits: list[tuple[int, str, str, float]] = []
    for pos in hit_positions:
        idx = int(indices[pos])
        name = vocab.names[idx]
        if _is_excluded(name, exact_excl, glob_excl):
            continue
        hits.append((idx, name, category, float(cat_probs[pos])))

    hits.sort(key=lambda item: (-item[3], item[0]))
    return hits


def _select_top_rating(
    probs: np.ndarray, vocab: TagVocab
) -> tuple[int, str, str, float] | None:
    """选取置信度最高的分级标签。"""
    indices = vocab.category_indices.get("rating")
    if indices is None or indices.size == 0:
        return None
    best_pos = int(np.argmax(probs[indices]))
    best_idx = int(indices[best_pos])
    return (best_idx, vocab.names[best_idx], "rating", float(probs[best_idx]))


def _assemble_prompt(
    probs: np.ndarray,
    vocab: TagVocab,
    thresholds: dict[str, float],
    include_flags: dict[str, bool],
    rating_mode_key: str,
    tag_order_key: str,
    max_tags: int,
    replace_underscore: bool,
    escape_parentheses: bool,
    trailing_comma: bool,
    deduplicate: bool,
    prefix_tags: str,
    suffix_tags: str,
    exclude_tags: str,
) -> str:
    """按开关、阈值与格式规则组合最终提示词字符串。"""
    exact_excl, glob_excl = _parse_exclude_patterns(exclude_tags)

    hits_by_cat: dict[str, list[tuple[int, str, str, float]]] = {}
    for cat in ("character", "copyright", "artist", "general", "meta"):
        if include_flags.get(cat, False):
            hits_by_cat[cat] = _extract_category_hits(
                probs, vocab, cat, thresholds[cat], exact_excl, glob_excl
            )
        else:
            hits_by_cat[cat] = []

    selected: list[tuple[int, str, str, float]] = []
    if tag_order_key == "character_first":
        order = ("character", "general", "copyright", "artist", "meta")
    else:
        order = ("character", "copyright", "artist", "general", "meta")

    for cat in order:
        if include_flags.get(cat, False):
            selected.extend(hits_by_cat[cat])

    if rating_mode_key != "none":
        top_rating = _select_top_rating(probs, vocab)
        if top_rating is not None and not _is_excluded(top_rating[1], exact_excl, glob_excl):
            selected.append(top_rating)

    if tag_order_key == "score_descending":
        selected.sort(key=lambda item: (-item[3], item[0]))
    elif tag_order_key == "csv_order":
        selected.sort(key=lambda item: item[0])

    if max_tags > 0:
        selected = selected[:max_tags]

    formatted_detected = [
        _format_single_tag(
            name, cat, replace_underscore, escape_parentheses, rating_mode_key
        )
        for _, name, cat, _ in selected
    ]

    prefix_list = _split_user_tag_list(prefix_tags)
    suffix_list = _split_user_tag_list(suffix_tags)

    combined: list[str] = []
    seen: set[str] = set()
    for tag in prefix_list + formatted_detected + suffix_list:
        if deduplicate:
            key = _normalize_match_key(tag)
            if key in seen:
                continue
            seen.add(key)
        combined.append(tag)

    return _join_tags(combined, trailing_comma)


class PixaiTaggerONNX(io.ComfyNode):
    """Pixai-Tagger-ONNX 图像反推提示词单节点（支持内置传图、内置预览与连线导出）。"""

    @classmethod
    def define_schema(cls) -> io.Schema:
        models, _ = discover_tagger_models()
        default_model = (
            PREFERRED_DEFAULT_MODEL if PREFERRED_DEFAULT_MODEL in models else models[0]
        )
        image_files = _list_input_images()

        return io.Schema(
            node_id="Pixai-Tagger-ONNX",
            display_name="Pixai-Tagger-ONNX",
            category="图像/反推提示词",
            description="集成图片上传预览、ONNX 图像反推（兼容 PixAI / WD14）、中文参数与提示词连线导出的全功能单节点。",
            search_aliases=[
                "Pixai-Tagger-ONNX",
                "pixai",
                "tagger",
                "wd14",
                "反推提示词",
                "提示词反推",
                "图像打标",
            ],
            is_output_node=True,
            inputs=[
                io.Combo.Input(
                    "image",
                    options=image_files,
                    default=image_files[0],
                    display_name="选择/上传图片",
                    upload=io.UploadType.image,
                    tooltip="直接在本节点选择、上传、拖拽或粘贴图片；若连接了外接图像则优先使用外接图像",
                ),
                io.Image.Input(
                    "external_image",
                    display_name="外接图像(可选)",
                    optional=True,
                    tooltip="可选：接入上游节点的图像输出；不连接时使用本节点内置上传的图片",
                ),
                io.Combo.Input(
                    "model",
                    options=models,
                    default=default_model,
                    display_name="打标模型",
                    tooltip="自动扫描 models/onnx、models/taggers 等目录下的 ONNX 模型及配套 CSV",
                ),
                io.Float.Input(
                    "general_threshold",
                    display_name="常规标签阈值",
                    default=0.30,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    round=0.01,
                    tooltip="常规画面/服饰/动作标签的置信度阈值",
                ),
                io.Float.Input(
                    "character_threshold",
                    display_name="角色标签阈值",
                    default=0.45,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    round=0.01,
                    tooltip="角色名称标签的置信度阈值",
                ),
                io.Float.Input(
                    "copyright_threshold",
                    display_name="作品版权阈值",
                    default=0.50,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    round=0.01,
                    tooltip="原作/IP/系列名称的置信度阈值",
                    advanced=True,
                ),
                io.Float.Input(
                    "artist_threshold",
                    display_name="画师风格阈值",
                    default=0.35,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    round=0.01,
                    tooltip="画师/画风标签的置信度阈值",
                    advanced=True,
                ),
                io.Float.Input(
                    "meta_threshold",
                    display_name="元标签阈值",
                    default=0.50,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    round=0.01,
                    tooltip="分辨率/媒介等元信息标签的置信度阈值",
                    advanced=True,
                ),
                io.Boolean.Input(
                    "include_general",
                    display_name="包含常规标签",
                    default=True,
                    label_on="开启",
                    label_off="关闭",
                    advanced=True,
                ),
                io.Boolean.Input(
                    "include_character",
                    display_name="包含角色标签",
                    default=True,
                    label_on="开启",
                    label_off="关闭",
                    advanced=True,
                ),
                io.Boolean.Input(
                    "include_copyright",
                    display_name="包含作品版权",
                    default=True,
                    label_on="开启",
                    label_off="关闭",
                    advanced=True,
                ),
                io.Boolean.Input(
                    "include_artist",
                    display_name="包含画师风格",
                    default=False,
                    label_on="开启",
                    label_off="关闭",
                    advanced=True,
                ),
                io.Boolean.Input(
                    "include_meta",
                    display_name="包含元标签",
                    default=False,
                    label_on="开启",
                    label_off="关闭",
                    advanced=True,
                ),
                io.Combo.Input(
                    "rating_in_prompt",
                    options=RATING_PROMPT_CHOICES,
                    default=RATING_PROMPT_CHOICES[0],
                    display_name="分级写入提示词",
                    advanced=True,
                ),
                io.Combo.Input(
                    "tag_order",
                    options=TAG_ORDER_CHOICES,
                    default=TAG_ORDER_CHOICES[0],
                    display_name="标签排序方式",
                    advanced=True,
                ),
                io.Int.Input(
                    "max_tags",
                    display_name="最大标签数(0不限)",
                    default=0,
                    min=0,
                    max=500,
                    step=1,
                    advanced=True,
                ),
                io.Boolean.Input(
                    "replace_underscore",
                    display_name="下划线转空格",
                    default=False,
                    label_on="开启",
                    label_off="关闭",
                    tooltip="将下划线替换为空格（自动保留 ^_^ 等颜文字）",
                    advanced=True,
                ),
                io.Boolean.Input(
                    "escape_parentheses",
                    display_name="转义括号 ()",
                    default=True,
                    label_on="开启",
                    label_off="关闭",
                    tooltip="转义标签中的圆括号，避免触发 ComfyUI 权重解析",
                    advanced=True,
                ),
                io.Boolean.Input(
                    "trailing_comma",
                    display_name="末尾保留逗号",
                    default=False,
                    label_on="开启",
                    label_off="关闭",
                    advanced=True,
                ),
                io.Boolean.Input(
                    "deduplicate",
                    display_name="自动去重",
                    default=True,
                    label_on="开启",
                    label_off="关闭",
                    advanced=True,
                ),
                io.String.Input(
                    "prefix_tags",
                    display_name="前置提示词",
                    default="",
                    multiline=False,
                    placeholder="例如：masterpiece, best quality",
                    advanced=True,
                ),
                io.String.Input(
                    "suffix_tags",
                    display_name="后置提示词",
                    default="",
                    multiline=False,
                    placeholder="例如：absurdres, highres",
                    advanced=True,
                ),
                io.String.Input(
                    "exclude_tags",
                    display_name="排除标签",
                    default="",
                    multiline=False,
                    placeholder="逗号分隔，支持 * 通配符，如 watermark, *_background",
                    advanced=True,
                ),
                io.Combo.Input(
                    "preprocess_mode",
                    options=PREPROCESS_CHOICES,
                    default=PREPROCESS_CHOICES[0],
                    display_name="图像预处理",
                    advanced=True,
                ),
                io.Combo.Input(
                    "device",
                    options=DEVICE_CHOICES,
                    default=DEVICE_CHOICES[0],
                    display_name="推理设备",
                    advanced=True,
                ),
                io.Boolean.Input(
                    "keep_model_loaded",
                    display_name="保持模型常驻",
                    default=True,
                    label_on="开启",
                    label_off="关闭",
                    advanced=True,
                ),
            ],
            outputs=[
                io.String.Output("prompt", display_name="提示词", is_output_list=True),
            ],
        )

    @classmethod
    def fingerprint_inputs(
        cls,
        image: str = "",
        external_image: torch.Tensor | None = None,
        **kwargs,
    ) -> str:
        if external_image is not None:
            return ""
        if not image or image == NO_IMAGE_PLACEHOLDER:
            return ""
        try:
            image_path = folder_paths.get_annotated_filepath(image)
            if not os.path.isfile(image_path):
                return ""
            m = hashlib.sha256()
            with open(image_path, "rb") as f:
                while chunk := f.read(65536):
                    m.update(chunk)
            return m.hexdigest()
        except Exception:
            return ""

    @classmethod
    def execute(
        cls,
        image: str,
        model: str,
        general_threshold: float,
        character_threshold: float,
        copyright_threshold: float,
        artist_threshold: float,
        meta_threshold: float,
        include_general: bool,
        include_character: bool,
        include_copyright: bool,
        include_artist: bool,
        include_meta: bool,
        rating_in_prompt: str,
        tag_order: str,
        max_tags: int,
        replace_underscore: bool,
        escape_parentheses: bool,
        trailing_comma: bool,
        deduplicate: bool,
        prefix_tags: str,
        suffix_tags: str,
        exclude_tags: str,
        preprocess_mode: str,
        device: str,
        keep_model_loaded: bool,
        external_image: torch.Tensor | None = None,
    ) -> io.NodeOutput:
        if model == NO_MODEL_PLACEHOLDER:
            raise FileNotFoundError(
                "未找到 ONNX 打标模型与配套 CSV，请将模型放入 ComfyUI/models/onnx/<模型名>/ 目录。"
            )

        _, model_map = discover_tagger_models()
        if model in model_map:
            onnx_path, csv_path = model_map[model]
        elif os.path.isfile(model):
            onnx_path = model
            csv_path = _find_companion_csv(onnx_path)
            if csv_path is None:
                raise FileNotFoundError(f"模型同目录缺少配套标签 CSV：{onnx_path}")
        else:
            raise FileNotFoundError(
                f"未找到打标模型 '{model}'，可用模型：{list(model_map.keys())}"
            )

        session, vocab, active_provider = _get_session_and_vocab(
            onnx_path, csv_path, device, keep_model_loaded
        )
        layout = _inspect_input_layout(session, vocab, onnx_path, preprocess_mode)

        if external_image is not None:
            if hasattr(external_image, "detach"):
                batch_np = external_image.detach().cpu().numpy()
            else:
                batch_np = np.asarray(external_image)
            if batch_np.ndim == 3:
                batch_np = batch_np[None, ...]
            preview_ui = ui.PreviewImage(external_image, cls=cls).as_dict()
        else:
            batch_np, ui_images = _load_builtin_image_batch(image)
            preview_ui = {"images": ui_images}

        batch_size = int(batch_np.shape[0])
        if batch_size == 0:
            return io.NodeOutput(
                [""],
                ui={"text": ("",), **preview_ui},
            )

        rating_mode_key = RATING_MODE_ALIASES.get(rating_in_prompt, "none")
        tag_order_key = TAG_ORDER_ALIASES.get(tag_order, "category_then_score")

        thresholds = {
            "general": float(general_threshold),
            "character": float(character_threshold),
            "copyright": float(copyright_threshold),
            "artist": float(artist_threshold),
            "meta": float(meta_threshold),
        }
        include_flags = {
            "general": bool(include_general),
            "character": bool(include_character),
            "copyright": bool(include_copyright),
            "artist": bool(include_artist),
            "meta": bool(include_meta),
        }

        prompts: list[str] = []

        pbar = comfy.utils.ProgressBar(batch_size)
        try:
            for idx in range(batch_size):
                comfy.model_management.throw_exception_if_processing_interrupted()
                tensor_in = _preprocess_image(batch_np[idx], layout)
                raw_out = session.run(
                    [layout["output_name"]], {layout["input_name"]: tensor_in}
                )[0]
                raw_1d = np.asarray(raw_out, dtype=np.float32).reshape(-1)
                if raw_1d.shape[0] != vocab.size:
                    raise ValueError(
                        f"模型输出类别数 ({raw_1d.shape[0]}) 与 CSV 标签数 ({vocab.size}) 不一致。"
                    )

                if np.any(raw_1d < 0.0) or np.any(raw_1d > 1.0):
                    probs = 1.0 / (
                        1.0 + np.exp(-np.clip(raw_1d.astype(np.float64), -60.0, 60.0))
                    )
                else:
                    probs = raw_1d

                p_str = _assemble_prompt(
                    probs=probs,
                    vocab=vocab,
                    thresholds=thresholds,
                    include_flags=include_flags,
                    rating_mode_key=rating_mode_key,
                    tag_order_key=tag_order_key,
                    max_tags=int(max_tags),
                    replace_underscore=bool(replace_underscore),
                    escape_parentheses=bool(escape_parentheses),
                    trailing_comma=bool(trailing_comma),
                    deduplicate=bool(deduplicate),
                    prefix_tags=prefix_tags,
                    suffix_tags=suffix_tags,
                    exclude_tags=exclude_tags,
                )
                prompts.append(p_str)
                pbar.update(1)
        finally:
            if not keep_model_loaded:
                _clear_session_cache()

        if len(prompts) == 1:
            ui_texts = (prompts[0],)
        else:
            ui_texts = tuple(f"[#{i + 1}]\n{p}" for i, p in enumerate(prompts))

        return io.NodeOutput(
            prompts,
            ui={"text": ui_texts, **preview_ui},
        )


class PixaiTaggerExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [PixaiTaggerONNX]


async def comfy_entrypoint() -> PixaiTaggerExtension:
    return PixaiTaggerExtension()
