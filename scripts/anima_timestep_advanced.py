from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import gradio as gr
import torch

from modules import script_callbacks, scripts, shared
from modules.infotext_utils import PasteField


logger = logging.getLogger("anima_timestep_advanced")

EXTENSION_ROOT = Path(scripts.basedir())
PRESET_FILE = EXTENSION_ROOT / "presets.json"

LANGUAGE_OPTION = "anima_timestep_advanced_language"
LANGUAGE_CHOICES = ("zh", "en")

LANG = {
    "zh": {
        "title": "Anima 时间步分布",
        "ui_language": "界面语言",
        "language_saved": "界面语言已保存。",
        "language_save_failed": "界面语言保存失败，请检查控制台日志。",
        "tab_params": "参数",
        "tab_help": "参数说明",
        "enabled": "启用自定义时间步分布",
        "preset": "预设",
        "apply_preset": "应用预设",
        "preset_name": "保存为自定义预设",
        "save": "保存",
        "delete_custom": "删除当前自定义预设",
        "strategy": "分布策略",
        "start_timestep": "起始时间步",
        "end_timestep": "结束时间步",
        "logit_mean": "时间步中心",
        "logit_std": "时间步扩散",
        "sigmoid_scale": "Sigmoid 曲线强度",
        "lock_start": "首步锁定起点",
        "hr_independent": "高分辨率修复使用独立分布",
        "verbose": "输出时间步调试日志",
        "hr_panel": "高分辨率修复独立参数",
        "copy_to_hr": "复制底图参数到高分",
        "hr_strategy": "高分分布策略",
        "hr_start_timestep": "高分起始时间步",
        "hr_end_timestep": "高分结束时间步",
        "hr_logit_mean": "高分时间步中心",
        "hr_logit_std": "高分时间步扩散",
        "hr_sigmoid_scale": "高分 Sigmoid 曲线强度",
        "hr_lock_start": "高分首步锁定起点",
        "status_applied": "已应用：{choice}",
        "status_default": "默认",
        "status_name_required": "请输入预设名称。",
        "status_save_failed": "保存失败，请查看控制台日志。",
        "status_saved": "已保存：{name}",
        "status_delete_custom_only": "只能删除自定义预设。",
        "status_not_found": "没有找到这个自定义预设。",
        "status_delete_failed": "删除失败，请查看控制台日志。",
        "status_deleted": "已删除：{name}",
        "custom_prefix": "自定义：",
        "preset_forge_simple": "内置：Forge Simple 近似",
        "preset_logit_balanced": "内置：Logit Normal 平衡",
        "preset_front_loaded": "内置：前段构图优先",
        "preset_detail_loaded": "内置：后段细节优先",
        "preset_sigmoid_edges": "内置：Sigmoid 双端加密",
        "strategy_uniform": "均匀时间步",
        "strategy_logit_normal": "Logit Normal 密度",
        "strategy_sigmoid": "Sigmoid 曲线",
        "parameter_help": """
### 参数说明

**分布策略**  
决定推理时每一步落在时间轴上的位置。这里的“分布”控制的是采样步密度，不是训练 loss 权重。

**均匀时间步**  
把原始 flow 时间从高噪声到低噪声均匀切分，再经过 Anima 当前 Shift 映射。它接近 Forge 的 Simple 调度，是最保守的基线。

**Logit Normal 密度**  
使用 logit-normal 的确定性分位数来安排时间步。它对应训练参数里的 `logit_normal`，但在推理里不是随机抽样，而是固定生成一条可复现的时间步序列。

**时间步中心**  
对应 `logit_normal` 的均值。数值越大，更多采样点偏向高噪声前段，通常更影响构图、姿态和大形；数值越小，更多采样点偏向低噪声后段，通常更影响细节、纹理和收束。

**时间步扩散**  
对应 `logit_normal` 的标准差。数值越大，时间步覆盖越宽，越靠近完整区间两端；数值越小，时间步越集中在中心附近。

**Sigmoid 曲线强度**  
对应 sigmoid 时间步采样缩放。只在 Sigmoid 曲线策略下生效。数值越大，S 曲线越陡，步数更容易堆到前后两端；数值越小，越接近均匀时间步。

**起始时间步**  
最高噪声端。Anima 常规完整推理建议保持 1.0。调低它会跳过一部分早期构图阶段。

**结束时间步**  
最低噪声端。通常保持 0.0。插件会额外补最后的 0，因此这里控制的是最后一个有效采样点之前的分布范围。

**首步锁定起点**  
开启后，第一步强制等于起始时间步，避免 Logit Normal 第一个分位点低于满噪声导致底图阶段不完整。

**高分辨率修复使用独立分布**  
关闭时高分采样继承底图参数；开启后高分 pass 使用独立的分布策略。高分阶段通常更适合偏向低噪声细节。
""",
    },
    "en": {
        "title": "Anima Timestep Distribution",
        "ui_language": "UI language",
        "language_saved": "UI language saved.",
        "language_save_failed": "Failed to save UI language. Check the console log.",
        "tab_params": "Parameters",
        "tab_help": "Help",
        "enabled": "Enable custom timestep distribution",
        "preset": "Preset",
        "apply_preset": "Apply preset",
        "preset_name": "Save as custom preset",
        "save": "Save",
        "delete_custom": "Delete current custom preset",
        "strategy": "Distribution strategy",
        "start_timestep": "Start timestep",
        "end_timestep": "End timestep",
        "logit_mean": "Timestep center",
        "logit_std": "Timestep spread",
        "sigmoid_scale": "Sigmoid curve strength",
        "lock_start": "Lock first step to start",
        "hr_independent": "Use independent Hires distribution",
        "verbose": "Print timestep debug logs",
        "hr_panel": "Independent Hires parameters",
        "copy_to_hr": "Copy base parameters to Hires",
        "hr_strategy": "Hires distribution strategy",
        "hr_start_timestep": "Hires start timestep",
        "hr_end_timestep": "Hires end timestep",
        "hr_logit_mean": "Hires timestep center",
        "hr_logit_std": "Hires timestep spread",
        "hr_sigmoid_scale": "Hires sigmoid curve strength",
        "hr_lock_start": "Lock Hires first step to start",
        "status_applied": "Applied: {choice}",
        "status_default": "default",
        "status_name_required": "Enter a preset name.",
        "status_save_failed": "Failed to save preset. Check the console log.",
        "status_saved": "Saved: {name}",
        "status_delete_custom_only": "Only custom presets can be deleted.",
        "status_not_found": "Custom preset not found.",
        "status_delete_failed": "Failed to delete preset. Check the console log.",
        "status_deleted": "Deleted: {name}",
        "custom_prefix": "Custom: ",
        "preset_forge_simple": "Built-in: Forge Simple Approximation",
        "preset_logit_balanced": "Built-in: Balanced Logit Normal",
        "preset_front_loaded": "Built-in: Front-loaded Composition",
        "preset_detail_loaded": "Built-in: Detail-focused Tail",
        "preset_sigmoid_edges": "Built-in: Sigmoid Edge Density",
        "strategy_uniform": "Uniform timesteps",
        "strategy_logit_normal": "Logit Normal density",
        "strategy_sigmoid": "Sigmoid curve",
        "parameter_help": """
### Parameter Guide

**Distribution strategy**  
Controls where each inference step lands on the time axis. This distribution changes sampling-step density, not training loss weights.

**Uniform timesteps**  
Splits the raw flow time from high noise to low noise, then applies Anima's current Shift mapping. This is close to Forge's Simple schedule and is the conservative baseline.

**Logit Normal density**  
Uses deterministic logit-normal quantiles to place timesteps. It corresponds to `logit_normal` training settings, but during inference it is not random sampling; it creates a reproducible timestep sequence.

**Timestep center**  
The mean of the logit-normal distribution. Higher values place more steps near the high-noise front, usually affecting composition, pose, and large structure. Lower values place more steps near the low-noise tail, usually affecting texture, detail, and convergence.

**Timestep spread**  
The standard deviation of the logit-normal distribution. Larger values cover a wider range and move closer to both ends; smaller values concentrate steps near the center.

**Sigmoid curve strength**  
The scale of sigmoid timestep sampling. Only used by the Sigmoid curve strategy. Larger values steepen the S-curve and concentrate more steps near both ends; smaller values approach uniform timesteps.

**Start timestep**  
The high-noise end. For normal full Anima inference, keep this at 1.0. Lower values skip part of the early composition phase.

**End timestep**  
The low-noise end. Usually keep this at 0.0. The plugin appends a final zero sigma, so this controls the last effective sampled point before that final zero.

**Lock first step to start**  
Forces the first step to equal the start timestep, preventing Logit Normal quantiles from starting below full noise.

**Use independent Hires distribution**  
When disabled, Hires uses the base distribution. When enabled, the Hires pass uses its own distribution settings. Hires often benefits from a stronger low-noise detail focus.
""",
    },
}

STRATEGY_UNIFORM = "uniform"
STRATEGY_LOGIT_NORMAL = "logit_normal"
STRATEGY_SIGMOID = "sigmoid"
STRATEGIES = [STRATEGY_UNIFORM, STRATEGY_LOGIT_NORMAL, STRATEGY_SIGMOID]
STRATEGY_LABEL_KEYS = {
    STRATEGY_UNIFORM: "strategy_uniform",
    STRATEGY_LOGIT_NORMAL: "strategy_logit_normal",
    STRATEGY_SIGMOID: "strategy_sigmoid",
}
STRATEGY_ALIASES = {
    "均匀时间步": STRATEGY_UNIFORM,
    "Uniform timesteps": STRATEGY_UNIFORM,
    "uniform": STRATEGY_UNIFORM,
    "Logit Normal 密度": STRATEGY_LOGIT_NORMAL,
    "Logit Normal density": STRATEGY_LOGIT_NORMAL,
    "logit_normal": STRATEGY_LOGIT_NORMAL,
    "Sigmoid 曲线": STRATEGY_SIGMOID,
    "Sigmoid curve": STRATEGY_SIGMOID,
    "sigmoid": STRATEGY_SIGMOID,
}

PRESET_FORGE_SIMPLE = "forge_simple"
PRESET_LOGIT_BALANCED = "logit_balanced"
PRESET_FRONT_LOADED = "front_loaded"
PRESET_DETAIL_LOADED = "detail_loaded"
PRESET_SIGMOID_EDGES = "sigmoid_edges"
BUILTIN_PRESET_ORDER = [
    PRESET_FORGE_SIMPLE,
    PRESET_LOGIT_BALANCED,
    PRESET_FRONT_LOADED,
    PRESET_DETAIL_LOADED,
    PRESET_SIGMOID_EDGES,
]
BUILTIN_PRESET_LABEL_KEYS = {
    PRESET_FORGE_SIMPLE: "preset_forge_simple",
    PRESET_LOGIT_BALANCED: "preset_logit_balanced",
    PRESET_FRONT_LOADED: "preset_front_loaded",
    PRESET_DETAIL_LOADED: "preset_detail_loaded",
    PRESET_SIGMOID_EDGES: "preset_sigmoid_edges",
}


def _choice_to_language(language) -> str:
    if language in LANGUAGE_CHOICES:
        return language
    return "zh" if language == "中文" else "en"


def _language() -> str:
    value = getattr(shared.opts, LANGUAGE_OPTION, "zh")
    return value if value in LANGUAGE_CHOICES else "zh"


def _language_choice(language=None) -> str:
    return "中文" if _choice_to_language(language or _language()) == "zh" else "English"


def _t(key: str, language=None) -> str:
    language_code = _choice_to_language(language or _language())
    return LANG.get(language_code, LANG["zh"]).get(key, key)


def _setting_language():
    if LANGUAGE_OPTION in shared.opts.data_labels:
        return
    shared.opts.add_option(
        LANGUAGE_OPTION,
        shared.OptionInfo(
            "zh",
            "Anima Timestep Distribution language / Anima 时间步分布语言",
            gr.Radio,
            {"choices": LANGUAGE_CHOICES},
            section=("anima-timestep-advanced", "Anima Timestep Distribution"),
            category_id="system",
        ),
    )


def _save_ui_language(language, preset_choice, strategy, hr_strategy):
    language_code = _choice_to_language(language)
    try:
        if LANGUAGE_OPTION in shared.opts.data_labels:
            shared.opts.set(LANGUAGE_OPTION, language_code, run_callbacks=False)
        else:
            shared.opts.data[LANGUAGE_OPTION] = language_code
        shared.opts.save(shared.config_filename)
        message_key = "language_saved"
    except Exception:
        logger.exception("Failed to save Anima timestep UI language")
        message_key = "language_save_failed"

    return _language_ui_updates(language_code, preset_choice, strategy, hr_strategy, message_key)


def _strategy_label(strategy, language=None) -> str:
    return _t(STRATEGY_LABEL_KEYS[_coerce_strategy(strategy)], language)


def _strategy_choices(language=None) -> list[str]:
    return [_strategy_label(strategy, language) for strategy in STRATEGIES]


def _builtin_preset_label(preset_id: str, language=None) -> str:
    return _t(BUILTIN_PRESET_LABEL_KEYS[preset_id], language)


def _custom_choice(name: str, language=None) -> str:
    return f"{_t('custom_prefix', language)}{name}"


def _coerce_strategy(value: str) -> str:
    if value in STRATEGIES:
        return value
    return STRATEGY_ALIASES.get(str(value), STRATEGY_UNIFORM)


class ScheduleConfig:
    def __init__(
        self,
        strategy: str = STRATEGY_UNIFORM,
        logit_mean: float = 0.0,
        logit_std: float = 1.6,
        sigmoid_scale: float = 3.0,
        start_timestep: float = 1.0,
        end_timestep: float = 0.0,
        lock_start: bool = True,
    ):
        self.strategy = _coerce_strategy(strategy)
        self.logit_mean = logit_mean
        self.logit_std = logit_std
        self.sigmoid_scale = sigmoid_scale
        self.start_timestep = start_timestep
        self.end_timestep = end_timestep
        self.lock_start = lock_start

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "logit_mean": self.logit_mean,
            "logit_std": self.logit_std,
            "sigmoid_scale": self.sigmoid_scale,
            "start_timestep": self.start_timestep,
            "end_timestep": self.end_timestep,
            "lock_start": self.lock_start,
        }


BUILTIN_PRESETS = {
    PRESET_FORGE_SIMPLE: ScheduleConfig(
        strategy=STRATEGY_UNIFORM,
        logit_mean=0.0,
        logit_std=1.6,
        sigmoid_scale=3.0,
        start_timestep=1.0,
        end_timestep=0.0,
        lock_start=True,
    ),
    PRESET_LOGIT_BALANCED: ScheduleConfig(
        strategy=STRATEGY_LOGIT_NORMAL,
        logit_mean=0.0,
        logit_std=1.6,
        sigmoid_scale=3.0,
        start_timestep=1.0,
        end_timestep=0.0,
        lock_start=True,
    ),
    PRESET_FRONT_LOADED: ScheduleConfig(
        strategy=STRATEGY_LOGIT_NORMAL,
        logit_mean=0.65,
        logit_std=1.35,
        sigmoid_scale=3.0,
        start_timestep=1.0,
        end_timestep=0.0,
        lock_start=True,
    ),
    PRESET_DETAIL_LOADED: ScheduleConfig(
        strategy=STRATEGY_LOGIT_NORMAL,
        logit_mean=-0.65,
        logit_std=1.35,
        sigmoid_scale=3.0,
        start_timestep=1.0,
        end_timestep=0.0,
        lock_start=True,
    ),
    PRESET_SIGMOID_EDGES: ScheduleConfig(
        strategy=STRATEGY_SIGMOID,
        logit_mean=0.0,
        logit_std=1.6,
        sigmoid_scale=6.0,
        start_timestep=1.0,
        end_timestep=0.0,
        lock_start=True,
    ),
}


def _coerce_float(value, default: float, minimum: float | None = None, maximum: float | None = None) -> float:
    try:
        result = float(value)
    except Exception:
        result = default

    if not math.isfinite(result):
        result = default
    if minimum is not None:
        result = max(minimum, result)
    if maximum is not None:
        result = min(maximum, result)
    return result


def _coerce_config(data) -> ScheduleConfig:
    if isinstance(data, ScheduleConfig):
        return data
    if not isinstance(data, dict):
        return ScheduleConfig()

    return ScheduleConfig(
        strategy=_coerce_strategy(str(data.get("strategy", STRATEGY_UNIFORM))),
        logit_mean=_coerce_float(data.get("logit_mean", 0.0), 0.0, -6.0, 6.0),
        logit_std=_coerce_float(data.get("logit_std", 1.6), 1.6, 0.05, 6.0),
        sigmoid_scale=_coerce_float(data.get("sigmoid_scale", 3.0), 3.0, 0.05, 24.0),
        start_timestep=_coerce_float(data.get("start_timestep", 1.0), 1.0, 0.0, 1.0),
        end_timestep=_coerce_float(data.get("end_timestep", 0.0), 0.0, 0.0, 1.0),
        lock_start=bool(data.get("lock_start", True)),
    )


def _load_custom_presets() -> dict[str, ScheduleConfig]:
    try:
        with PRESET_FILE.open("r", encoding="utf8") as file:
            data = json.load(file)
    except FileNotFoundError:
        return {}
    except Exception:
        logger.exception("Failed to load Anima timestep presets")
        return {}

    if not isinstance(data, dict):
        return {}

    presets = {}
    for name, config in data.items():
        if isinstance(name, str) and name.strip():
            presets[name.strip()] = _coerce_config(config)
    return presets


def _save_custom_presets(presets: dict[str, ScheduleConfig]) -> None:
    PRESET_FILE.parent.mkdir(parents=True, exist_ok=True)
    data = {name: config.to_dict() for name, config in sorted(presets.items())}
    with PRESET_FILE.open("w", encoding="utf8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def _preset_choices(language=None) -> list[str]:
    custom = [_custom_choice(name, language) for name in sorted(_load_custom_presets())]
    return [_builtin_preset_label(preset_id, language) for preset_id in BUILTIN_PRESET_ORDER] + custom


def _preset_id_from_choice(choice: str) -> str | None:
    for preset_id in BUILTIN_PRESET_ORDER:
        labels = {_builtin_preset_label(preset_id, "zh"), _builtin_preset_label(preset_id, "en"), preset_id}
        if choice in labels:
            return preset_id
    return None


def _custom_name_from_choice(choice: str) -> str | None:
    if not isinstance(choice, str):
        return None
    for language in LANGUAGE_CHOICES:
        prefix = _t("custom_prefix", language)
        if choice.startswith(prefix):
            return choice[len(prefix) :].strip()
    return None


def _preset_choice_in_language(choice: str, language=None) -> str:
    preset_id = _preset_id_from_choice(choice)
    if preset_id is not None:
        return _builtin_preset_label(preset_id, language)
    name = _custom_name_from_choice(choice)
    if name:
        return _custom_choice(name, language)
    return _builtin_preset_label(BUILTIN_PRESET_ORDER[0], language)


def _preset_config(choice: str) -> ScheduleConfig:
    preset_id = _preset_id_from_choice(choice)
    if preset_id is not None:
        return BUILTIN_PRESETS[preset_id]
    name = _custom_name_from_choice(choice)
    if name:
        return _load_custom_presets().get(name, ScheduleConfig())
    return ScheduleConfig()


def _config_values(config: ScheduleConfig, language=None):
    return (
        _strategy_label(config.strategy, language),
        config.logit_mean,
        config.logit_std,
        config.sigmoid_scale,
        config.start_timestep,
        config.end_timestep,
        config.lock_start,
    )


def _make_config(strategy, logit_mean, logit_std, sigmoid_scale, start_timestep, end_timestep, lock_start) -> ScheduleConfig:
    return _coerce_config(
        {
            "strategy": strategy,
            "logit_mean": logit_mean,
            "logit_std": logit_std,
            "sigmoid_scale": sigmoid_scale,
            "start_timestep": start_timestep,
            "end_timestep": end_timestep,
            "lock_start": lock_start,
        }
    )


def _apply_preset(choice: str, language):
    language_code = _choice_to_language(language)
    config = _preset_config(choice)
    display_choice = _preset_choice_in_language(choice or _t("status_default", language_code), language_code)
    return (*_config_values(config, language_code), _t("status_applied", language_code).format(choice=display_choice))


def _save_preset(name: str, strategy, logit_mean, logit_std, sigmoid_scale, start_timestep, end_timestep, lock_start, language):
    language_code = _choice_to_language(language)
    name = (name or "").strip()
    if not name:
        return gr.update(choices=_preset_choices(language_code)), _t("status_name_required", language_code)

    presets = _load_custom_presets()
    presets[name] = _make_config(strategy, logit_mean, logit_std, sigmoid_scale, start_timestep, end_timestep, lock_start)
    try:
        _save_custom_presets(presets)
    except Exception:
        logger.exception("Failed to save Anima timestep preset")
        return gr.update(choices=_preset_choices(language_code)), _t("status_save_failed", language_code)

    choice = _custom_choice(name, language_code)
    return gr.update(choices=_preset_choices(language_code), value=choice), _t("status_saved", language_code).format(name=name)


def _delete_preset(choice: str, language):
    language_code = _choice_to_language(language)
    name = _custom_name_from_choice(choice)
    if not name:
        return gr.update(choices=_preset_choices(language_code)), _t("status_delete_custom_only", language_code)

    presets = _load_custom_presets()
    if name not in presets:
        return gr.update(choices=_preset_choices(language_code)), _t("status_not_found", language_code)

    presets.pop(name, None)
    try:
        _save_custom_presets(presets)
    except Exception:
        logger.exception("Failed to delete Anima timestep preset")
        return gr.update(choices=_preset_choices(language_code)), _t("status_delete_failed", language_code)

    fallback = _builtin_preset_label(BUILTIN_PRESET_ORDER[0], language_code)
    return gr.update(choices=_preset_choices(language_code), value=fallback), _t("status_deleted", language_code).format(name=name)


def _language_ui_updates(language_code: str, preset_choice, strategy, hr_strategy, message_key: str):
    return (
        gr.update(label=_t("ui_language", language_code), value=_language_choice(language_code)),
        gr.update(label=_t("enabled", language_code)),
        gr.update(label=_t("preset", language_code), choices=_preset_choices(language_code), value=_preset_choice_in_language(preset_choice, language_code)),
        gr.update(value=_t("apply_preset", language_code)),
        gr.update(label=_t("preset_name", language_code)),
        gr.update(value=_t("save", language_code)),
        gr.update(value=_t("delete_custom", language_code)),
        gr.update(label=_t("strategy", language_code), choices=_strategy_choices(language_code), value=_strategy_label(strategy, language_code)),
        gr.update(label=_t("start_timestep", language_code)),
        gr.update(label=_t("end_timestep", language_code)),
        gr.update(label=_t("logit_mean", language_code)),
        gr.update(label=_t("logit_std", language_code)),
        gr.update(label=_t("sigmoid_scale", language_code)),
        gr.update(label=_t("lock_start", language_code)),
        gr.update(label=_t("hr_independent", language_code)),
        gr.update(label=_t("verbose", language_code)),
        gr.update(value=_t("copy_to_hr", language_code)),
        gr.update(label=_t("hr_strategy", language_code), choices=_strategy_choices(language_code), value=_strategy_label(hr_strategy, language_code)),
        gr.update(label=_t("hr_start_timestep", language_code)),
        gr.update(label=_t("hr_end_timestep", language_code)),
        gr.update(label=_t("hr_logit_mean", language_code)),
        gr.update(label=_t("hr_logit_std", language_code)),
        gr.update(label=_t("hr_sigmoid_scale", language_code)),
        gr.update(label=_t("hr_lock_start", language_code)),
        _t("parameter_help", language_code),
        _t(message_key, language_code),
    )


def _flow_shift(t: torch.Tensor, shift: float) -> torch.Tensor:
    shift = _coerce_float(shift, 1.0, 0.0001, 100.0)
    if abs(shift - 1.0) < 1e-8:
        return t
    return shift * t / (1.0 + (shift - 1.0) * t)


def _normal_icdf(probabilities: torch.Tensor) -> torch.Tensor:
    probabilities = probabilities.clamp(1e-6, 1.0 - 1e-6)
    return math.sqrt(2.0) * torch.erfinv(2.0 * probabilities - 1.0)


def _raw_timesteps(steps: int, config: ScheduleConfig) -> torch.Tensor:
    steps = max(1, int(steps))
    start = _coerce_float(config.start_timestep, 1.0, 0.0, 1.0)
    end = _coerce_float(config.end_timestep, 0.0, 0.0, 1.0)
    if end > start:
        start, end = end, start

    if config.strategy == STRATEGY_LOGIT_NORMAL:
        quantiles = torch.linspace(steps, 1, steps, dtype=torch.float32) / (steps + 1)
        z = _normal_icdf(quantiles)
        density = torch.sigmoid(config.logit_mean + config.logit_std * z)
    elif config.strategy == STRATEGY_SIGMOID:
        linear = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)[:-1]
        scale = _coerce_float(config.sigmoid_scale, 3.0, 0.05, 24.0)
        low = torch.sigmoid(torch.tensor(-0.5 * scale, dtype=torch.float32))
        high = torch.sigmoid(torch.tensor(0.5 * scale, dtype=torch.float32))
        if abs(float(high - low)) < 1e-8:
            density = linear
        else:
            density = (torch.sigmoid((linear - 0.5) * scale) - low) / (high - low)
    else:
        density = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)[:-1]

    raw = end + (start - end) * density
    raw = raw.nan_to_num(nan=start, posinf=start, neginf=end).clamp(0.0, 1.0)
    raw = torch.sort(raw, descending=True).values

    if config.lock_start and raw.numel() > 0:
        raw[0] = start

    return raw


def _build_sigmas(steps: int, config: ScheduleConfig, shift: float) -> torch.Tensor:
    raw = _raw_timesteps(steps, config)
    sigmas = _flow_shift(raw, shift).clamp(0.0, 1.0)
    sigmas = torch.sort(sigmas, descending=True).values
    return torch.cat([sigmas, sigmas.new_zeros([1])]).cpu()


def _current_shift(p) -> float:
    try:
        predictor = p.sd_model.forge_objects.unet.model.predictor
        return _coerce_float(getattr(predictor, "shift", None), 1.0, 0.0001, 100.0)
    except Exception:
        return _coerce_float(getattr(p, "distilled_cfg_scale", 3.0), 3.0, 0.0001, 100.0)


def _is_anima_model(p) -> bool:
    try:
        if hasattr(p.sd_model, "text_processing_engine_anima"):
            return True
        repo = getattr(getattr(p.sd_model, "model_config", None), "huggingface_repo", "")
        return "anima" in str(repo).lower()
    except Exception:
        return False


def _summary(config: ScheduleConfig, language=None) -> str:
    if config.strategy == STRATEGY_LOGIT_NORMAL:
        detail = f"center={config.logit_mean:g}, spread={config.logit_std:g}"
    elif config.strategy == STRATEGY_SIGMOID:
        detail = f"curve={config.sigmoid_scale:g}"
    else:
        detail = "linear"
    return f"{_strategy_label(config.strategy, language)} ({detail}, range={config.start_timestep:g}->{config.end_timestep:g}, lock_start={config.lock_start})"


class Script(scripts.Script):
    sorting_priority = 2031

    def title(self):
        return _t("title")

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        language_code = _language()
        default_choice = _builtin_preset_label(BUILTIN_PRESET_ORDER[0], language_code)

        with gr.Accordion(_t("title", language_code), open=False, elem_id=self.elem_id("accordion")):
            language = gr.Radio(
                choices=["English", "中文"],
                value=_language_choice(language_code),
                label=_t("ui_language", language_code),
                elem_id=self.elem_id("language"),
            )
            enabled = gr.Checkbox(label=_t("enabled", language_code), value=False, elem_id=self.elem_id("enabled"))

            with gr.Tabs(elem_id=self.elem_id("tabs")):
                with gr.Tab(_t("tab_params", language_code)):
                    with gr.Row():
                        preset = gr.Dropdown(
                            label=_t("preset", language_code),
                            choices=_preset_choices(language_code),
                            value=default_choice,
                            type="value",
                            elem_id=self.elem_id("preset"),
                        )
                        apply_preset = gr.Button(_t("apply_preset", language_code), variant="primary", elem_id=self.elem_id("apply_preset"))

                    with gr.Row():
                        preset_name = gr.Textbox(label=_t("preset_name", language_code), value="", lines=1, elem_id=self.elem_id("preset_name"))
                        save_preset = gr.Button(_t("save", language_code), elem_id=self.elem_id("save_preset"))
                        delete_preset = gr.Button(_t("delete_custom", language_code), variant="stop", elem_id=self.elem_id("delete_preset"))

                    preset_status = gr.Markdown(value="", elem_id=self.elem_id("preset_status"))

                    with gr.Row():
                        strategy = gr.Dropdown(label=_t("strategy", language_code), choices=_strategy_choices(language_code), value=_strategy_label(STRATEGY_UNIFORM, language_code), elem_id=self.elem_id("strategy"))
                        start_timestep = gr.Slider(0.0, 1.0, value=1.0, step=0.001, label=_t("start_timestep", language_code), elem_id=self.elem_id("start_timestep"))
                        end_timestep = gr.Slider(0.0, 1.0, value=0.0, step=0.001, label=_t("end_timestep", language_code), elem_id=self.elem_id("end_timestep"))

                    with gr.Row():
                        logit_mean = gr.Slider(-6.0, 6.0, value=0.0, step=0.01, label=_t("logit_mean", language_code), elem_id=self.elem_id("logit_mean"))
                        logit_std = gr.Slider(0.05, 6.0, value=1.6, step=0.01, label=_t("logit_std", language_code), elem_id=self.elem_id("logit_std"))
                        sigmoid_scale = gr.Slider(0.05, 24.0, value=3.0, step=0.05, label=_t("sigmoid_scale", language_code), elem_id=self.elem_id("sigmoid_scale"))

                    with gr.Row():
                        lock_start = gr.Checkbox(label=_t("lock_start", language_code), value=True, elem_id=self.elem_id("lock_start"))
                        hr_independent = gr.Checkbox(label=_t("hr_independent", language_code), value=False, elem_id=self.elem_id("hr_independent"))
                        verbose = gr.Checkbox(label=_t("verbose", language_code), value=False, elem_id=self.elem_id("verbose"))

                    with gr.Accordion(_t("hr_panel", language_code), open=False, elem_id=self.elem_id("hr_panel")):
                        copy_to_hr = gr.Button(_t("copy_to_hr", language_code), elem_id=self.elem_id("copy_to_hr"))
                        with gr.Row():
                            hr_strategy = gr.Dropdown(label=_t("hr_strategy", language_code), choices=_strategy_choices(language_code), value=_strategy_label(STRATEGY_LOGIT_NORMAL, language_code), elem_id=self.elem_id("hr_strategy"))
                            hr_start_timestep = gr.Slider(0.0, 1.0, value=1.0, step=0.001, label=_t("hr_start_timestep", language_code), elem_id=self.elem_id("hr_start_timestep"))
                            hr_end_timestep = gr.Slider(0.0, 1.0, value=0.0, step=0.001, label=_t("hr_end_timestep", language_code), elem_id=self.elem_id("hr_end_timestep"))

                        with gr.Row():
                            hr_logit_mean = gr.Slider(-6.0, 6.0, value=-0.35, step=0.01, label=_t("hr_logit_mean", language_code), elem_id=self.elem_id("hr_logit_mean"))
                            hr_logit_std = gr.Slider(0.05, 6.0, value=1.35, step=0.01, label=_t("hr_logit_std", language_code), elem_id=self.elem_id("hr_logit_std"))
                            hr_sigmoid_scale = gr.Slider(0.05, 24.0, value=3.0, step=0.05, label=_t("hr_sigmoid_scale", language_code), elem_id=self.elem_id("hr_sigmoid_scale"))

                        hr_lock_start = gr.Checkbox(label=_t("hr_lock_start", language_code), value=True, elem_id=self.elem_id("hr_lock_start"))

                with gr.Tab(_t("tab_help", language_code)):
                    parameter_help = gr.Markdown(_t("parameter_help", language_code), elem_id=self.elem_id("parameter_help"))

        language.change(
            fn=_save_ui_language,
            inputs=[language, preset, strategy, hr_strategy],
            outputs=[
                language,
                enabled,
                preset,
                apply_preset,
                preset_name,
                save_preset,
                delete_preset,
                strategy,
                start_timestep,
                end_timestep,
                logit_mean,
                logit_std,
                sigmoid_scale,
                lock_start,
                hr_independent,
                verbose,
                copy_to_hr,
                hr_strategy,
                hr_start_timestep,
                hr_end_timestep,
                hr_logit_mean,
                hr_logit_std,
                hr_sigmoid_scale,
                hr_lock_start,
                parameter_help,
                preset_status,
            ],
            queue=False,
            show_progress=False,
        )

        apply_preset.click(
            fn=_apply_preset,
            inputs=[preset, language],
            outputs=[strategy, logit_mean, logit_std, sigmoid_scale, start_timestep, end_timestep, lock_start, preset_status],
            queue=False,
        )

        save_preset.click(
            fn=_save_preset,
            inputs=[preset_name, strategy, logit_mean, logit_std, sigmoid_scale, start_timestep, end_timestep, lock_start, language],
            outputs=[preset, preset_status],
            queue=False,
        )

        delete_preset.click(
            fn=_delete_preset,
            inputs=[preset, language],
            outputs=[preset, preset_status],
            queue=False,
        )

        copy_to_hr.click(
            fn=lambda a, b, c, d, e, f, g: (a, b, c, d, e, f, g),
            inputs=[strategy, logit_mean, logit_std, sigmoid_scale, start_timestep, end_timestep, lock_start],
            outputs=[hr_strategy, hr_logit_mean, hr_logit_std, hr_sigmoid_scale, hr_start_timestep, hr_end_timestep, hr_lock_start],
            queue=False,
        )

        for component in (language, preset_name, apply_preset, save_preset, delete_preset, preset_status, copy_to_hr):
            component.do_not_save_to_config = True

        self.infotext_fields = [
            PasteField(enabled, "Anima Timestep Enabled"),
            PasteField(strategy, "Anima Timestep Strategy"),
            PasteField(logit_mean, "Anima Timestep Center"),
            PasteField(logit_std, "Anima Timestep Spread"),
            PasteField(sigmoid_scale, "Anima Timestep Sigmoid Scale"),
            PasteField(start_timestep, "Anima Timestep Start"),
            PasteField(end_timestep, "Anima Timestep End"),
            PasteField(lock_start, "Anima Timestep Lock Start"),
            PasteField(hr_independent, "Anima Hires Timestep Independent"),
            PasteField(hr_strategy, "Anima Hires Timestep Strategy"),
            PasteField(hr_logit_mean, "Anima Hires Timestep Center"),
            PasteField(hr_logit_std, "Anima Hires Timestep Spread"),
            PasteField(hr_sigmoid_scale, "Anima Hires Timestep Sigmoid Scale"),
            PasteField(hr_start_timestep, "Anima Hires Timestep Start"),
            PasteField(hr_end_timestep, "Anima Hires Timestep End"),
            PasteField(hr_lock_start, "Anima Hires Timestep Lock Start"),
        ]
        self.paste_field_names = [field.label for field in self.infotext_fields]

        return [
            enabled,
            preset,
            strategy,
            logit_mean,
            logit_std,
            sigmoid_scale,
            start_timestep,
            end_timestep,
            lock_start,
            hr_independent,
            hr_strategy,
            hr_logit_mean,
            hr_logit_std,
            hr_sigmoid_scale,
            hr_start_timestep,
            hr_end_timestep,
            hr_lock_start,
            verbose,
        ]

    def process_before_every_sampling(
        self,
        p,
        enabled,
        preset,
        strategy,
        logit_mean,
        logit_std,
        sigmoid_scale,
        start_timestep,
        end_timestep,
        lock_start,
        hr_independent,
        hr_strategy,
        hr_logit_mean,
        hr_logit_std,
        hr_sigmoid_scale,
        hr_start_timestep,
        hr_end_timestep,
        hr_lock_start,
        verbose,
        **kwargs,
    ):
        if not enabled:
            return

        language_code = _language()
        if not _is_anima_model(p):
            logger.warning("Anima Timestep Distribution is enabled, but the current model does not look like Anima; skipped.")
            return

        base_config = _make_config(strategy, logit_mean, logit_std, sigmoid_scale, start_timestep, end_timestep, lock_start)
        hires_config = _make_config(hr_strategy, hr_logit_mean, hr_logit_std, hr_sigmoid_scale, hr_start_timestep, hr_end_timestep, hr_lock_start)
        use_hires = bool(getattr(p, "is_hr_pass", False) and hr_independent)
        active_config = hires_config if use_hires else base_config
        shift = _current_shift(p)

        previous_override = getattr(p, "sampler_noise_scheduler_override", None)
        if previous_override is not None and not getattr(previous_override, "_anima_timestep_advanced", False):
            logger.warning("Replacing an existing sampler_noise_scheduler_override with Anima timestep distribution.")

        def schedule_override(steps, _config=active_config, _shift=shift):
            return _build_sigmas(steps, _config, _shift)

        schedule_override._anima_timestep_advanced = True
        p.sampler_noise_scheduler_override = schedule_override

        prefix = "Hires " if getattr(p, "is_hr_pass", False) else ""
        p.extra_generation_params[f"{prefix}Anima Timestep Strategy"] = _strategy_label(active_config.strategy, language_code)
        p.extra_generation_params[f"{prefix}Anima Timestep Center"] = active_config.logit_mean
        p.extra_generation_params[f"{prefix}Anima Timestep Spread"] = active_config.logit_std
        p.extra_generation_params[f"{prefix}Anima Timestep Sigmoid Scale"] = active_config.sigmoid_scale
        p.extra_generation_params[f"{prefix}Anima Timestep Range"] = f"{active_config.start_timestep:g}->{active_config.end_timestep:g}"
        p.extra_generation_params[f"{prefix}Anima Timestep Lock Start"] = active_config.lock_start
        p.extra_generation_params[f"{prefix}Anima Timestep Shift"] = shift

        if verbose:
            try:
                preview = _build_sigmas(min(8, max(1, int(getattr(p, "steps", 1) or 1))), active_config, shift)
                preview_text = ", ".join(f"{float(x):.4f}" for x in preview[: min(8, preview.numel())])
            except Exception:
                preview_text = "unavailable"
            logger.info("Anima timestep distribution active: %s, shift=%s, preview=%s", _summary(active_config, language_code), shift, preview_text)


script_callbacks.on_ui_settings(_setting_language)
