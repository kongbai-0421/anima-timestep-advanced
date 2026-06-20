# Anima Timestep Advanced

Forge Neo extension for adjusting Anima model timestep distribution during sampling. The UI supports Chinese and English switching directly inside the extension panel.

## Features

- Chinese / English interface switch.
- Built-in timestep distribution presets for Anima sampling.
- Uniform, Logit Normal, and Sigmoid distribution strategies.
- Custom preset save/delete support.
- Optional independent distribution for Hires fix.
- Generation info metadata for enabled strategy and parameters.

## 安装

把本仓库放到 Forge Neo 的 `extensions` 目录：

```text
D:\Ai\sd-webui-forge-neo\extensions\anima-timestep-advanced
```

重启 Forge Neo 后，在文生图/图生图页面展开 `Anima 时间步分布` 面板即可使用。

## 使用

1. 在插件面板顶部选择 `中文` 或 `English`。
2. 勾选 `启用自定义时间步分布`。
3. 选择内置预设，或手动调整分布策略和时间步范围。
4. 需要高分辨率修复单独参数时，开启 `高分辨率修复使用独立分布`。

自定义预设会保存为本地 `presets.json`，该文件默认不会提交到 git。

## Notes

This extension only changes the sampler timestep schedule for Anima-style models in Forge Neo. It does not port ComfyUI nodes or workflows.
