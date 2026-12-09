# singapore-3d-blender

**由 Gemini 4 Neon 蜂群模式在 Blender 5.2 LTS 中从零生成的新加坡滨海湾（Marina Bay）3D 城市场景**

> Open-source 3D scene of Singapore Marina Bay built from scratch in Blender 5.2 LTS (Cycles) using a **Gemini 4 Neon Swarm**, featuring a 24-second Day-to-Night FPV camera rig, Gardens by the Bay, Marina Bay Sands, fireworks & Spectra water-laser show, animated traffic/boats, and headless GPU rendering scripts.

---

## 场景亮点

- **AI 蜂群从零构建**：整座滨海湾（建筑几何、热带植被、灯光、烟花水幕、动态车船与穿越机运镜）由 **Gemini 4 Neon 蜂群模式**在 Blender 中以纯代码从零程序化搭建。
- **核心地标**：滨海湾金沙酒店（Marina Bay Sands 含空中花园无边泳池）、艺术科学博物馆、鱼尾狮公园、滨海湾花园（Supertrees 超级树 + 花穹/云雾林温室 + OCBC 天空步道）、双螺旋桥、滨海艺术中心（大榴莲）、新加坡摩天观景轮与 CBD 天际线。
- **动态城市 & 庆典特效**：多车道动态车流、新加坡河游船（Bumboats）、滨海湾水幕激光秀（Spectra）与夜空烟花秀（`Fireworks_Show`）。
- **24 秒昼夜穿越机（FPV）**：576 帧 @ 24fps 一镜到底，从白天热带晴空飞向蓝调入夜与滨海湾盛大烟花。
- **单文件自包含**：已剥离第三方版权卫星图与 Google 3D Tiles 外围数据，换回 100% 自建 OSM 外围天际线与程序化热带城市地面，开箱即用。

---

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `singapore_marina_bay.blend` | 纯净开源版 3D 场景文件（内置自建外围建筑群、程序化地面、CC0 天空 HDRI） |
| `render_colab.py` | 独立命令行 GPU 渲染脚本，自动适配 Apple Metal / NVIDIA OptiX / CUDA / Google Colab / CPU |
| `restore_assets.py` | 可选本地还原脚本，自动拉取对齐坐标的卫星底图并重连材质，用于本地复现真实卫星地面 |
| `LICENSE` | 开源协议说明（脚本 MIT / 3D 场景模型 CC BY 4.0） |

---

## 快速开始

### 环境要求

- **Blender 5.2 LTS**（推荐搭配 GPU 使用：macOS Apple Silicon Metal、Windows/Linux NVIDIA RTX OptiX/CUDA 或 Google Colab GPU）
- 无需安装任何第三方 Blender 插件或 `pip` 依赖。

### 1. 一键渲染 24 秒昼夜穿越机视频

```bash
# 快速预览（720p，16 采样）
blender --background singapore_marina_bay.blend --python render_colab.py -- \
  --fpv --res 720p --fps 24 --samples 16 --output ./outputs

# 高清出片（1080p，32 采样）
blender --background singapore_marina_bay.blend --python render_colab.py -- \
  --fpv --res 1080p --fps 24 --samples 32 --output ./outputs
```

### 2. 一键渲染预设机位静帧

```bash
blender --background singapore_marina_bay.blend --python render_colab.py -- \
  --preset blue_hour --res 2k --samples 128 --cameras all --output ./outputs
```

### 3. 可选：一键本地还原真实卫星底图

为遵守第三方影像许可，本仓库**不包含**任何商业卫星瓦片或 Google Photorealistic 3D Tiles，默认使用纯程序化城市地面与自建 OSM 外围天际线。如需在本地还原真实卫星底图：

```bash
blender --background singapore_marina_bay.blend --python restore_assets.py
```

脚本会在系统临时目录并发拉取对齐新加坡坐标的 Zoom 15 / Zoom 13 瓦片，自动重投影拼接并打包生成 `singapore_marina_bay_restored.blend`（完成后自动清理临时缓存）。

> 请勿将 `singapore_marina_bay_restored.blend` 重新打包上传或二次分发。

---

## 开源协议与第三方署名

本项目采用双协议发布，**允许个人与商业使用**：

- **代码脚本**（`render_colab.py`、`restore_assets.py`）：[MIT License](./LICENSE)
- **3D 场景模型**（`singapore_marina_bay.blend`）：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.zh-hans)（允许商用、修改与二次创作，需保留原作者署名）

### 第三方开源资产署名

- 天空 HDRI（`HDRI_Singapore_BlueHour`、`HDRI_Singapore_Daylight`）：来自 [Poly Haven](https://polyhaven.com/)（CC0 公有领域）。
- 外围城市建筑轮廓数据：Map data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors（ODbL）。
