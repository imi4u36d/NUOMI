# NUOMI — 独立的 FLiTo 图像到 3D 引擎

NUOMI 是一个自包含的图像到 3D 生成引擎：输入一张图片，输出可在 Blender 等建模
软件直接打开的 `.glb` 网格（以及 3D 高斯 `.ply`/`.spz`）。引擎基于 Apple 的
[FLiTo](https://github.com/apple-aiml-research/ml-flito)（FastAPI demo + MLX/Metal），
把它封装成独立、可命令行启动、只监听 `127.0.0.1` 的 HTTP 服务。

- `bin/nuomi`：引擎 CLI。`nuomi serve` 启动图像到 3D HTTP 服务，`nuomi version` 输出版本。
- `server/nuomi_serve.py`：上游 demo 的启动包装：固定监听 `127.0.0.1`，解析模型目录/模型
  参数，并回收启动和请求后的 MPS/MLX 缓存。
- `scripts/setup.sh`：克隆 `apple/ml-flito` 到 `vendor/ml-flito` 并安装 macOS
  `infer` pixi 环境（约 1 分钟，不含模型权重）。
- `scripts/warmup.sh`：可选，验证并预热**已安装**的模型包（不下载模型）。
- `VERSION`：引擎版本（`0.0.1`）。

## 安装

```bash
./scripts/setup.sh        # 克隆上游运行时 + 安装 pixi `infer` 环境（不含模型权重）
# 模型由 MIMI 模型广场下载并安装到模型目录
./scripts/warmup.sh       # 可选：验证并预热已安装的本地模型（缺模型直接报错）
```

**NUOMI 启动时不会自动下载模型。** 主权重、voxel decoder、去背景 ONNX 模型以及
DINOv2/VGG16 辅助权重缺失时，引擎在监听端口前直接报错退出；模型统一由 MIMI 模型
广场/下载系统安装到模型目录。

模型权重不放在代码/运行时目录：默认位于
`~/Library/Application Support/NUOMI/models/<模型 id>/`，可用
`NUOMI_MODELS_DIR` 或 `--models-dir` 指向其他位置。

每个模型是一个平铺目录（与 MIMI 的 flat model layout 一致）：

```text
~/Library/Application Support/NUOMI/models/
└── flito_1step/
    ├── model.json
    ├── flito_1step.ckpt
    ├── lito_new_ft_voxel.ckpt
    ├── rembg/
    │   └── bria-rmbg.onnx          # 去背景 ONNX 模型
    └── torch/
        └── hub/                    # torch.hub 缓存（DINOv2 代码/权重、VGG16 权重）
```

`model.json` 示例：

```json
{
  "schemaVersion": 1,
  "id": "flito_1step",
  "name": "FLiTo 1-Step",
  "checkpoint": "flito_1step.ckpt",
  "voxel_decoder": "lito_new_ft_voxel.ckpt",
  "torch_home": "torch",
  "u2net_home": "rembg"
}
```

`checkpoint` / `voxel_decoder` 为相对模型目录的文件名（或 `none`）；`torch_home` /
`u2net_home` 可选，分别指向模型目录内的 torch hub 缓存（作为 `TORCH_HOME`）和
rembg 模型目录（作为 `U2NET_HOME`）。这样整个模型目录可随模型广场的模型包独立
分发，启动时不访问网络。没有 `model.json` 或未配置这两个字段时，回退到用户缓存
`~/.cache/torch` / `~/.u2net`，但同样要求文件已存在，不会自动下载。旧的
`vendor/ml-flito/artifacts/checkpoints/v1.0/` 在未显式指定 `--models-dir` 时仍作为
兼容回退路径。

去背景默认强制 `--rembg_device cpu`（上游 `auto` 在 Mac 上会探测并可能从 Hugging
Face 下载 gated 的 BRIA PyTorch 模型）；只有显式传入 `--rembg_device auto|mps` 才
会走上游的 Hugging Face 路径。`--enable_pbr_mesh` 仍是上游实验功能，默认关闭，
其额外权重下载不在默认流程内。

加载模型与服务 ready 在 M5 Max 上约需 20 秒（热磁盘缓存；首次冷启动更久）；生成
warmup 默认在服务 ready 后的后台完成（约 15 秒），SDF 网格编译留到第一次网格解码
（约 1 秒额外开销）。引擎起来后每次生成约 10–20 秒（预处理 + 1-step 采样 + 网格
解码）。**引擎独占 MPS/GPU**，生成时不要同时跑重型模型。

## 启动服务

```bash
bin/nuomi serve --port 8500
# 指定独立模型目录 / 模型：
bin/nuomi serve --port 8500 \
  --models-dir "$HOME/Library/Application Support/NUOMI/models" \
  --model flito_1step
# 也可用模型目录或 .ckpt 路径，并转发上游 demo 参数：
bin/nuomi serve --port 8500 --model ./my_model/ --sdf_mesh off
bin/nuomi serve --port 8500 --model /path/flito_1step.ckpt --voxel-decoder none
bin/nuomi --version
```

关键启动参数（环境变量也可设置）：

| 参数 | 环境变量 | 说明 |
| --- | --- | --- |
| `--models-dir DIR` | `NUOMI_MODELS_DIR` | 模型根目录，默认 `~/Library/Application Support/NUOMI/models` |
| `--model NAME\|PATH` | `NUOMI_MODEL` | 模型目录名、模型 id、模型目录或 `.ckpt` 路径；默认 `flito_1step`，若目录内只有一个模型则自动选择 |
| `--checkpoint VALUE` | `NUOMI_CHECKPOINT` | `--model` 的兼容别名 |
| `--voxel-decoder PATH\|none` | `NUOMI_VOXEL_DECODER` | 覆盖 fine-tuned voxel decoder；默认取 `model.json` 或模型目录内文件 |
| `--port PORT` | — | 转发给上游 demo（默认 7860） |
| `--warmup MODE` | `NUOMI_WARMUP` | `background`（默认，ready 后后台做生成 warmup）、`sync`（启动时完成全部 warmup）、`off`（全部跳过）；`NUOMI_SDF_WARMUP` 为兼容别名 |

其余上游 FLiTo demo 参数原样转发，例如 `--sdf_mesh off`、`--enable_pbr_mesh`、
`--rembg_device cpu`、`--dino_backend torch`、`--gs_decoder_backend torch`、
`--img_resolution 518`。未显式指定 `--rembg_device` 时 wrapper 自动补
`--rembg_device cpu`。`--host` 只接受 `127.0.0.1` / `localhost`。

`--sdf-mesh-warmup` 是 `--warmup sync` 的别名，`--no_sdf_mesh_warmup` 是
`--warmup off` 的别名。默认 `background` 模式下 `/health`、`/models` 立即可用，
重型请求在后台生成 warmup 结束前会等待（避免与 warmup 并发争用 GPU）。

给 MIMI 模型广场/下载系统接入时，推荐的启动参数是：

```text
nuomi serve --port {port} --models-dir {models} --model {model}
```

`{models}` 为模型根目录（`<models>/<id>/model.json`），`{model}` 为选中的模型目录或
模型名；MIMI 模型广场下载并解压一个新模型包后只需按此方式启动引擎，无须把权重放进
NUOMI 代码仓库。引擎本身不提供模型下载入口。

服务只监听 `127.0.0.1`。HTTP 接口沿用上游 FLiTo demo：

| 接口 | 作用 |
| --- | --- |
| `GET /health` | 健康检查（模型加载完成后返回 `{"status":"healthy",...}`） |
| `GET /models` | 已加载的模型槽位与默认采样参数（model_id、steps、cfg、inference mode、ODE solver） |
| `POST /preprocess` | 上传图片（multipart `image`），去背景/裁剪后返回 `preprocess_id` |
| `POST /generate-stream` | 由缓存图片生成 3D 高斯与结果，SSE 流到 `complete`（含 `result_id`） |
| `POST /decode-sdf-mesh-stream` | 把 `result_id` 的 token 解码为 SDF 网格，SSE 流到 `complete`（含 `glb_url`） |
| `POST /decode-pbr-mesh-stream` | 可选 PBR 网格（需 `--enable_pbr_mesh`） |
| `GET /assets/{filename}` | 下载生成的 `.ply`/`.spz`/`.glb` 等文件 |

一次图生 3D 的调用顺序：`/preprocess` → `/generate-stream` → 取
`complete.result_id` → `/decode-sdf-mesh-stream` → 取 `complete.glb_url` → 下载
`.glb`。上游 demo 的 Web 测试台仍可单独使用：

```bash
cd vendor/ml-flito
pixi run -e infer python demos/flito/fastapi_flito_demo.py --port 7860
```

## 内存

`server/nuomi_serve.py` 对上游做了两处内存收口：

- 大型无 mask 的 MPS `scaled_dot_product_attention` 沿 query 维分块（默认 1024 行，
  可用 `NUOMI_SDPA_CHUNK_Q` 调整），避免 PyTorch MPS 把 18k×8192 的 attention
  矩阵长期留在 Metal driver 里；
- 关闭 ONNX Runtime 的 CPU memory arena（BRIA RMBG 去背景模型在 518 px 上会把
  arena 撑到约 11–13 GB；关闭后同一路径峰值约 2.8 GB，输出一致）；
- warmup 结束和每个重型请求响应完成后，同步并清空 PyTorch MPS / MLX 缓存。

当前实测 footprint：ready 时约 11 GB，后台生成 warmup 完成后约 18 GB，跑完一次
preprocess → generate → SDF mesh 后约 18–19 GB。不使用时停止引擎即可释放全部常驻
权重。

## 许可

上游 [apple/ml-flito](https://github.com/apple-aiml-research/ml-flito) 的代码、权重与
数据保留各自许可（见其 `LICENSE` / `LICENSE_MODEL` / `LICENSE_DATA`）；本仓库的封装
只负责本机启动与监听地址收敛。
