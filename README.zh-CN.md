# attn-gym-ascend

[English](README.md) · [算子列表](docs/operators.md) · [构建细节](docs/native.md) · [验证结果](docs/validation.md)

这是 [Attention Gym](https://github.com/meta-pytorch/attention-gym) 的独立 **Ascend 950** 设备插件。
应用继续调用 Attention Gym 公共接口，插件通过 `attn_gym.backends` 注册 NPU 实现。
使用这套插件无需安装 TorchTitan。

**0.0.1a1 预览版。** 完整构建在单卡上支持 16 个公共算子，需要给固定版本的 Attention Gym
叠加 10 个本地补丁。单独安装插件不会修改现有的上游包。

| Attention Gym 源码 | NPU 接口数 | 覆盖范围 |
| --- | ---: | --- |
| [上游原版 `240512c5`](https://github.com/meta-pytorch/attention-gym/tree/240512c54ca16a33be20aef43366cf50e45e204e) | 2 | `chunk_gdn`、`chunk_kda` |
| [补丁 01–06](patches/attention-gym-main/) | 7 | 再加门控变换、L2 归一化、因果卷积、Lightning Indexer 和 gather attention |
| [补丁 01–10](docs/upstream.md) | 16 | 7 个训练接口，加上单步解码、分页预填充、只读分页各 3 个接口 |

## 在真机上跑通 16 个算子

请先准备好 Ascend 工具链和兼容驱动。实测构建机为 Linux aarch64，使用 CPython 3.12、venv、Python 开发头文件、
支持 Ascend 950 的 CANN Toolkit **9.2.1**、Git、curl、GNU tar、Make、CMake 和 G++ 11.4。
运行端使用 **Ascend 950DT**、带 `cann_ops_transformer` 的 CANN **9.2.5**、C++20 编译器、
Python 3.12 开发头文件和可写缓存。参考镜像、下载来源和自定义路径见[环境及排错说明](docs/native.md)。

### 1. 在构建机上准备安装包

```bash
git clone --single-branch --branch main https://github.com/JavaZeroo/attn-gym-ascend.git
cd attn-gym-ascend
```

在干净的 Bash 环境中联网构建，工作目录放在仓库外，首次使用时必须为空。
构建过程会执行第三方代码，请先核对[构建输入](docs/native.md)。

```bash
work="$HOME/attn-gym-950"
bash native/build_stack.sh "$work"
```

脚本构建打过补丁的 Gym、插件、GDN 和 KDA 原生扩展，以及本地 C++20 版 Triton-Ascend。
49 个设备对象通过参考哈希校验后，`$work/wheelhouse` 会包含 38 个 wheel 和一份带哈希的安装清单。
发布仓只提供源码，原生构建产物请留在本地使用。

### 2. 在 NPU 运行环境安装

在同一版本的插件仓库根目录打开一个新的 Bash，确保上一步产出的整个 `wheelhouse`
在运行环境中位于 `$HOME/attn-gym-950/wheelhouse`。每次构建使用全新虚拟环境，安装阶段无需联网。

```bash
set -eo pipefail
repo="$(pwd -P)"
work="$HOME/attn-gym-950"
test ! -e "$work/runtime"
python3.12 -m venv "$work/runtime"
source "$work/runtime/bin/activate"
python -I -m pip install --no-index --find-links "$work/wheelhouse" \
  --require-hashes -r "$work/wheelhouse/requirements.txt"
python -I -m pip check
```

### 3. 执行真机验证

继续使用上一步的终端，让进程能看到一张 Ascend 950，并激活运行端 SDK。
自定义路径请将下面的 `source` 命令替换成实际的环境脚本。

```bash
if test -r /usr/local/Ascend/ascend-toolkit/set_env.sh; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
else
  source /usr/local/Ascend/cann/set_env.sh
fi
unset TORCH_DEVICE_BACKEND_AUTOLOAD
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=4
export TORCH_EXTENSIONS_DIR="$work/cache/torch-extensions"
mkdir -p "$TORCH_EXTENSIONS_DIR"
cd "$work"
python "$repo/examples/verify_stack.py" --output "$work/results"
```

全部通过时，最后会输出 `Verified 16 public NPU handlers`。`$work/results/summary.json`
列出每个接口的实际通过数，其余 JSON 文件记录精度和状态检查。覆盖前向、适用的反向、
非空缓存更新、分页读取以及纯滑窗独立空 KV 的梯度。再次运行请换一个新的 `--output` 目录。
分项命令和实测范围见[验证说明](docs/validation.md)。

## 在 Python 中调用 KDA

激活上述运行环境后，可以先执行一次稠密 KDA 前向。

```python
import torch
import torch_npu
from attn_gym.linear import chunk_kda

shape = (1, 128, 2, 128)
q, k, v = [torch.randn(shape, device="npu", dtype=torch.bfloat16) for _ in range(3)]
q, k = [torch.nn.functional.normalize(x.float(), dim=-1).bfloat16() for x in (q, k)]
gate = -torch.rand(shape, device="npu", dtype=torch.float32)
beta = torch.rand(shape[:-1], device="npu", dtype=torch.float32)
out, state = chunk_kda(q, k, v, gate, beta, impl="fused")
assert out.shape == v.shape and state is None
assert out.isfinite().all()
print(out.shape)
```

支持的形状、门控、精度和状态管理见[算子契约](docs/operators.md)。
可另用 `python "$repo/examples/check_chunks.py"` 检查稠密和打包输入的前反向。

## 在 CPU 上检查零补丁注册

在另一个已安装 PyTorch 的 Python 环境中，从插件仓库根目录执行以下命令。
固定 Git 版本提供了 Gym 0.0.21 缺少的插件注册接口。

```bash
python -m pip install "attn-gym @ git+https://github.com/meta-pytorch/attention-gym.git@240512c54ca16a33be20aef43366cf50e45e204e" .
python -I -m pip check
python -I -m attn_gym_ascend --expect 2
```

这一步只检查注册。要在 NPU 上验证原版的两个 chunk 接口，请换一个空工作目录，
给第 1 步的构建命令和第 3 步的验证命令都追加 `--stock`。两个接口的训练仍需本地原生包。

[上游补丁](docs/upstream.md) · [参与贡献](CONTRIBUTING.md) · [安全反馈](SECURITY.md) · [变更记录](CHANGELOG.md)

## 许可

插件原创代码使用 [BSD-3-Clause](LICENSE)。第三方版权及原生组件的独立许可见
[NOTICE](NOTICE) 与 [第三方声明](LICENSES/)。构建或再分发本地产物前请核对相关条款。
