# M1 Mac uv 环境安装 FAISS + PyTorch 完整整理文档

## 一、前置依赖：brew install libomp openblas 作用
### 1. libomp
OpenMP 多核并行运行库
- FAISS 向量检索、聚类、量化全部依赖多线程加速；无此库只会单核运行，速度暴跌，甚至直接闪退 `illegal hardware instruction`。
- 控制 `OMP_NUM_THREADS` 线程配置生效。

### 2. openblas
高性能线性代数库
- 向量L2距离、内积计算底层矩阵运算优化，适配M1 ARM64架构；缺失会报动态链接缺失、索引初始化失败。

### 关键区分 conda / uv(pip)
1. `conda install -c pytorch faiss-cpu torch`：包内自带 libomp、openblas，无需手动brew安装。
2. `uv add faiss-cpu torch` / pip安装：仅Python上层绑定，**必须手动执行brew安装两个底层库**。

### Linux容器对应依赖安装
```bash
apt update && apt install libomp-dev libopenblas-dev
```

## 二、M1 uv 标准安装完整流程
### 1. 安装系统底层依赖（必执行）
```bash
xcode-select --install
brew install libomp openblas
```

### 2. 重建纯arm64虚拟环境（规避x86包冲突）
```bash
# 清空旧环境
rm -rf .venv
# 强制arm64架构创建虚拟环境
arch -arm64 uv venv
# 激活环境
source .venv/bin/activate
```

### 3. 安装 torch + faiss-cpu
```bash
# 强制arm64，禁用缓存避免旧x86包残留
arch -arm64 uv add --no-cache torch faiss-cpu numpy
# 或同步锁文件
arch -arm64 uv sync --no-cache
```

### 4. 多核优化环境变量
```bash
export OMP_NUM_THREADS=4
export OMP_WAIT_POLICY=PASSIVE
```
可写入 `.venv/bin/activate` 实现永久生效，每次激活自动加载。

### 5. 验证脚本 test_faiss_torch.py
```python
import torch
import faiss
import numpy as np

print("Torch版本:", torch.__version__)
print("MPS可用:", torch.backends.mps.is_available())

dim = 384
index = faiss.IndexHNSWFlat(dim, 32)
vecs = np.random.rand(100, dim).astype(np.float32)
index.add(vecs)
print("FAISS向量存储数量:", index.ntotal)
print("FAISS安装正常，无架构报错！")
```
运行命令：
```bash
arch -arm64 uv run python test_faiss_torch.py
```

## 三、报错：OMP: Error #15 多个libomp冲突
### 报错根源
uv/pip安装的torch与faiss各自内置一套OpenMP，同时加载两份并行库触发冲突。

### 方案1：临时绕过（日常开发使用，不根治）
运行前设置环境变量，三种使用方式：
1. 终端临时生效
```bash
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=4
```
2. 启动脚本一次性携带
```bash
KMP_DUPLICATE_LIB_OK=TRUE uv run python main.py
```
3. 永久写入虚拟环境
编辑 `.venv/bin/activate`，末尾添加：
```bash
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=4
```
重载环境：`source .venv/bin/activate`

> 风险提示：该参数为官方非安全临时方案，可能出现性能下降、随机崩溃、计算结果异常。

### 方案2：彻底根治（长期项目推荐）
使用conda统一管理torch与faiss，共享同一套libomp，无冲突：
```bash
conda create -n vec_env python=3.11
conda activate vec_env
conda install -c pytorch torch faiss-cpu
```

### 方案3：不推荐方案
卸载brew全局libomp，仅使用包内置版本，会导致其他软件依赖失效：
```bash
brew uninstall libomp
```

## 四、uv 与 conda 核心对比
| 维度 | conda install -c pytorch faiss-cpu | uv add faiss-cpu |
|------|-----------------------------------|------------------|
| 底层C库 | 内置libomp、openblas，无需brew | 需手动brew安装依赖 |
| OpenMP冲突 | 无多库冲突，稳定 | 极易触发Error #15 |
| M1适配 | 原生arm64二进制，性能最优 | 可能混入x86包，易崩溃 |
| 依赖管理 | Python + C系统库统一管理 | 仅管理Python包 |
| 工程文件 | 无lock文件，环境导出靠conda env | 自动生成uv.lock、pyproject.toml |

## 五、常见报错修复
1. `illegal hardware instruction`
删除.venv，强制arch -arm64重建虚拟环境，重装依赖。
2. ImportError: No module named '_swigfaiss'
确认已brew安装libomp、openblas，重建虚拟环境。
3. FAISS运行单核、速度极慢
缺少libomp，或未配置OMP_NUM_THREADS线程变量。
4. OMP Error #15 多库冲突
设置KMP_DUPLICATE_LIB_OK=TRUE临时解决，长期改用conda环境。

## 六、一键初始化脚本（复制直接运行）
```bash
# 1. 安装系统底层依赖
xcode-select --install
brew install libomp openblas

# 2. 重建arm64虚拟环境
rm -rf .venv
arch -arm64 uv init
arch -arm64 uv venv
source .venv/bin/activate

# 3. 安装依赖
arch -arm64 uv add --no-cache torch faiss-cpu numpy

# 4. 写入冲突解决与多核配置到环境
echo 'export KMP_DUPLICATE_LIB_OK=TRUE' >> .venv/bin/activate
echo 'export OMP_NUM_THREADS=4' >> .venv/bin/activate
source .venv/bin/activate

# 5. 验证安装
arch -arm64 uv run python -c "
import torch, faiss, numpy as np
print('MPS加速:', torch.backends.mps.is_available())
idx = faiss.IndexFlatL2(128)
idx.add(np.random.rand(10,128).astype('float32'))
print('FAISS验证通过，向量总数:', idx.ntotal)
"
```