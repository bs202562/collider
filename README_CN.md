# theCollider 中文说明 & EVM 私钥缺失位袋鼠算法测试指南

`theCollider` 是一个基于 GPU 加速的 secp256k1 椭圆曲线离散对数求解工具，CUDA 后端集成了高性能 **RCKangaroo（SOTA 袋鼠算法，$K \approx 1.15$）**。由于以太坊 / EVM 链与比特币使用完全相同的 **secp256k1** 曲线，在**已知完整公钥**的前提下，可以直接用 `collider` 测试并评估 EVM 私钥局部缺失时的袋鼠算法恢复算力与耗时。

本仓库配套提供了本地自动化基准脚本 [benchmarks/evm_kangaroo_bench.py](benchmarks/evm_kangaroo_bench.py)，用于使用程序现场生成的随机 256-bit EVM 测试密钥，分别测试：

1. **私钥末尾缺失 1–20 位十六进制字符（4–80 bit）**
2. **私钥中间连续缺失指定位数十六进制字符（通过 `--offset` 指定距末尾偏移）**

---

## 一、环境与编译说明（Windows + CUDA）

运行测试脚本前，需要确保仓库下已编译好 `build/collider.exe`（若已存在则无需重复编译）。

### 依赖要求
- NVIDIA GPU + CUDA Toolkit（实测环境：GTX 1660 Ti，CUDA 12.6）
- Visual Studio 2022（含 C++ 桌面开发工具）、CMake、Ninja
- Python 3.10+（脚本采用纯标准库实现 secp256k1 运算，无需额外安装第三方 Python 包）

### 编译命令（在 PowerShell 中执行）
```powershell
# 示例：针对 Turing 架构（如 GTX 1660 Ti / RTX 20 系，sm_75）编译
# 若为 RTX 30 系改为 86，RTX 40 系改为 89
cmd /c '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE="" -DCMAKE_CUDA_ARCHITECTURES=75 -DCOLLIDER_USE_CUDA=ON -DCOLLIDER_PRO=OFF && cmake --build build --target collider -j'
```

编译完成后生成可执行文件：`build\collider.exe`。

---

## 二、EVM 两种测试指令使用说明

所有命令均在仓库根目录（例如 `D:\btccra\kangaroo\collider`）下执行。

### 模式一：私钥「末尾缺失」测试（默认 `--offset 0`）

适用场景：已知 64 位十六进制 EVM 私钥的前缀部分，**末尾缺失 $n$ 个十六进制字符（$4n$ bit）**，且已知对应完整公钥 $Q = d \cdot G$。

脚本会自动计算平移后的目标公钥：
$$Q' = Q - d_{\text{base}} \cdot G = \delta \cdot G \quad (\delta \in [0, 16^n - 1])$$
再调用 `collider.exe --kangaroo --backend cuda` 恢复 $\delta$，并校验 $d_{\text{base}} + \delta == d$。

#### 常用指令
```powershell
# 1. 标准全量基准（测试缺失 1~20 位）：
#    - 1~7 位：CPU 真实 secp256k1 袋鼠算法端到端验证
#    - 8~10 位：因 collider 源码规定 <=40 bit 走穷举，按实测 GPU 算力换算
#    - 11~18 位（44~72 bit）：调用 collider.exe CUDA RCKangaroo 真实完整求解
#    - 19~20 位（76~80 bit）：实机 GPU 吞吐探测并按稳态算力精确推算耗时
python benchmarks\evm_kangaroo_bench.py

# 2. 将 19 位（76 bit）和 20 位（80 bit）也完整求解（GTX 1660 Ti 预计约 25 分钟）
python benchmarks\evm_kangaroo_bench.py --max-full-solve 20

# 3. 只单独测试某一个末尾缺失位数（例如仅测末尾缺失 16 位 = 64 bit）
python benchmarks\evm_kangaroo_bench.py --only-n 16

# 4. 使用固定随机种子，便于多次复现同一批测试私钥
python benchmarks\evm_kangaroo_bench.py --seed 20261218 --only-n 16
```

---

### 模式二：私钥「中间连续缺失」测试（`--offset <k>`）

适用场景：已知 64 位十六进制 EVM 私钥的头部与尾部，**中间有连续 $n$ 个十六进制字符缺失**，且缺失段距离私钥最右端（末尾）的偏移量为 $k$ 个十六进制字符（即 $4k$ bit）。

例如：`0x<前29位>???????????????<后20位>` 对应 `--only-n 15 --offset 20`。

数学原理（无损归约为末尾缺失，算力与耗时完全相同）：
1. 将缺失的 $n$ 位填 `0` 得到 $d_{\text{known}}$，完整私钥为 $d = d_{\text{known}} + \delta \cdot 16^k$；
2. 利用 secp256k1 群阶 $N$ 下的模逆元 $(16^k)^{-1} \bmod N$ 对公钥做平移与缩放：
   $$Q'' = \left(16^{-k} \bmod N\right) \cdot \left(Q - d_{\text{known}} \cdot G\right) = \delta \cdot G$$
3. 交给 `collider.exe` 求出 $\delta$ 后，按 $d = d_{\text{known}} + \delta \cdot 16^k$ 还原并校验完整私钥。

#### 常用指令
```powershell
# 1. 单独测试：距末尾偏移 20 位，中间连续缺失 15 位（60 bit）
python benchmarks\evm_kangaroo_bench.py --offset 20 --only-n 15

# 2. 单独测试：距末尾偏移 20 位，中间连续缺失 16 位（64 bit）
python benchmarks\evm_kangaroo_bench.py --offset 20 --only-n 16

# 3. 批量测试：距末尾偏移 16 位，依次测试中间连续缺失 1~20 位（11~18 位真实 GPU 求解）
python benchmarks\evm_kangaroo_bench.py --offset 16 --max-full-solve 18

# 4. 固定种子复现中间缺失测试
python benchmarks\evm_kangaroo_bench.py --offset 24 --only-n 17 --seed 42
```

> **注意**：`offset + n` 不能超过 `64`（256-bit EVM 私钥共 64 个十六进制字符）。如果缺失位是**不连续的多段**，不能直接通过单次标量缩放转为单区间袋鼠问题（需合并中间间隔、或使用 BSGS / 外层枚举配合内层袋鼠）。

---

## 三、脚本参数一览

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--collider <path>` | `build/collider.exe` | 指定 `collider.exe` 可执行文件路径 |
| `--offset <k>` | `0` | 缺失段距离私钥末尾的十六进制字符偏移量（`0` 为末尾缺失，`1..63` 为中间缺失） |
| `--only-n <n>` | 不设置（跑 1–20） | 仅测试指定的单个缺失位数 `n`（范围 `1..20`） |
| `--max-full-solve <n>` | `18` | GPU 真实完整求解的最大缺失位数（默认到 18 位 = 72 bit，大于该值仅做吞吐探测） |
| `--probe-secs <sec>` | `18` | 超过 `--max-full-solve` 时的 GPU 吞吐探测秒数 |
| `--seed <int>` | 随机（OS CSPRNG） | 指定确定性随机种子以便复现测试密钥 |

---

## 四、输出文件说明

每次运行结束后，结果会自动保存到 `benchmark_results/evm_kangaroo/` 目录：
- 全量末尾测试：`summary.csv`、`summary.json`
- 带 `--offset` 或 `--only-n` 的测试：`summary_ofs<k>_n<n>.csv`、`summary_ofs<k>_n<n>.json`

输出字段包括：缺失位数、偏移量、搜索空间、SOTA 期望步数、实测总步数（`actual_ops`）、GPU 求解耗时（`collider_duration`）、实测吞吐（`measured_mkeys_s`）、显存占用（`vram_mb`）、袋鼠数量（`kangaroos`）、掩码私钥样式（`masked_priv`）以及私钥校验结果（`verified`）。

---

## 五、实测参考数据（NVIDIA GTX 1660 Ti，稳态 ~1.125 GKeys/s）

| 缺失位数 | 比特数 | SOTA 期望步数 | GTX 1660 Ti 理论耗时 | 实测耗时 | 备注 |
| ---: | ---: | ---: | ---: | :--- | :--- |
| 1–7 位 | 4–28 bit | 4.6 – 18.8 K | < 20 µs | 0.2 ms – 0.96 s | CPU 袋鼠端到端校验 |
| 8–10 位 | 32–40 bit | 75 K – 1.21 M | 67 µs – 1.07 ms | — | `collider` ≤40b 自动走穷举 |
| 11–15 位 | 44–60 bit | 4.82 M – 1.23 G | 4.3 ms – 1.10 s | **2 – 4 s** | GPU 完整求解（受单批 1.57 GKeys 下限主导） |
| 16 位 | 64 bit | 4.94 G | 4.39 s | **7 s** | GPU 完整求解（`K=1.65`） |
| 17 位 | 68 bit | 19.76 G | 17.56 s | **18 s** | GPU 完整求解（`K=1.14`） |
| 18 位 | 72 bit | 79.03 G | 1.17 min | **1m 19s** | GPU 完整求解（`K=1.29`） |
| 19 位 | 76 bit | 316.11 G | **4.68 min** | 实机探测推算 | P95 约 12 min |
| 20 位 | 80 bit | 1.26 T | **18.73 min** | 实机探测推算 | P95 约 48 min（RTX 4090 约 2.6 min） |

> 规律：每多缺失 **1 位十六进制字符（+4 bit）**，袋鼠算法所需算力与时间增长 **4 倍**（$O(4^n)$），而非暴力穷举的 16 倍。
