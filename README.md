# SACF-RL：弱网安全文件传输自适应控制系统

SACF-RL（Safe Adaptive Compression–Fragmentation–Cryptography Reinforcement Learning）面向动态弱网文件传输，在独立超块边界联合选择压缩等级、逻辑分片大小和应用层密码配置。系统执行真实字节处理、硬安全约束、协议遥测、教师策略、行为克隆、MaskablePPO、Shadow 评估、风险回退及 TCP/TLS、QUIC 协议验证。

旧 ACFE 静态网格搜索代码保留在 `src/`，用于教师和基线对照。新实现位于 `sacf_rl/`。

## 核心机制

- 每个 1/2/4/8 MiB 超块独立压缩、认证、恢复；默认决策周期为 4 MiB。
- 168 个稳定动作 ID 覆盖 4 个压缩等级、6 个分片大小和 7 个应用密码配置。
- SafetyShield 在策略推理前计算硬掩码，检查安全能力、认证标签、运行后端、边界、密钥纪元、nonce、冷却、内存及实验范围等十二项条件。
- TCP/QUIC 拥塞窗口、pacing 和 TLS/QUIC 协商密码套件保持由协议栈控制。
- Shadow 模式记录策略建议并执行基线；Guarded 模式依据推理超时、吞吐退化、RTT、PTO、CPU、队列、认证失败和 OOD 信号回退。
- 候选模型经过零安全违规、完成率、median/p95、非法动作、哈希和认证门禁；晋升默认需要人工确认。

## 密码配置边界

- `SM4_CBC_HMAC_SM3` 使用 Encrypt-then-MAC、独立派生密钥、恒定时间标签比较，并在解密前认证。
- `AES_256_GCM` 通过 `cryptography` 提供真实 AEAD，名称明确，不映射成 SM4。
- `SM4_GCM` 当前缺少经验证的库后端，保持不可用并由动作掩码屏蔽。旧手写 GHASH 不进入 SACF-RL。
- `MOCK_AEAD` 仅用于测试和仿真，真实协议后端拒绝执行。
- 裸 `SM4_CTR`、`SM4_CBC` 只提供机密性，认证要求为硬约束时不可选。

## 安装

项目已在 Python 3.12 验证。推荐使用独立虚拟环境：

```powershell
python -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -e '.[rl,quic,test]'
```

当前工作区已有验证环境 `.venv_route_b`：

```powershell
& '.\.venv_route_b\Scripts\python.exe' -m sacf_rl doctor
& '.\.venv_route_b\Scripts\python.exe' -m pytest -q
```

`doctor` 会分别报告库存在性与真实安全实验资格。Windows 支持 loopback、仿真、RL、TLS 和 QUIC；Linux TCP_INFO 与 `tc netem` 在具备相应命令和权限时启用。

## 快速运行

生成确定性测试文件：

```powershell
& '.\.venv_route_b\Scripts\python.exe' -m sacf_rl generate-data `
  --output '.\artifacts\smoke\input.bin' --size-mib 10 --seed 20260729 --kind random
```

完整应用数据面回环：

```powershell
& '.\.venv_route_b\Scripts\python.exe' -m sacf_rl transfer `
  --backend loopback --source '.\artifacts\smoke\input.bin' `
  --output '.\artifacts\smoke\loopback.received.bin' `
  --compression 2 --fragment-size 65536 --crypto AES_256_GCM
```

实际 TCP/TLS 1.3 与 QUIC v1/TLS 1.3：

```powershell
& '.\.venv_route_b\Scripts\python.exe' -m sacf_rl transfer `
  --backend tls --source '.\artifacts\smoke\input.bin' `
  --output '.\artifacts\smoke\tls.received.bin' --crypto AES_256_GCM

& '.\.venv_route_b\Scripts\python.exe' -m sacf_rl transfer `
  --backend quic --source '.\artifacts\smoke\input.bin' `
  --output '.\artifacts\smoke\quic.received.bin' --crypto AES_256_GCM
```

这些命令验证真实协议和完整性。未整形 localhost 时延不代表弱网性能。

## 教师、BC 与 MaskablePPO

执行小规模全链路训练：

```powershell
& '.\.venv_route_b\Scripts\python.exe' -m sacf_rl train `
  --output '.\artifacts\models\smoke' --mode all --profile mixed_mobile `
  --teacher-episodes 3 --bc-epochs 3 --timesteps 64 --n-steps 32 --batch-size 16
```

独立种子评估：

```powershell
& '.\.venv_route_b\Scripts\python.exe' -m sacf_rl evaluate `
  --model-dir '.\artifacts\models\smoke\ppo' `
  --profile bandwidth_drop --episodes 3 --seed 20260829
```

模型目录包含动作 schema、状态 schema、归一化统计、训练配置、依赖版本、检查点与 JSON 训练事件。加载时逐项校验哈希。

## 统一实验矩阵

烟雾矩阵包含十种方法、动态网络、BC/PPO 和真实 TLS/QUIC 基线：

```powershell
& '.\.venv_route_b\Scripts\python.exe' -m sacf_rl experiment `
  --config '.\sacf_rl\configs\experiment_smoke.yaml' `
  --artifact-root '.\artifacts\experiments' `
  --ppo-model-dir '.\artifacts\models\smoke\ppo' `
  --bc-model-path '.\artifacts\models\smoke\bc\bc_model.pt'
```

完整 1/10/100 MiB、三类内容、七类网络、八次重复矩阵定义在 `sacf_rl/configs/experiment_full.yaml`。真实协议大矩阵需要预留磁盘和运行时间；Linux 弱网实测应在隔离 namespace/netem 环境执行。

每个 `artifacts/experiments/<run_id>/` 包含：

- `resolved_config.yaml`：解析后的配置与种子；
- `environment.json`：平台、依赖和能力；
- `raw/events.jsonl`：逐决策原始事件；
- `per_block.csv`、`per_transfer.csv`、`summary.csv`；
- `model_metadata.json`、`skipped.json`、`report.md`；
- `manifest.json`：文件大小与 SHA-256 清单；
- 真实 QUIC 运行的 qlog、源文件和恢复文件。

缺模型或不支持的组合写入 `skipped.json`，不会转成零值结果。置信区间和统计量只从实际重复记录计算。

## 工程结构

```text
sacf_rl/
  common/          配置、能力探测、哈希、脱敏日志
  data_plane/      超块、压缩、分片、密钥、nonce、密码、协议、回环
  control_plane/   遥测、状态、动作、SafetyShield、基线、RiskGuard
  rl/              动态网络、后端、Gym 环境、教师数据、BC、PPO
  online/          Shadow 缓冲、异步学习、门禁、注册、晋升、回滚
  experiments/     TLS/QUIC、netem、实验矩阵、CSV 和报告
  configs/         默认、安全、网络、RL、基线和实验配置
  tests/           单元、集成、真实协议和训练烟雾测试
docs/               架构、协议、安全、实验、进度和论文创新映射
src/                保留的 ACFE 分析模型与旧基线
```

## 已验证状态

- 119 项测试通过；
- 10 MiB AES-256-GCM 与 1 MiB SM4-CBC-HMAC-SM3 数据面哈希一致；
- 小规模 MaskablePPO 可训练、保存、加载并以独立种子评估；
- 实际 TLS 1.3、QUIC v1/TLS 1.3 传输哈希一致；
- Stage-G 烟雾矩阵产生 22 条传输记录，安全违规和非法动作均为 0。

这些结果属于 MVP 验收证据。论文正式结果应运行 `experiment_full.yaml`，保留原始事件、重复次数和实验环境，并在报告中区分仿真、localhost 协议验证与 Linux netem 实测。

