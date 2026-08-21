# SACF-RL：弱网安全文件传输自适应控制系统

SACF-RL（Safe Adaptive Compression–Fragmentation–Cryptography Reinforcement Learning）面向动态弱网文件传输，在独立超块边界联合选择压缩等级、逻辑分片大小和应用层密码配置。系统包含真实字节处理、能力向量安全约束、协议遥测、教师行为克隆、MaskablePPO、保守离线强化学习、Shadow 评估、风险回退及 TCP/TLS、QUIC 闭环协议执行。

旧 ACFE 静态网格搜索代码保留在 `src/`，用于教师和基线对照。新实现位于 `sacf_rl/`。

## 核心机制

- 每个 1/2/4/8 MiB 超块独立压缩、认证、恢复；默认决策周期为 4 MiB。
- 168 个稳定动作 ID 覆盖 4 个压缩等级、6 个分片大小和 7 个应用密码配置。
- SafetyShield 在策略推理前计算硬掩码，检查安全能力、认证标签、运行后端、边界、密钥纪元、nonce、冷却、内存及实验范围等十二项条件。
- CLI、回环、TLS/QUIC 发送端和接收端复用同一 SecurityValidator；接收端在确认配置前独立复核安全策略，并校验实际块头与已确认配置一致。
- 接收端在每个超块解码、认证和写入成功后返回 `BlockReceipt`；发送端收到该回执并采集真实协议状态，再为下一超块决策。
- TCP/QUIC 拥塞窗口、pacing 和 TLS/QUIC 协商密码套件保持由协议栈控制。
- Shadow 模式记录策略建议并执行基线；Guarded 模式依据推理超时、吞吐退化、RTT、PTO、CPU、队列、认证失败和 OOD 信号回退。
- 在线轨迹保存执行动作对应的 `(s,a,r,s',done,mask)`；异步候选训练采用离散掩码 CQL，未执行的 Shadow 建议不继承基线动作的奖励。
- 候选模型经过零安全违规、完成率、median/p95、非法动作、哈希和认证门禁；候选与基线必须使用相同条件和样本，模型、训练划分与原始评估清单均以 SHA-256 绑定，晋升需要人工确认。

## 密码配置边界

- `SM4_CBC_HMAC_SM3` 使用 Encrypt-then-MAC、独立派生密钥、恒定时间标签比较，并在解密前认证。
- `AES_256_GCM` 通过 `cryptography` 提供真实 AEAD，名称明确，不映射成 SM4。
- `SM4_GCM` 当前缺少经验证的库后端，保持不可用并由动作掩码屏蔽。旧手写 GHASH 不进入 SACF-RL。
- `MOCK_AEAD` 仅用于测试和仿真，真实协议后端拒绝执行。
- 裸 `SM4_CTR`、`SM4_CBC` 只提供机密性，认证要求为硬约束时不可选。
- `configs/default.yaml` 是严格 Level 3 策略：应用层必须提供至少 128 bit 的认证保护，真实通道还必须提供已验证的对端身份和前向安全。它不会在 `TransportSecurityProfile.NONE` 上降级运行。
- 仿真和 loopback 只能使用明确的 application-only 测试策略；这类运行仅验证本地变换、认证与恢复，不属于真实安全传输，也不声明对端认证或前向安全。
- localhost TLS/QUIC 使用临时测试证书，但客户端会加载该证书作为显式信任锚并校验 `localhost`；`CERT_NONE` 不再使用。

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

使用显式 application-only 配置验证应用数据面回环：

```powershell
& '.\.venv_route_b\Scripts\python.exe' -m sacf_rl transfer `
  --backend loopback --source '.\artifacts\smoke\input.bin' `
  --config '.\sacf_rl\configs\loopback_application_only.yaml' `
  --output '.\artifacts\smoke\loopback.received.bin' `
  --compression 2 --fragment-size 65536 --crypto AES_256_GCM
```

该 loopback 命令不经过 TLS/QUIC，也不构成真实传输或弱网性能证据。省略上述测试配置时，严格默认策略会因缺少已验证对端和前向安全而拒绝 loopback。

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
  --output '.\artifacts\models\smoke' --mode all `
  --teacher-episodes 3 --bc-epochs 3 --timesteps 64 --n-steps 32 --batch-size 16
```

独立种子评估：

```powershell
& '.\.venv_route_b\Scripts\python.exe' -m sacf_rl evaluate `
  --model-dir '.\artifacts\models\smoke\ppo' `
  --profile burst_loss --episodes 3 --seed 20260829
```

模型目录包含动作 schema、状态 schema、归一化统计、训练配置、依赖版本、检查点与 JSON 训练事件。加载时逐项校验哈希。

OfflineQ 候选晋升只接受一个联合 `EvaluationBundle`。该文件包含至少 20 组候选/FCST 成对逐传输原始行；注册表会重算完成率、median、p95 与安全失败计数，并拒绝训练/验证组泄漏。FCST 基线哈希由内置实现与配置自动固定，不能由待晋升证据自行选择：

```powershell
& '.\.venv_route_b\Scripts\python.exe' -m sacf_rl offline-gate `
  --registry-root '.\artifacts\models\candidate-registry' `
  --candidate-id '<candidate-id>' `
  --evaluation-bundle '.\artifacts\evaluation_bundle.json'

# 审阅上一步输出后，使用其中的 evidence_hash 做独立人工激活
& '.\.venv_route_b\Scripts\python.exe' -m sacf_rl offline-promote `
  --registry-root '.\artifacts\models\candidate-registry' `
  --candidate-id '<candidate-id>' `
  --evidence-hash '<offline-gate 输出的 evidence_hash>'
```

导入后，规范 JSON 保存在 `registry/evidence/<sha256>/bundle.json`，注册表记录证据哈希与标准门禁配置哈希。旧的两份汇总 metrics 文件不能用于晋升。

## 统一实验矩阵

烟雾配置列出十一种方法、动态网络、BC/PPO/CQL 和真实 TLS/QUIC 基线。下列命令提供 PPO 与 BC；需要 CQL 的方法会明确写入 `skipped.json`。完成候选晋升后，可再传 `--candidate-registry-root` 运行这些方法：

```powershell
& '.\.venv_route_b\Scripts\python.exe' -m sacf_rl experiment `
  --config '.\sacf_rl\configs\experiment_smoke.yaml' `
  --artifact-root '.\artifacts\experiments' `
  --ppo-model-dir '.\artifacts\models\smoke\ppo' `
  --bc-model-path '.\artifacts\models\smoke\bc\bc_model.pt'
```

`experiment_full.yaml` 保留 2/8/12 MiB 的 surrogate/旧兼容评估定义。正式 WSL2 协议实验使用独立的三级配置：`experiment_wsl_smoke.yaml`、`experiment_wsl_medium.yaml` 和 `experiment_wsl_full.yaml`。其中 full 固定为 7 profile × 2 transport × 10 个可部署方法 × 3 文件规模 × 3 内容类型 × 8 次重复，共 10,080 次物理传输；另有 1,008 条 Oracle analysis-only 计划，不会伪装成在线传输。

在任意平台生成 Linux 实验计划，不产生性能 CSV：

```powershell
& '.\.venv_route_b\Scripts\python.exe' -m sacf_rl linux-netem `
  --config '.\sacf_rl\configs\experiment_wsl_full.yaml' `
  --output '.\artifacts\netem-plan'
```

在具备 root、`ip` 和 `tc` 的 Linux 主机执行真实矩阵：

正式执行会拒绝任何脏工作树。生成的模型和实验根目录应放在仓库外，
或仅在当前克隆中排除；这不会改动共享 `.gitignore`：

```bash
grep -qxF '/artifacts/' .git/info/exclude || printf '/artifacts/\n' >> .git/info/exclude
git check-ignore -q artifacts/new-formal-evidence
test -z "$(git status --porcelain)"

export SACF_TC_BINARY=/root/research/toolchains/iproute2-6.18.0/tc/tc
sudo --preserve-env=PATH,SACF_TC_BINARY .venv-wsl/bin/python -m sacf_rl linux-netem \
  --config sacf_rl/configs/experiment_wsl_smoke.yaml \
  --output artifacts/smoke-matrix/run-001 --apply \
  --ppo-model-dir artifacts/models/frozen/bc-ppo-v3/ppo \
  --bc-model-path artifacts/models/frozen/bc-ppo-v3/bc/bc_model.pt \
  --candidate-registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <active-candidate-id>
```

先通过 smoke，再依次改用 medium 和 full 配置。长矩阵支持 `--resume`、`--retry-failed`、`--start-index` 和全部 `--only-*` 选择器。执行器创建 client/router/server 三个 namespace，在 router 两侧独立整形，验证路由、ping 和 qdisc 后再启动跨进程 TLS/QUIC。每个超块保存策略决定、接收端回执、TCP_INFO/QUIC 恢复指标和完整 RL transition。真实 OfflineQ/CQL 执行只接受注册表中已通过门禁并激活的候选；公共 CLI 拒绝用目录路径绕过注册表。完整运行手册见 `docs/WSL2_MATRIX_EXECUTION.md`。

基准矩阵默认不改变候选注册表。部署演练可显式增加 `--auto-rollback-active-candidate`；当前真实成功块路径可触发的回滚条件包括基线不可用或持续吞吐退化、RTT 膨胀、推理超时、非法动作、OOD 和过度切换。触发后会以当前候选 ID 做 compare-and-swap 校验，回滚注册表中的候选，并将当前传输锁存到基线策略，后续超块不再调用已撤销候选。回滚事件写入传输结果。TCP 超时与 QUIC PTO 目前没有稳定的跨块累计事件计数，在 v3 中保持缺失，不能声称已接入该触发；接收端认证或解码失败会直接终止传输，也不表述为已执行的在线回滚。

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
  online/          完整RL轨迹、异步CQL、门禁、注册、晋升、回滚
  experiments/     闭环TLS/QUIC、三命名空间netem、实验矩阵和证据文件
  configs/         默认、安全、网络、RL、基线和实验配置
  tests/           单元、集成、真实协议和训练烟雾测试
docs/               架构、协议、安全、实验、进度和论文创新映射
src/                保留的 ACFE 分析模型与旧基线
```

## 已验证状态

- 完整测试套件在当前验证环境中通过；具体数量以本次 `python -m pytest -q` 输出为准；
- 10 MiB AES-256-GCM 与 1 MiB SM4-CBC-HMAC-SM3 数据面哈希一致；
- 小规模 MaskablePPO 可训练、保存、加载并以独立种子评估；
- 跨进程 TLS 1.3、QUIC v1/TLS 1.3 测试完成逐块回执、动态决策和文件哈希校验；
- 基础依赖环境能够运行 `doctor`，RL/QUIC 命令在使用时检查对应可选依赖；
- Linux netem dry-run 只生成拓扑计划，不创建性能结果。

这些结果属于工程验收证据。当前 Windows 工作区没有生成 Linux netem 性能结果。论文数值应来自 Linux 主机实际执行的完整矩阵，并保留解析配置、逐块原始记录、重复次数、qlog、netem 验证文件和清单哈希。
