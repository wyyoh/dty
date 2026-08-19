# 论文创新—工程证据映射

## 建议的核心问题

动态弱网下，压缩收益、计算负载、链路容量、反馈时延和安全能力随时间共同变化。一次性网格搜索只能给出静态场景中的配置。SACF-RL 将问题定义为超块边界上的安全约束序贯决策：协议栈提供只读状态，控制器选择应用层压缩、逻辑分片和应用密码，SafetyShield 保证每个实际执行动作满足安全与运行约束。

## 可成立的三项创新

### 1. 协议感知的多时间尺度状态—动作建模

固定 8 窗状态统一承载 RTT、丢包、cwnd、在途字节、重传、超时、PTO、应用反馈、CPU、内存、内容可压缩性和当前配置。真实发送端在收到接收端逐块回执后采集 TCP_INFO 或 QUIC 恢复状态，再决定下一超块。TCP/QUIC 的拥塞控制保持协议栈自治。

工程证据：`control_plane/telemetry.py`、`control_plane/state.py`、`control_plane/policy_runner.py`、`experiments/protocol_session.py`、真实 TLS/QUIC 逐块记录与 qlog。

### 2. 安全能力硬约束下的稳定动作空间与可验证回退

动作 ID 在不同主机保持一致；不可用算法保留 ID 并被屏蔽。SafetyShield 对安全能力、标签长度、后端、边界、密钥纪元、nonce、冷却、内存、Mock 范围和传输层边界执行硬判定。RiskGuard、Shadow、门禁、人工晋升和回滚构成运行期保障链。

工程证据：`control_plane/actions.py`、`control_plane/safety.py`、`control_plane/risk.py`、`online/` 及对应测试。安全违规进入候选门禁，不能通过奖励权重抵消。

### 3. 奖励归因明确的保守策略更新与协议闭环验证

有限空间 ACFE 作为教师与保守回退，BC 与 MaskablePPO 在相同硬掩码下训练。真实协议轨迹保存完整 `(s,a,r,s',done,mask)`，奖励只归属于实际执行动作。异步离散 CQL 从经过安全检查的历史轨迹生成候选模型；Shadow 中未执行的策略建议仅用于审计。接收端回执、发送端遥测和下一块决策构成真实 TCP/TLS、QUIC 闭环。

工程证据：`online/buffer.py`、`online/learner.py`、`control_plane/policy_runner.py`、`experiments/real_policy.py`、`experiments/remote_endpoint.py`、`experiments/linux_netem_runner.py`。

## 对照实验结构

- 静态与规则：FCST、TTT、BDP；
- 优化过程：Sequential、ACFE、Oracle；
- 学习方法：BC、OfflinePPO、离散 CQL 候选；
- 部署安全：Shadow、Guarded；
- 后端：动态 surrogate、真实数据面 loopback、TCP/TLS、QUIC；
- 场景：三类文件规模、三类内容、七类动态网络；
- 评价：完成率、完成时间、p95、goodput、CPU、切换、回退、推理时延、非法动作、安全违规、哈希和认证失败。

消融应分别移除协议状态、动作掩码、教师预训练、风险回退和在线门禁。论文中的每个数字应能定位到 `raw/events.jsonl` 与派生 CSV。

## 论证边界

- 当前 Windows localhost 结果验证协议执行、逐块动态决策、回执、协商与完整性；其时延不代表弱网性能。
- surrogate 结果属于模型实验；Linux namespace/netem 实测应单独标注。
- SM4-GCM 缺少经验证后端，不能作为已实现算法报告。AES-256-GCM 以独立名称出现。
- 当前仓库未附带本次升级后的 Linux netem 完整矩阵结果；正式论文需要在 Linux 主机执行、保留独立种子、规定重复次数和原始日志。
- 应用分片是 SACF 协议的数据组织单位；TCP 段和 QUIC 包的丢失恢复由各自协议栈完成。
