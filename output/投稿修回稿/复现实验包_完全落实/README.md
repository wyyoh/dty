# 完全落实稿复现实验包

## 环境

Windows 11；Python 3.12；Docker Desktop Linux运行时。密码实验必须安装gmssl；真实协议镜像固定Python基础镜像摘要、aioquic 1.3.0和iproute2 6.15。

## 复现顺序

1. 在项目根目录创建环境并安装依赖。
2. 运行 `python experiments/run_compression_corpus_calibration.py`，生成8类文件的压缩配置。
3. 运行 `python experiments/run_multiscale_recovery_calibration.py --repetitions 30 --warmups 3 --seed 20260710`。
4. 构建 `experiments/real_protocol/Dockerfile`，以网络管理权限运行 `run_suite.py`；配置、种子、逐轮JSON、PCAP和qlog均在 `real_protocol/network`。
5. 运行 `python experiments/analyze_protocol_statistics.py --input-dir results/real_protocol/network`，生成deff bootstrap与删失感知汇总。
6. 运行 `python experiments/prepare_protocol_calibration.py`。
7. 运行 `python experiments/run_route_b_experiments.py --calibration results/route_b/calibration_protocol_final/calibration_profiles.json --output-dir results/route_b/experiments_protocol_final`。
8. 以相同Docker镜像运行 `run_acfe_strategy_suite.py`，生成两类文件、两种协议、三档丢包率和四种策略的480次全链路记录。
9. 运行 `python -m unittest discover -s tests`。

## 文件说明

- `calibration/crypto_calibration_raw.csv`：900条严格SM4逐次记录。
- `calibration/recovery_calibration_raw.csv`：540条多文件规模恢复逐次记录。
- `real_protocol/network/deff_runs_raw.csv`：112次窗口标定汇总；`traces/`为逐片轨迹。
- `real_protocol/network/baseline_runs_raw.csv`：160次真实TCP/TLS与QUIC尝试。
- `real_protocol/network/baseline_pooled_failure_aware.csv`：合并重复名义条件后的完成率与限制平均完成时间。
- `real_protocol/full_stack/attempts_raw.csv`：480次实际压缩、逐片SM4与可靠流传输记录。
- `real_protocol/network/pcap/`与`qlog/`：代表协议轨迹。
- `experiments/candidate_traces.csv`：全部实验候选轨迹（含提前剪枝记录）。
- `experiments/sensitivity_local_81.csv`、`sensitivity_stress_81.csv`：两套真实重跑网格。
- `experiments/run_config.json`：冻结配置与参数证据属性。
- `experiments/manifest.json`：实验制品和源代码SHA-256。

## 解释边界

压缩率和压缩成本来自8类代表文件的zlib实测，每类当前只有1个样本；gmssl为纯Python参考实现。解析整片重试结果与真实可靠流结果分开解释。裸协议基线只代表本机aioquic Reno、Python异步实现和独立随机丢失；TCP/TLS 20%丢失的2次超时保留为删失观测，并纳入180 s限制平均完成时间。
