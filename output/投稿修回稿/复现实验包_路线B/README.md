# 路线B复现实验包

## 环境

Windows 11；Python 3.12；依赖见 `code/requirements.txt`。密码实验必须安装 gmssl，代码禁止AES或流密码回退。

## 复现顺序

1. 在项目根目录创建环境并安装依赖。
2. 运行 `python experiments/run_route_b_calibration.py --output-dir results/route_b/calibration_final --repetitions 30 --warmups 2 --recovery-inner-loops 500`。
3. 运行 `python experiments/run_route_b_experiments.py --calibration results/route_b/calibration_final/calibration_profiles.json --output-dir results/route_b/experiments`。
4. 运行 `python -m unittest discover -v`。

## 文件说明

- `calibration/crypto_calibration_raw.csv`：900条严格SM4逐次记录。
- `calibration/recovery_calibration_raw.csv`：120条恢复逐次记录。
- `experiments/candidate_traces.csv`：全部实验候选轨迹（含提前剪枝记录）。
- `experiments/sensitivity_local_81.csv`、`sensitivity_stress_81.csv`：两套真实重跑网格。
- `experiments/run_config.json`：冻结配置与参数证据属性。
- `experiments/manifest.json`：实验制品和源代码SHA-256。

## 解释边界

压缩率和压缩成本仍是确定性模型假设；gmssl为纯Python参考实现；高丢包结果采用独立包丢失与应用层整片重试。论文已将这些内容列为局限性，禁止将绝对时延外推为生产协议栈性能。
