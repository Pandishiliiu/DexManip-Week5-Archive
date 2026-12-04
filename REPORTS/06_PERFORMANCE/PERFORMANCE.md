# 本次性能测量
KUKA+左Sharpa、弹簧支撑、1个环境、120Hz物理/60Hz控制、相机与逐步日志关闭，同一基础权重。每次恢复同一week4-test-000动态snapshot，6次restore_max_abs_error均0；预热20步后计时80步，顺序OFF/ON、ON/OFF、OFF/ON，3次配对重复。

| 指标（均值±样本标准差） | Pair处理OFF | Pair处理ON |
|---|---:|---:|
| env-steps/s | 13.41±1.23 | 9.38±1.31 |
| 控制步ms | 74.95±6.67 | 107.95±14.02 |
| PyTorch peak allocated KiB | 66429.83±1.15 | 66430.50±0.00 |
| PyTorch peak reserved MiB | 88.00 | 88.00 |
| nvidia-smi整卡MiB（步末采样） | 7240 | 7240 |

吞吐下降30.10%，平均控制步增加33.00ms。CPU/GPU共享负载下的短测量，波动较明显，不能当作独占机器的确定常数。OFF保留相同传感器、基础控制、原五指特征，只关闭新增pair处理与其reward gates，分离新增缓存/有效性处理通路；没有测得FR3新增Socket传感器的独立开销。

此开销没有达到“可忽略”。主要待优化方向是多次consume/snapshot复制及小张量kernel调度，先用profiler验证再优化；本次不以猜测冒充分析结果。未沿用历史40.64/36.71 env-steps/s数值。

RAW_MEASUREMENTS.csv是最终telemetry测量。早先kuka_benchmark_final与kuka_benchmark_matched_final、kuka_benchmark_verified_final均留在原始目录：前者初态不匹配；后两者用于验证恢复及记录语义，不纳入最终均值。预热后的浮点轨迹哈希差异如实保留；冻结起点身份由相同snapshot SHA与零恢复误差确认。CUDA mem_get_info在WDDM下与整卡物理占用不同，二者分列，不能混用。
