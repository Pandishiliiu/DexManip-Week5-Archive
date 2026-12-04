# 运行环境
本次复用Windows 11 x64上的既有Python 3.11.9、Isaac Sim 5.1.0.0、Isaac Lab 2.3.2.post1、PyTorch 2.7.0+cu128/CUDA 12.8；RTX 4060 Laptop GPU（8GB）。仿真解释器由命令行传入，本机为D:/isaac-p2p/Scripts/python.exe。没有重装Isaac或修改其依赖。

基础checkpoint来自获授权既有D:/P2P_RUN目录，SHA256=7e61015dad660430ab07bab4f715c90c6f76b84cc358da6be81319a6aee09990。权重不提交Git。WSL仅作探测，未作为物理验收环境。

两平台各自从配置核验120Hz物理、60Hz控制；不同机器人/支撑/渲染的结果分别保存。性能benchmark关闭相机/逐步日志，与带媒体轨迹不可直接比较。

Origin doctor通过注册检查，但实际origin-smoke失败于origin_activation_cleanup_failed（启动与清理阶段均origin_instance_start_failed）。未重试或改注册表；按用户授权回退Matplotlib导出。无可交付的本次Origin工程，历史opju未冒充新产出。
