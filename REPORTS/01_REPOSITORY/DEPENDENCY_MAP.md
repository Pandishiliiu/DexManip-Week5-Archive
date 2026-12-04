# 依赖图
- origin/main a8f84f1 → 本人Week5分支。保留main路径重定位、单起点选择和跨环境碰撞隔离修复。
- origin/play2perfect 255b36f → 必要R2来源：overload.py、eval_loads.py、ppo.py、run.py的R2参数与环境钩子、test_r2_overload.py。原作者奖励设计不归为本人新增PPO。
- origin/chen/week5-desktop-scene ad6e09e → 外置场景依赖：evaluation/week5、fr3_duo_wave_bundle、已有开发计划、任务阶段与几何判据。run_week5_fr3仅插入一个已检查的phase传递钩子；运行器原文和执行文本分别哈希。
- Week4 contact_features.py原样复用 → contact_pairs.py → SpringSocketEnv → ReferenceController/既有R2 step_env。
- FR3原PegContactDiagnostic + socket过滤传感器 → 同一ContactPairBuffer → R2函数诊断及既有load-transfer有效性门控。

PR base=main，FR3能力属于可选的未合入依赖，复现必须提供该依赖目录。未把完整FR3分支或其历史媒体提交为个人新增内容。FR3没有已接入的正式PPO Actor；旧平台承担正式R1/R2接口消费验证。
