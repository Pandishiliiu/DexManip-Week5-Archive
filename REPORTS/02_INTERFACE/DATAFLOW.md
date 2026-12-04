# 数据流与时序
KUKA：完成PhysX子步 → scene.update/lazy ContactSensor读取 → SpringSocketEnv._capture_contact → 故障注入钩子（原始矩阵另存）→ pair缓存 → 当前步_pre_reset R2门控与奖励extras。下一控制步ReferenceController.active_mask消费上一步采样并按当前时间advance；首次接触不能追溯归给此前未激活的动作。终止步快照在自动reset前保存。

FR3：现有run_desktop.phase → 唯一phase传递钩子 → 原PegContactDiagnostic采集与重建 → 相同pair缓存和R2函数诊断 → 同步JSONL。既有load transfer在下一物理子步使用上一子步summary；本适配器将peg_socket的有效性与原summary.valid相与，不改原补偿方程。无正式FR3 PPO reward或Actor接入声明。

每次run独立目录，不覆盖失败记录。执行commit与所有Python源文件SHA在结果中记录；FR3外置runner的原文与执行文本分别哈希。最终文档提交可能晚于执行commit，代码差异另存。
