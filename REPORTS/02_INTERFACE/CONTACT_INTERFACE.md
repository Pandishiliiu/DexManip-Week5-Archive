# 统一接触接口
每个pair通过ContactPairBuffer复用一份Week4 ContactFeatureBuffer。pair顺序固定right_hand_peg、left_hand_socket、peg_socket；每项scalar shape=[N,1,5]，world force=[N,1,5,3]。peg_socket只使用slot0，其他slot configured=False。KUKA仅配置peg_socket，原左手—peg接口仍单独保留，绝不冒充右手。

| 字段 | dtype/shape | 单位/意义 | 生产者→消费者 |
|---|---|---|---|
| episode_id | int64 [N] | 分环境reset代数 | 原缓存→奖励/控制/日志 |
| env_id | int64 [N] | 批内环境索引 | adapter→日志 |
| robot_id,scene_version,support_mode | string | 场景上下文；FR3精确值另见effective_config | adapter/运行manifest→日志 |
| contact_pair_id,hand_side,finger_id | string/tuple/null | 物体对、左右手、五指顺序 | PairSpec→消费者 |
| measured_body,filtered_body | string/null | 实际测力刚体与目标组 | USD+URDF查询→身份检查 |
| contact_value,last_value | float32 [N,1,5] | N，法向向量合量的模长 | 原缓存→诊断/奖励 |
| contact_mask | bool [N,1,5] | 有效且value>0.1N；暂定诊断阈值 | 原缓存→诊断 |
| valid,force_valid,contact_valid | bool [N,1,5] | 已初始化、存在、有限、未过期 | 原缓存→独立pair门控 |
| force_w | float32 [N,1,5,3] | 世界系法向合力N，失效安全填零且valid=False | sensor→overload |
| direction_valid | bool [N,1,5] | 向量来源有效；侧向项另检验实时轴线 | adapter→overload |
| configured,available,initialized | bool [N,1,5] | 配置/采集/episode状态 | adapter/原缓存→门控 |
| sample_state | int8 [N,1,5] | 0未初始化、1缺失、2非有限、3新鲜、4过期 | 原缓存→诊断 |
| sample_time,last_update_s | float64 [N,1,5] | s，接口采集时间，非传感器内部时间戳 | producer→age计算 |
| consume_time | scalar tensor | s，当前消费时刻 | consumer→age计算 |
| age_s | float32 [N,1,5] | s，>0.1禁用；未初始化inf在JSON为null | 原缓存→门控 |
| contact_pos,friction_w,torque_w | null | 统一接口unavailable，不造零坐标/完整wrench | adapter→日志 |
| contact_pos_valid | bool [N,1,5] | 当前统一接口全部False | adapter→日志 |
| sim_time,control_step,physics_step | 运行日志标量 | s、计数 | env/FR3 runner→逐步日志 |

reset(env_ids)只清理指定环境的全部pair并递增episode_id；其他环境保持。上一episode批次不会刷新数值或时间；已有本episode新鲜数据时拒绝旧批次不等于清空有效数据。sampled=False保持旧值直到过期；present=False立即失效。真实零力是有效无接触，缺测填零不能成立有效性。

缓存核心无逐环境CPU循环。固定pair/finger循环在GPU张量上批处理；CPU转换仅用于实验日志。正式Actor观测不拼接新字段。FR3外层实验诊断保留原有同步/序列化开销，不把它作为核心GPU吞吐。
