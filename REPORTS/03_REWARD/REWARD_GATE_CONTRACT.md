# 奖励门控契约
沿用团队_successes与_num_insertion_goals：KUKA仅stage==final_stage时允许peg_socket两项过载。未新增任务阶段机。FR3仅把既有insert/insert_hold标签映射到同一函数用于诊断；其任务最终成功尚未被团队冻结。

总项：configured AND correct_contact_pair AND final_insert_stage AND force_valid AND age<=0.1s AND finite(norm(force))。
侧向项另需direction_valid、有限单位实时插接轴。axis_w=quat_apply(live_socket_quat, normalized insertion_direction)。F_lateral=F-(F·axis)axis。只有模长时不能计算侧向项。

excess=max(load/limit-1,0)，正式PPO penalty=-reward_scale*overload_weight*excess。R2默认limit=[10,5] N，weight=0.001，reward_scale=1000；仅接口实验配置，非验证的安全阈值。无可信来源元数据时overload_sample默认全部关闭。真实有效零力：eligible=True、excess=0；缺测：eligible=False。

既有step_env还与动作前active相与，避免首次接触归给未激活动作。R1、R2保持同一18维Actor观测、同一140维基础策略及SAPG列，不以reward profile追加观测。冻结权重与归一化state，验收前后哈希比较。

右指—peg、左指—socket目前没有直接正奖励，只作观测/诊断。peg—socket只产生超限负惩罚，不因接触出现加分。卡滞、推走socket或维持大力无法通过新项获益；原pose恢复项仍可能在偏离/恢复循环中产生局部正分，不能把它等同插入成功。成功仍按原实时socket目标与保持/撤手判据，未降低阈值。

relative=T_world_socket^-1*T_world_peg；记录实时相对位置/姿态、socket位移和阶段。禁止用固定世界socket初始姿态冒充当前插入进度。
