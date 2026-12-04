# DexTaG 一页阅读记录
Han Yang et al., *DexTaG: Tactile-as-Guidance in Reinforcement Learning for Dexterous Manipulation*，[原文](https://arxiv.org/html/2609.33882)、[代码](https://github.com/UMass-Embodied-AGI/DexTaG)。本次核对本地MinerU已解析原文（SHA256 27da20310099eead5300117713840212167d22669f35b82da10d6061e2b1d44f），§III-B/公式1–3在p.4，§IV-A/Table I在p.5。稳定定位doc:27da203/tier:standard/page:4与page:5。

**研究问题。** 人类参考的手物几何有误差，单纯轨迹监督可能把机器人指尖约束在物体外，妨碍真实接触建立。触觉提供“哪些手指应接触”的直接监督。

**方法。** 公式(1)从示范触觉确定指尖gate，只对参考应接触指尖给予exp(-50 max(d,0))的接近奖励，接触前也有稠密反馈；它不是“任何真实接触都奖励”。公式(2)每张图独立除以max(1,图内峰值)，clip到[0,1]后开平方（Gamma=0.5）；公式(3)两张图用3×3、sigma=1高斯核平滑，L1误差转为exp(-4E)的相似度奖励。

**证据。** Table I是五个训练seed的轨迹完成比例，不是本组成功率。Marker pen：无触觉24.7±2.9%，仅接近度64.5±6.1%，完整方法87.5±4.0%；Hammer：27.6±0.1%、62.2±31.3%、76.8±27.7%。完整锤子方法一个seed未学会拾取，仅约27%完成，随机种子敏感性明显。论文reward消融保持相同Actor观测与训练日程；不能把其幅度迁移为我们的接触模块收益。

**本周工程映射。** contact_pairs.py复用实时物体对缓存；contact_mask区分接触状态，contact_value与force_w保留载荷信息；overload.py把身份、阶段、有效性与新鲜度并入gate；SpringSocketEnv._record_overload与ppo.step_env消费两项负惩罚。FR3适配器复用原阶段、法向矩阵及实时插接轴。本组没有人类参考触觉图，无须复制24×32图或套用其逐图峰值归一化。

**四个问题。** (1) peg_socket触发总法向合量/侧向超限负惩罚（KUKA正式R2；FR3仅同函数诊断）；(2) 右指—peg、左指—socket只作诊断，旧左指—peg保持原接口；(3) 真接触可能是卡口或推座，不能证明相对插入进度/保持/撤手成功；(4) MASK_VS_CONTINUOUS的同日志成对诊断与故障时序检验这一取舍：mask揭示建立/消失，固定尺度连续量揭示同mask下的力变化，过期/缺测则两者均禁用。只作诊断，没有等预算PPO训练或强化学习成功率提升结论。
