# 图表与数据完整性
核心结论：明确物体身份、阶段与有效性决定何时允许消费接触，接触本身不等于任务成功。采用同步时序网格：五指mask→三类pair→连续量→valid/age→实时socket相对几何→socket位移→法向载荷/阈值→实际或诊断reward。竖线标阶段，阴影标实际链路故障注入，成功/失败均保留。

全部量来自本次原始JSONL，无平滑、插值、失败删除。各episode分别绘图，不拼接成一条成功轨迹；不可用右手KUKA/FR3训练reward/contact_pos明确标注。世界力是法向向量合量，非完整wrench。图为工程验证报告，不宣称Nature投稿完稿。

Matplotlib单一绘图后端，PNG 300dpi及可编辑SVG/PDF；文本>=5pt。性能图n=3配对重复，点线显示各次、误差条为样本标准差，无显著性检验。归一化/敏感性变换定义在对应CSV与README。运行源、日志与文件SHA可追溯至执行清单。

关键帧是实际RTX相机图像，未重绘；成功近终帧相对终止提前0.0667s，精确时间写在SUCCESS_RECEIPT.json。FR3的frames.json把frame、episode、sim_time与原视频对齐；完整MP4留本地实验目录，不提交Git。
