# Week 5：接触配对、阶段门控与物理验证归档

个人私有完整归档。团队源码最终提交：`05a6f5832c2241a890a1273006b781225c5a3946`；[团队 PR #10](https://github.com/Hengos11/DexManip/pull/10)。本仓库保存本周代码、完整报告及所有本地生成图，完整原始日志和视频在 Release 全量附件中。

- [一页实验结果](REPORTS/09_SUBMISSION/RESULTS_ONE_PAGE.md)
- [任务矩阵与限制](REPORTS/00_STATUS/TASK_CHECKLIST.md)
- [DexTaG 一页阅读](REPORTS/08_PAPER/DEXTAG_ONE_PAGE.md)
- [接触接口](REPORTS/02_INTERFACE/CONTACT_INTERFACE.md)
- [实际消费](REPORTS/03_REWARD/REWARD_CONSUMPTION.md)
- [T01–T16验收表](REPORTS/04_TESTS/TEST_MATRIX.csv)
- [复现命令](REPORTS/09_SUBMISSION/RUN_COMMANDS.md)
- [版本与范围](PROVENANCE/UPLOAD_SCOPE.json)
- [完整文件哈希](UPLOAD_ARTIFACT_MANIFEST.json)

## 全量下载

[Week 5 完整结果 Release](https://github.com/Pandishiliiu/DexManip-Week5-Archive/releases/tag/week5-20261205)，下载 `Week5_Complete_Results_20261205.zip` 及 `SHA256SUMS.txt`。ZIP包含 CODE、全部 REPORTS、RAW_RUNS、逐次个人提交补丁和版本证据，保留失败和探索运行；未包含训练权重、Python环境、队友资产镜像、仿真缓存或工具二进制。原任务未制作PPT。

验证：46项回归、T01–T16物理链路验收通过；KUKA完成插入与撤手。FR3三类接触已实测，完整任务与正式PPO仍有团队依赖。新增处理实测吞吐下降30.1%，完整限制如实保留。

CODE为相对团队main的新增/修改文件快照。PROVENANCE中的累积补丁或个人提交序列可在所记录main基线上重建代码，不能直接把此归档目录当作完整仿真安装。所有原始报告和路径保留当时执行记录，不代表已在GitHub托管环境运行物理仿真。

[上传及远端SHA256核验收据](UPLOAD_RECEIPT.json)。
