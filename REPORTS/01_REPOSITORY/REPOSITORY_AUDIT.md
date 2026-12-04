# 仓库核查（2026-12-05，Asia/Shanghai）
远端为 Hengos11/DexManip。fetch 后 main=a8f84f11fca250c25b66252a9e1f49f77f13e1de，play2perfect=255b36f34c3c2245a6bb5f9a90a75fdf85fde0f7，FR3 desktop=ad6e09e8fa551104969e27f3ea3e6763b3229fe1，duo assets=d973fe80ad1d202d4a4de88a6f4cbf2987866251。

原目录 main 停留于7066959，包含eval_offline、precise_assembly_env、scene_utils、Linux安装脚本的未提交修改及备份。原目录未作reset/clean/stash，所有工作在独立worktree、tu/week5-contact-pair-reward分支完成。未合并或改写他人PR。

PR #8已合并；#3/#6关闭；#5开放且base为chen/fr3-duo-wave-assets；#9开放且与本任务无关。已通过Git现有credential helper在进程内供gh复用授权，不写入Token。系统PATH无gh，临时使用官方GitHub CLI便携版本。

main已有Week4接触接口、18维残差Actor、140维基础策略。R2新增过载模块尚在255b36f，按文件/函数移植必要改动，没有merge整个队友分支。FR3依赖单独归档到ignored runs目录，个人PR仅含适配器和入口。

已发现并修复Windows autocrlf改变冻结protocol/URDF字节的问题：新增精确.gitattributes规则并恢复相同Git blob字节，未修改冻结SHA和成功阈值。全套旧release校验随回归执行。
