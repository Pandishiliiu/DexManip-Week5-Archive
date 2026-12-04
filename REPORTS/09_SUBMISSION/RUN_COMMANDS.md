# 复现命令
在仓库根目录，SIM_PY指向已有Isaac Python，BASE指向授权基础权重；命令不要使用系统Python 3.13启动Sim。

```powershell
& $SIM_PY -m pytest play2perfect/tests -q
& $SIM_PY play2perfect/scripts/run_week5_contact.py --checkpoint $BASE --output play2perfect/runs/week5/kuka_fault_final --steps 100 --num-envs 2 --faults
& $SIM_PY play2perfect/scripts/run_week5_contact.py --checkpoint $BASE --output play2perfect/runs/week5/kuka_mask_frozen_reproduce --steps 240 --num-envs 1 --repeats 3 --initial-state-index 0
& $SIM_PY play2perfect/scripts/run_week5_contact.py --checkpoint $BASE --output play2perfect/runs/week5/kuka_benchmark_telemetry_reproduce --steps 80 --num-envs 1 --benchmark --initial-state-index 0
& $SIM_PY play2perfect/scripts/run_week5_contact.py --checkpoint $BASE --output play2perfect/runs/week5/kuka_frozen_final --steps 600 --num-envs 1 --initial-state-index 0 --record
```

FR3依赖单独checkout/解包origin/chen/week5-desktop-scene的ad6e09e，DEP指向其中play2perfect目录。只需现有团队场景，不复制到个人Git改动：

```powershell
& $SIM_PY play2perfect/scripts/run_week5_fr3.py --dependency-root $DEP --headless --kit_args='--/app/vulkan=false' --resets 1 --arm-gravity-compensation --peg-payload-compensation --object-pose-feedback --peg-contact-diagnostic --pair-faults --approach-plan "$DEP/docs/week5/evidence/handoff_review_20261203/release_load_transfer.json" --candidate native_right_training_seed_0 --left-support-plan "$DEP/docs/week5/evidence/controller_integration_20261201/plans/left_closure_proposal_005/proposal.json" --output play2perfect/runs/week5/fr3_final
```

记录视频时另加--enable_cameras --record，需要PATH已有ffmpeg；本次使用已有imageio-ffmpeg捆绑可执行文件的临时副本。完整实际命令及退出状态见运行目录/执行清单。

成功/自然掉落的录像证据来自执行commit af6a8a8的600步连续记录（它在首次done后继续记录后续episode）；后来的入口会在指定冻结起点的首次done停止。最终版本已另跑kuka_success_verified_final，234步完整成功。CORE_VERSION_VERIFICATION.json证明两者核心接触/奖励源文件SHA逐一相同；不得把旧入口日志说成最终入口的600步结果。

完整图表和验收表自动生成：

```powershell
& $SIM_PY tools/analyze_week5_contact.py --runs play2perfect/runs/week5 --report reports/week5_contact
& $SIM_PY tools/compare_week5_contact_encodings.py --run play2perfect/runs/week5/kuka_mask_frozen_final --report reports/week5_contact
& $SIM_PY tools/audit_week5_evidence.py --runs play2perfect/runs/week5 --report reports/week5_contact
```

自然失败分类依据实际对象高度与done、成功标志；该早期记录器未保存内部具体done枚举，不能声称已核验某个特定终止分支。FR3控制包络停止则有明确原始错误及terminal_event。
