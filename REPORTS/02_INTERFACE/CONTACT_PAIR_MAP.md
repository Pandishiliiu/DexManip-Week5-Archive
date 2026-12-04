# 接触对映射
实际路径在每次result.json的pair_map或peg_contact_diagnostic.pair_adapter可追溯；以下为本次已检查USD身份。

| pair | 被测刚体 | 过滤目标 | shape/符号 | 消费 |
|---|---|---|---|---|
| FR3 right_hand_peg | /World/Peg/lpeg_matchedmass | /World/Robot/right_{thumb,index,middle,ring,pinky}_DP及URDF中有碰撞的刚体后代（含elastomer） | 原[N,1,M,3]按五指分组求和；力作用于peg | 五指mask/连续量诊断 |
| FR3 left_hand_socket | /World/Socket/hole | /World/Robot/left_*_DP及有碰撞刚体后代 | 原[N,1,M,3]→[N,1,5,3]；力作用于socket | 五指持座诊断；不等同整只手支撑反力 |
| FR3 peg_socket | /World/Peg/lpeg_matchedmass | /World/Socket/hole | 原peg传感器最后一个过滤项；作用于peg | 既有R2函数诊断、原load-transfer有效性 |
| KUKA peg_socket | /World/envs/env_.*/Hole/hole | /World/envs/env_.*/Object/lpeg_matchedmass | [N,1,1,3]→slot0；作用于socket | 正式R2过载惩罚、正式ReferenceController激活门控 |
| KUKA legacy_left_hand_peg | 已有Robot左手五个DP刚体 | 已有Object peg | 既有[N,1,5,3] | 原Week4接口，保持语义 |

名字来自实际URDF与UsdPhysics.RigidBodyAPI交叉检查。任一DP歧义或不存在立即报错；软垫通过URDF父子图归组，不按机器人商品名猜测。FR3对Socket显式启用ContactReport API。

当前Isaac Lab 2.3.2 ContactSensorData.force_matrix_w源码定义为world-frame filtered NORMAL contact forces，shape (N,B,M,3)。B=1；M是目标数。单位N；update_period=0，读取完成子步后的data；本次physics_dt=1/120s、decimation=2（独立从各平台运行配置核验）。

统一接口不称其为含摩擦的总接触wrench。FR3原peg_contact_diagnostic.jsonl另存PhysX法向/摩擦接触点和关于peg COM的力矩、容量检查及矩阵重建误差。它们没有混入上述normal overload输入。左手指尖过滤力也不包含掌面全部支撑、底座弹簧外加wrench。
