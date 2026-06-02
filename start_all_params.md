# start_all.sh 参数详解

## 命令格式

```bash
bash start_all.sh [sim|robot] [episode_duration] [init_pose] [settle_time] [use_offset] [enable_settle] \
                  [acq_offset_j5] [infer_offset_j5] [acq_offset_j6] [infer_offset_j6] \
                  [action_joint] [action_offset_rad] [enable_rtc] \
                  [rtc_exec_horizon] [rtc_max_guidance] [rtc_schedule]
```

---

## 参数说明

### 1. mode `[sim|robot]`
- **默认**: `sim`
- `sim`: RViz 仿真模式，ROS_DOMAIN_ID=0
- `robot`: 真机模式，ROS_DOMAIN_ID=71

### 2. episode_duration
- **默认**: `20.0`
- 每次执行的时长（秒），`0` 表示无限
- 超时后 bridge 自动停止下发动作，episode 结束

### 3. init_pose
- **默认**: 空（使用模型首次推理结果作为初始姿态）
- 逗号分隔的关节角度，单位**度**，支持两种格式：
  - 7 个值：只指定左臂，右臂使用默认位姿
  - 14 个值：同时指定双臂
- 示例: `"-90,70,-70,90,-20,-30,-20,105,50,50,115,85,-40,-55"`
- **真机建议指定此参数**，避免模型首次输出的位姿与当前姿态差距过大

### 4. settle_time
- **默认**: `3.0`
- settle 阶段时长（秒）。settle 期内 bridge 不从模型 replan，只以平滑速率将手臂从当前位姿移动到 `init_pose`

### 5. use_offset
- **默认**: `1`
- `1`: 启用 action rebase offset。以 `init_pose` 为基准，计算模型第一次输出与目标的偏移量，后续所有 action 都加上这个偏移
- `0`: 原始模型输出，不加偏移
- 作用：让模型轨迹围绕用户指定的初始位姿展开，而不是训练数据里的位姿

### 6. enable_settle
- **默认**: `1`
- `1`: 正常执行 settle 阶段
- `0`: 跳过 settle，warmup 后直接开始推理

---

## 观测偏置参数 (Observation Bias)

### 7. acq_offset_j5
### 8. infer_offset_j5
### 9. acq_offset_j6
### 10. infer_offset_j6

- **默认**: `0.0`（单位：弧度）
- 对特定关节的**观测值**加偏置
- `acq`: 在收到 ROS joint state 时加（影响 `_last_state` 记录值和日志显示）
- `infer`: 在发送给模型前加（影响模型看到的关节角）
- **模型实际看到的 = 真实值 + acq + infer**
- 例如 `acq=-0.05, infer=0.0`：模型看到真实值 -0.05 rad，以为关节比实际低 3°

> **注意**: 经测试，模型对观测偏置非常鲁棒，即使加 0.3 rad (17°) 偏置，模型输出几乎不变。不推荐用此方式改变行为。

---

## 动作偏置参数 (Action Bias)

### 11. action_joint
- **默认**: `-1`（禁用）
- 要加偏置的关节索引（0-13），索引对应：
  - `0`: 左臂关节 1
  - `1`: 左臂关节 2
  - `2`: 左臂关节 3
  - `3`: 左臂关节 4
  - `4`: 左臂关节 5
  - `5`: 左臂关节 6
  - `6`: 左臂关节 7
  - `7-13`: 右臂关节 1-7

### 12. action_offset_rad
- **默认**: `0.0`（单位：弧度，正=关节角增大，负=关节角减小）
- 直接加到模型输出上的偏移量
- 对 j6: `-0.05 rad ≈ -2.9°` → 末端下压约 **8.5mm**
- **有效范围建议**: -0.3 ~ +0.3 rad，过大会触发限位

---

## RTC 参数 (Real-Time Chunking)

### 13. enable_rtc
- **默认**: `1`
- `1`: 启用 RTC guidance，denoise 过程中将新 chunk 前缀拉向旧 chunk 尾部
- `0`: 关闭 RTC，chunk 独立推理

### 14. rtc_exec_horizon
- **默认**: `10`
- 每个 chunk 前 N 步执行 prefix guidance blending
- 值越大，新旧 chunk 过渡越平滑，但新 chunk 的上半段受旧 chunk 约束越强
- 推荐范围: 5-25

### 15. rtc_max_guidance
- **默认**: `10.0`
- 最大引导权重上限，控制 blending 力度
- `tau = 1 - timestep_norm`, `c = (1-tau)/tau`, `guidance_weight = min(c, max_guidance_weight)`
- 值越大，新 chunk 越强地被拉向旧 chunk
- 推荐范围: 5.0-50.0
- 调太高可能导致动作"卡住"不跟随模型

### 16. rtc_schedule
- **默认**: `LINEAR`
- 权重衰减曲线，控制前缀各步的 blending 强度
- `LINEAR`: 权重从 1 线性衰减到 0（平滑过渡）
- `EXP`: 指数衰减，更快放开新 chunk
- `ONES`: 所有步权重为 1（最强约束）
- `ZEROS`: 后续步权重为 0（只约束 inference_delay 前的步）

---

## 推荐配置

### 仿真测试
```bash
bash start_all.sh sim 20.0 "" 0 0 0 0 0 0 0 -1 0 1
```

### 仿真 + joint6 下压
```bash
bash start_all.sh sim 20.0 "" 0 0 0 0 0 0 0 5 -0.05 1
```

### 真机（安全配置）
```bash
bash start_all.sh robot 30.0 "-90,70,-70,90,-20,-30,-20" 5 1 1 0 0 0 0 -1 0 1
```

### 真机 + joint6 下压 + 强 RTC
```bash
bash start_all.sh robot 30.0 "-90,70,-70,90,-20,-30,-20" 5 1 1 0 0 0 0 5 -0.05 1 20 20.0 EXP
```
