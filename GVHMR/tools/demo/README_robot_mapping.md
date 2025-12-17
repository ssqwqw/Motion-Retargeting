# HMR4D 姿态映射到人形机器人

本目录包含两个工具脚本，用于分析HMR4D输出并将其转换为机器人控制格式。

## 工具脚本

### 1. `inspect_results.py` - 查看和分析结果

查看`hmr4d_results.pt`文件中的所有参数信息。

**基础用法:**
```bash
python tools/demo/inspect_results.py outputs/demo/8-13-5/hmr4d_results.pt
```

**详细分析模式:**
```bash
python tools/demo/inspect_results.py outputs/demo/8-13-5/hmr4d_results.pt -v
```

**输出信息包括:**
- ✓ SMPL模型参数 (姿态、形状、位置)
- ✓ 相机内参
- ✓ 运动统计 (移动距离、速度等)
- ✓ 关节角度分析
- ✓ 数据维度和格式说明

### 2. `export_to_robot.py` - 导出为机器人格式

将SMPL参数转换为适合机器人控制的格式。

**导出所有格式:**
```bash
python tools/demo/export_to_robot.py outputs/demo/8-13-5/hmr4d_results.pt
```

**导出特定格式:**
```bash
# JSON格式 (通用)
python tools/demo/export_to_robot.py outputs/demo/8-13-5/hmr4d_results.pt --format json

# Numpy格式 (Python处理)
python tools/demo/export_to_robot.py outputs/demo/8-13-5/hmr4d_results.pt --format numpy

# 四元数格式 (机器人常用)
python tools/demo/export_to_robot.py outputs/demo/8-13-5/hmr4d_results.pt --format quaternion

# 简化版 (仅关键关节)
python tools/demo/export_to_robot.py outputs/demo/8-13-5/hmr4d_results.pt --format robot
```

**查看机器人映射指南:**
```bash
python tools/demo/export_to_robot.py --guide outputs/demo/8-13-5/hmr4d_results.pt
```

## 输出格式说明

### 1. JSON格式 (`*_motion.json`)
- 完整的SMPL参数
- 每帧包含21个关节的旋转
- axis-angle格式
- 适合通用处理和可视化

### 2. Numpy格式 (`*_motion.npz`)
- 原始numpy数组
- 适合Python数值计算
- 包含所有参数

### 3. 四元数格式 (`*_quaternion.json`)
- 关节旋转转换为四元数 [w, x, y, z]
- 适合Unity、ROS等机器人平台
- 避免万向节死锁问题

### 4. 简化机器人格式 (`*_robot_simplified.json`)
- 仅包含关键关节 (12个)
- 欧拉角格式 (度数)
- 适合自由度较少的机器人

## SMPL关节结构

SMPL模型包含21个身体关节:

```
0:  left_hip          左髋      11: neck            颈部
1:  right_hip         右髋      12: left_collar     左锁骨  
2:  spine1            脊柱1     13: right_collar    右锁骨
3:  left_knee         左膝      14: head            头部
4:  right_knee        右膝      15: left_shoulder   左肩
5:  spine2            脊柱2     16: right_shoulder  右肩
6:  left_ankle        左踝      17: left_elbow      左肘
7:  right_ankle       右踝      18: right_elbow     右肘
8:  spine3            脊柱3     19: left_wrist      左腕
9:  left_foot         左脚      20: right_wrist     右腕
10: right_foot        右脚
```

## 映射到机器人的步骤

### 1. 分析数据
```bash
python tools/demo/inspect_results.py outputs/demo/YOUR_VIDEO/hmr4d_results.pt -v
```

### 2. 导出合适的格式
```bash
python tools/demo/export_to_robot.py outputs/demo/YOUR_VIDEO/hmr4d_results.pt --format quaternion
```

### 3. 在您的机器人控制代码中加载

**Python示例:**
```python
import json
import numpy as np

# 加载四元数格式
with open('hmr4d_results_quaternion.json') as f:
    data = json.load(f)

# 遍历每一帧
for frame in data['frames']:
    frame_idx = frame['frame']
    root_pos = np.array(frame['root_position'])
    root_quat = np.array(frame['root_orientation'])  # [w,x,y,z]
    
    # 获取关节旋转
    left_shoulder_quat = np.array(
        frame['joint_orientations']['left_shoulder']
    )
    
    # 发送到机器人控制器
    # robot.set_joint_rotation('left_shoulder', left_shoulder_quat)
    # ...
```

**加载简化格式:**
```python
with open('hmr4d_results_robot_simplified.json') as f:
    data = json.load(f)

for frame in data['trajectory']:
    joints = frame['joints']
    # 欧拉角 (度数)
    left_shoulder_euler = joints['left_shoulder']  # [rx, ry, rz]
```

## 注意事项

1. **坐标系转换**: SMPL使用Y轴向上的坐标系，您可能需要转换到机器人的坐标系
2. **关节限制**: 检查并限制关节角度在机器人允许范围内
3. **缩放**: 根据机器人尺寸调整位置数据
4. **平滑**: 添加滤波避免抖动 (如移动平均、卡尔曼滤波)
5. **时间同步**: 注意帧率和机器人控制频率的匹配

## 常见机器人平台

### Unitree (G1, H1)
- 使用关节角度 (弧度或度数)
- 需要映射到特定关节名称
```bash
python tools/demo/export_to_robot.py path/to/results.pt --format robot
```

### ROS / ROS2
- 使用四元数格式
- 发布到`/joint_states`话题
```bash
python tools/demo/export_to_robot.py path/to/results.pt --format quaternion
```

### Unity / Unreal
- 使用四元数格式
- 导入为动画数据
```bash
python tools/demo/export_to_robot.py path/to/results.pt --format quaternion
```

## 示例工作流

```bash
# 1. 运行demo获取姿态估计
python tools/demo/demo.py --video=your_video.mp4 -s

# 2. 查看结果
python tools/demo/inspect_results.py outputs/demo/your_video/hmr4d_results.pt -v

# 3. 导出为机器人格式
python tools/demo/export_to_robot.py outputs/demo/your_video/hmr4d_results.pt

# 4. 在机器人上应用 (根据您的机器人平台编写加载脚本)
```

## 需要帮助？

如果您需要针对特定机器人平台的定制导出格式，可以修改`export_to_robot.py`中的导出函数。

