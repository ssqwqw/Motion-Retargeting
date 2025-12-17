# G1-Motion Retargeting - 运动重定向项目

一个完整的从视频到机器人运动的重定向系统，支持从单目视频中提取人体姿态并重定向到人形机器人。

## 📋 项目简介

本项目实现了一个完整的运动重定向流程，包括：
1. **GVHMR**: 从视频文件中进行人体姿态估计
2. **GMR**: 将姿态估计后的数据重定向到目标人形机器人（如Unitree G1）
3. **格式转换工具**: 将重定向后的数据转换为训练所需的格式

## 🏗️ 项目结构

```
Motion-Retargeting/
├── GVHMR/                          # 视频人体姿态估计模块
│   ├── tools/demo/                 # 演示脚本
│   └── hmr4d/                      # 核心模型代码
│
├── GMR/                            # 运动重定向模块
│   ├── general_motion_retargeting/ # 核心重定向算法
│   ├── scripts/                    # 转换脚本
│   └── assets/                     # 机器人模型资源
│
├── convert_pkl_to_npz_29dof.py    # PKL转NPZ格式转换工具（29自由度版本）
└── gvhmr_to_robot.py              # GVHMR到机器人的转换脚本
```

## 🚀 主要功能模块

### 1. GVHMR - 视频人体姿态估计

**GVHMR** (Gravity-View Human Motion Recovery) 是一个从单目视频中恢复世界坐标系下人体运动的系统。

**主要功能：**
- 从视频文件中提取人体姿态序列
- 支持世界坐标系下的运动恢复
- 输出SMPL-X格式的人体模型参数

**使用方法：**
```bash
cd GVHMR
python tools/demo/demo.py --video=path/to/video.mp4 -s
```

### 2. GMR - 运动重定向

**GMR** (General Motion Retargeting) 是一个通用的运动重定向系统，支持多种人形机器人。

**主要功能：**
- 将人体姿态数据重定向到目标机器人
- 支持多种机器人模型（Unitree G1, H1, 等）
- 支持多种输入格式（BVH, SMPL-X, GVHMR输出等）

**支持的机器人：**
- Unitree G1 (29自由度版本)
- Unitree H1
- 以及其他多种人形机器人

**使用方法：**
```bash
cd GMR
python scripts/gvhmr_to_robot.py --input=path/to/gvhmr_output.pkl --robot=unitree_g1
```

### 3. 格式转换工具

#### convert_pkl_to_npz_29dof.py

将重定向后的PKL格式文件转换为NPZ格式，用于Loco-MuJoCo训练。

**功能：**
- 支持29自由度G1机器人
- 自动处理四元数格式转换
- 生成完整的轨迹数据（qpos, qvel等）

**使用方法：**
```python
# 修改脚本中的输入输出路径
input_pkl = "path/to/input.pkl"
output_npz = "path/to/output.npz"
python convert_pkl_to_npz_29dof.py
```

## 📦 安装说明

### 1. 安装GVHMR

```bash
cd GVHMR
pip install -e .
# 或参考 GVHMR/docs/INSTALL.md 进行详细安装
```

### 2. 安装GMR

```bash
cd GMR
pip install -e .
```

### 3. 依赖要求

- Python >= 3.8
- PyTorch
- MuJoCo
- JAX (用于格式转换工具)
- 其他依赖请参考各子模块的requirements.txt

## 🔄 完整工作流程

### 步骤1: 视频到姿态估计

```bash
# 使用GVHMR从视频提取人体姿态
cd GVHMR
python tools/demo/demo.py --video=your_video.mp4 -s
# 输出: outputs/demo/your_video.pt
```

### 步骤2: 姿态重定向到机器人

```bash
# 使用GMR将GVHMR输出重定向到机器人
cd GMR
python scripts/gvhmr_to_robot.py \
    --input=../GVHMR/outputs/demo/your_video.pt \
    --robot=unitree_g1 \
    --output=output-gvhmr_to_robot2pkl/your_video.pkl
```

### 步骤3: 格式转换（可选）

```bash
# 将PKL转换为NPZ格式用于训练
python convert_pkl_to_npz_29dof.py
# 修改脚本中的输入输出路径
```

## 📝 使用示例

### 示例1: 完整流程

```bash
# 1. 视频姿态估计
cd GVHMR
python tools/demo/demo.py --video=../videos/unitree_g1_football.mp4 -s

# 2. 重定向到G1机器人
cd ../GMR
python scripts/gvhmr_to_robot.py \
    --input=../GVHMR/outputs/demo/unitree_g1_football.pt \
    --robot=unitree_g1 \
    --output=output-gvhmr_to_robot2pkl/football.pkl

# 3. 转换为训练格式
cd ..
python convert_pkl_to_npz_29dof.py
```

## 🤖 支持的机器人

- **Unitree G1** (29自由度版本) - 主要支持
- Unitree H1
- Unitree H1_2
- 以及其他GMR支持的机器人（见GMR/README.md）

## 📚 相关文档

- [GVHMR文档](GVHMR/README.md) - GVHMR详细使用说明
- [GMR文档](GMR/README.md) - GMR详细使用说明和API
- [GVHMR安装指南](GVHMR/docs/INSTALL.md) - GVHMR安装步骤

## 🔧 配置说明

### GMR IK配置

GMR使用IK配置文件来定义重定向参数，配置文件位于：
```
GMR/general_motion_retargeting/ik_configs/
```

例如，GVHMR到G1的配置：
- `smplx_to_g1.json` - SMPL-X到G1的重定向配置

### 29自由度G1配置

本项目特别支持29自由度版本的Unitree G1机器人，相关配置：
- XML文件路径需要在`convert_pkl_to_npz_29dof.py`中指定
- 默认路径：`/home/user/loco-mujoco/loco_mujoco/models/unitree_g1/g1_29dof.xml`

## ⚠️ 注意事项

1. **视频要求**: GVHMR需要输入视频文件，建议使用清晰的单目视频
2. **机器人模型**: 确保机器人模型文件（URDF/XML）已正确配置
3. **路径配置**: 使用转换工具时，请根据实际情况修改脚本中的路径
4. **依赖安装**: 确保所有依赖已正确安装，特别是MuJoCo和JAX

## 📄 许可证

- GVHMR: 请参考 [GVHMR/LICENSE](GVHMR/LICENSE)
- GMR: 请参考 [GMR/LICENSE](GMR/LICENSE)

## 🙏 致谢

本项目基于以下优秀开源项目：
- [GVHMR](https://github.com/zju3dv/GVHMR) - 视频人体姿态估计
- [GMR](https://github.com/YanjieZe/GMR) - 通用运动重定向

## 📧 联系方式

如有问题或建议，请提交Issue或联系项目维护者。

---

**注意**: 本项目整合了GVHMR和GMR两个模块，提供了一个完整的从视频到机器人运动的解决方案。

