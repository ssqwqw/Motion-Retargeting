#!/usr/bin/env python3
"""
将HMR4D结果导出为机器人控制格式
支持多种输出格式用于人形机器人姿态重映射
"""
import torch
import numpy as np
import json
import argparse
from pathlib import Path
from scipy.spatial.transform import Rotation as R


def axis_angle_to_quaternion(axis_angle):
    """
    将axis-angle转换为四元数 (适用于机器人控制)
    Args:
        axis_angle: (N, 3) axis-angle格式
    Returns:
        quaternion: (N, 4) [w, x, y, z]格式
    """
    if isinstance(axis_angle, torch.Tensor):
        axis_angle = axis_angle.cpu().numpy()
    
    angle = np.linalg.norm(axis_angle, axis=-1, keepdims=True)
    angle = np.where(angle < 1e-8, 1e-8, angle)  # 避免除零
    axis = axis_angle / angle
    
    half_angle = angle / 2
    qw = np.cos(half_angle).squeeze()
    qxyz = axis * np.sin(half_angle)
    
    quaternion = np.concatenate([qw[..., None], qxyz], axis=-1)
    return quaternion


def axis_angle_to_rotation_matrix(axis_angle):
    """
    将axis-angle转换为旋转矩阵
    Args:
        axis_angle: (N, 3) axis-angle格式
    Returns:
        rotation_matrix: (N, 3, 3)
    """
    if isinstance(axis_angle, torch.Tensor):
        axis_angle = axis_angle.cpu().numpy()
    
    rot = R.from_rotvec(axis_angle)
    return rot.as_matrix()


def axis_angle_to_euler(axis_angle, seq='XYZ'):
    """
    将axis-angle转换为欧拉角
    Args:
        axis_angle: (N, 3) axis-angle格式
        seq: 欧拉角序列 ('XYZ', 'ZYX', 等)
    Returns:
        euler: (N, 3) 欧拉角 (弧度)
    """
    if isinstance(axis_angle, torch.Tensor):
        axis_angle = axis_angle.cpu().numpy()
    
    rot = R.from_rotvec(axis_angle)
    return rot.as_euler(seq, degrees=False)


# SMPL关节映射 (21个身体关节)
SMPL_JOINT_NAMES = [
    "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot",
    "right_foot", "neck", "left_collar", "right_collar", "head",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist"
]


def export_to_json(results, output_path, frame_rate=30):
    """导出为JSON格式 (通用格式)"""
    smpl_params = results["smpl_params_global"]
    
    # 准备数据
    body_pose = smpl_params["body_pose"]  # (F, 63)
    global_orient = smpl_params["global_orient"]  # (F, 3)
    transl = smpl_params["transl"]  # (F, 3)
    betas = smpl_params["betas"]  # (F, 10)
    
    if isinstance(body_pose, torch.Tensor):
        body_pose = body_pose.cpu().numpy()
        global_orient = global_orient.cpu().numpy()
        transl = transl.cpu().numpy()
        betas = betas.cpu().numpy()
    
    num_frames = body_pose.shape[0]
    body_pose_reshaped = body_pose.reshape(num_frames, 21, 3)
    
    # 构建JSON数据
    data = {
        "metadata": {
            "format": "SMPL",
            "num_frames": int(num_frames),
            "frame_rate": frame_rate,
            "duration": num_frames / frame_rate,
            "num_joints": 21,
            "joint_names": SMPL_JOINT_NAMES,
            "rotation_format": "axis_angle",  # 或者 "quaternion", "euler"
        },
        "frames": []
    }
    
    for frame_idx in range(num_frames):
        frame_data = {
            "frame": int(frame_idx),
            "timestamp": frame_idx / frame_rate,
            "root": {
                "position": transl[frame_idx].tolist(),  # [x, y, z]
                "orientation": global_orient[frame_idx].tolist(),  # axis-angle
            },
            "body_shape": betas[frame_idx].tolist(),
            "joints": {}
        }
        
        # 添加每个关节的旋转
        for joint_idx, joint_name in enumerate(SMPL_JOINT_NAMES):
            frame_data["joints"][joint_name] = {
                "rotation": body_pose_reshaped[frame_idx, joint_idx].tolist()
            }
        
        data["frames"].append(frame_data)
    
    # 保存JSON
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"✓ 导出JSON格式: {output_path}")
    print(f"  包含 {num_frames} 帧数据")


def export_to_numpy(results, output_path):
    """导出为numpy格式 (.npz)"""
    smpl_params = results["smpl_params_global"]
    
    # 转换为numpy
    data_dict = {}
    for key, value in smpl_params.items():
        if isinstance(value, torch.Tensor):
            data_dict[key] = value.cpu().numpy()
        else:
            data_dict[key] = value
    
    # 添加相机参数
    if "K_fullimg" in results:
        data_dict["K"] = results["K_fullimg"].cpu().numpy()
    
    # 保存
    np.savez(output_path, **data_dict)
    print(f"✓ 导出Numpy格式: {output_path}")


def export_to_quaternion_format(results, output_path, frame_rate=30):
    """导出为四元数格式 (常用于机器人控制)"""
    smpl_params = results["smpl_params_global"]
    
    body_pose = smpl_params["body_pose"]  # (F, 63)
    global_orient = smpl_params["global_orient"]  # (F, 3)
    transl = smpl_params["transl"]  # (F, 3)
    
    if isinstance(body_pose, torch.Tensor):
        body_pose = body_pose.cpu().numpy()
        global_orient = global_orient.cpu().numpy()
        transl = transl.cpu().numpy()
    
    num_frames = body_pose.shape[0]
    body_pose_reshaped = body_pose.reshape(num_frames, 21, 3)
    
    # 转换为四元数
    body_pose_quat = np.zeros((num_frames, 21, 4))
    for i in range(num_frames):
        for j in range(21):
            body_pose_quat[i, j] = axis_angle_to_quaternion(
                body_pose_reshaped[i, j:j+1]
            )[0]
    
    global_orient_quat = axis_angle_to_quaternion(global_orient)
    
    # 构建数据
    data = {
        "metadata": {
            "format": "quaternion",
            "num_frames": int(num_frames),
            "frame_rate": frame_rate,
            "joint_names": SMPL_JOINT_NAMES,
        },
        "frames": []
    }
    
    for frame_idx in range(num_frames):
        frame_data = {
            "frame": int(frame_idx),
            "root_position": transl[frame_idx].tolist(),
            "root_orientation": global_orient_quat[frame_idx].tolist(),  # [w,x,y,z]
            "joint_orientations": {}
        }
        
        for joint_idx, joint_name in enumerate(SMPL_JOINT_NAMES):
            frame_data["joint_orientations"][joint_name] = \
                body_pose_quat[frame_idx, joint_idx].tolist()
        
        data["frames"].append(frame_data)
    
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"✓ 导出四元数格式: {output_path}")


def export_simplified_robot_format(results, output_path, selected_joints=None):
    """
    导出简化的机器人格式 (仅包含关键关节)
    
    Args:
        selected_joints: 要导出的关节索引列表，如果为None则使用默认关键关节
    """
    # 默认关键关节 (可根据具体机器人调整)
    if selected_joints is None:
        # 典型人形机器人的关键关节
        selected_joints = {
            "left_hip": 0,
            "right_hip": 1,
            "left_knee": 3,
            "right_knee": 4,
            "left_ankle": 6,
            "right_ankle": 7,
            "neck": 11,
            "head": 14,
            "left_shoulder": 15,
            "right_shoulder": 16,
            "left_elbow": 17,
            "right_elbow": 18,
        }
    
    smpl_params = results["smpl_params_global"]
    body_pose = smpl_params["body_pose"]
    transl = smpl_params["transl"]
    
    if isinstance(body_pose, torch.Tensor):
        body_pose = body_pose.cpu().numpy()
        transl = transl.cpu().numpy()
    
    num_frames = body_pose.shape[0]
    body_pose_reshaped = body_pose.reshape(num_frames, 21, 3)
    
    # 转换为欧拉角 (度数)
    data = {
        "metadata": {
            "format": "simplified_robot",
            "num_frames": num_frames,
            "rotation_unit": "degrees",
            "position_unit": "meters",
            "joints": list(selected_joints.keys())
        },
        "trajectory": []
    }
    
    for frame_idx in range(num_frames):
        frame_data = {
            "frame": frame_idx,
            "root_position": transl[frame_idx].tolist(),
            "joints": {}
        }
        
        for joint_name, joint_idx in selected_joints.items():
            euler = axis_angle_to_euler(
                body_pose_reshaped[frame_idx, joint_idx:joint_idx+1]
            )[0]
            frame_data["joints"][joint_name] = np.degrees(euler).tolist()
        
        data["trajectory"].append(frame_data)
    
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"✓ 导出简化机器人格式: {output_path}")
    print(f"  包含 {len(selected_joints)} 个关键关节")


def print_robot_mapping_guide():
    """打印机器人映射指南"""
    print("\n" + "="*60)
    print("机器人姿态映射指南")
    print("="*60)
    print("""
1. SMPL模型关节结构:
   - 21个身体关节 (不包括手指)
   - 旋转格式: axis-angle (可转换为四元数/欧拉角/旋转矩阵)
   - 位置: 全局3D坐标 (米)

2. 映射到机器人的步骤:
   a) 选择需要的关节 (根据机器人自由度)
   b) 转换旋转格式 (匹配机器人控制接口)
   c) 调整坐标系 (SMPL vs 机器人坐标系)
   d) 缩放和偏移 (匹配机器人尺寸)

3. 关键关节对应关系:
   - 髋关节: left_hip (0), right_hip (1)
   - 膝关节: left_knee (3), right_knee (4)
   - 踝关节: left_ankle (6), right_ankle (7)
   - 肩关节: left_shoulder (15), right_shoulder (16)
   - 肘关节: left_elbow (17), right_elbow (18)
   - 腕关节: left_wrist (19), right_wrist (20)

4. 常见机器人平台:
   - Unitree (G1, H1): 需要转换为关节角度
   - NAO/Pepper: 使用欧拉角
   - Atlas/Spot: 使用四元数
   - 自定义平台: 根据控制接口选择格式

5. 注意事项:
   - 检查关节角度限制
   - 添加平滑滤波避免抖动
   - 考虑机器人动力学约束
   - 进行碰撞检测
""")


def main():
    parser = argparse.ArgumentParser(
        description="将HMR4D结果转换为机器人控制格式"
    )
    parser.add_argument("result_path", type=str,
                       help="hmr4d_results.pt文件路径")
    parser.add_argument("-o", "--output_dir", type=str, default=None,
                       help="输出目录 (默认与输入文件同目录)")
    parser.add_argument("--format", type=str, 
                       choices=["all", "json", "numpy", "quaternion", "robot"],
                       default="all",
                       help="输出格式")
    parser.add_argument("--fps", type=int, default=30,
                       help="帧率 (默认30)")
    parser.add_argument("--guide", action="store_true",
                       help="显示机器人映射指南")
    
    args = parser.parse_args()
    
    if args.guide:
        print_robot_mapping_guide()
        return
    
    # 加载结果
    result_path = Path(args.result_path)
    if not result_path.exists():
        print(f"错误: 文件不存在 {result_path}")
        return
    
    print(f"\n加载文件: {result_path}")
    results = torch.load(result_path)
    
    # 设置输出目录
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = result_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    base_name = result_path.stem
    
    # 导出不同格式
    print(f"\n导出格式: {args.format}")
    print("-" * 60)
    
    if args.format in ["all", "json"]:
        output_path = output_dir / f"{base_name}_motion.json"
        export_to_json(results, output_path, args.fps)
    
    if args.format in ["all", "numpy"]:
        output_path = output_dir / f"{base_name}_motion.npz"
        export_to_numpy(results, output_path)
    
    if args.format in ["all", "quaternion"]:
        output_path = output_dir / f"{base_name}_quaternion.json"
        export_to_quaternion_format(results, output_path, args.fps)
    
    if args.format in ["all", "robot"]:
        output_path = output_dir / f"{base_name}_robot_simplified.json"
        export_simplified_robot_format(results, output_path)
    
    print("\n" + "="*60)
    print("导出完成!")
    print("="*60)
    print(f"\n使用 --guide 参数查看机器人映射指南")


if __name__ == "__main__":
    main()

