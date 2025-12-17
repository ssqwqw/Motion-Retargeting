#!/usr/bin/env python3
"""
查看HMR4D结果文件的脚本
用于检查姿态估计结果、SMPL/X模型参数、3D姿态数据等
"""
import torch
import numpy as np
import argparse
from pathlib import Path


def print_tensor_info(name, tensor, indent=2):
    """打印tensor的详细信息"""
    prefix = " " * indent
    if isinstance(tensor, torch.Tensor):
        print(f"{prefix}{name}:")
        print(f"{prefix}  Shape: {tuple(tensor.shape)}")
        print(f"{prefix}  Dtype: {tensor.dtype}")
        print(f"{prefix}  Device: {tensor.device}")
        print(f"{prefix}  Range: [{tensor.min().item():.4f}, {tensor.max().item():.4f}]")
        print(f"{prefix}  Mean: {tensor.mean().item():.4f}, Std: {tensor.std().item():.4f}")
    elif isinstance(tensor, np.ndarray):
        print(f"{prefix}{name}:")
        print(f"{prefix}  Shape: {tuple(tensor.shape)}")
        print(f"{prefix}  Dtype: {tensor.dtype}")
        print(f"{prefix}  Range: [{tensor.min():.4f}, {tensor.max():.4f}]")
        print(f"{prefix}  Mean: {tensor.mean():.4f}, Std: {tensor.std():.4f}")
    else:
        print(f"{prefix}{name}: {type(tensor)}")


def print_smpl_params(smpl_params, title="SMPL Parameters"):
    """打印SMPL参数详细信息"""
    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")
    
    # SMPL参数说明
    param_descriptions = {
        "body_pose": "身体姿态 (21个关节的旋转, axis-angle格式)",
        "betas": "身体形状参数 (控制体型)",
        "global_orient": "全局旋转 (根关节旋转, axis-angle格式)",
        "transl": "全局平移 (3D位置)",
        "local_transl_vel": "局部平移速度",
    }
    
    for key, value in smpl_params.items():
        if key in param_descriptions:
            print(f"\n{key} - {param_descriptions[key]}")
        else:
            print(f"\n{key}")
        print_tensor_info(key, value, indent=2)
        
        # 额外的信息
        if key == "body_pose" and isinstance(value, torch.Tensor):
            num_frames = value.shape[0]
            num_joints = value.shape[1] // 3
            print(f"    帧数: {num_frames}, 关节数: {num_joints}")
            print(f"    数据格式: axis-angle (每3个值代表一个关节的旋转)")
            
        elif key == "betas" and isinstance(value, torch.Tensor):
            num_frames = value.shape[0]
            num_betas = value.shape[1]
            print(f"    帧数: {num_frames}, Beta参数数量: {num_betas}")
            print(f"    前10个beta控制身体形状 (高矮胖瘦等)")
            
        elif key == "global_orient" and isinstance(value, torch.Tensor):
            num_frames = value.shape[0]
            print(f"    帧数: {num_frames}")
            print(f"    数据格式: axis-angle (3个值)")
            
        elif key == "transl" and isinstance(value, torch.Tensor):
            num_frames = value.shape[0]
            print(f"    帧数: {num_frames}")
            print(f"    3D位置: (x, y, z)")


def analyze_motion_statistics(smpl_params):
    """分析运动统计信息"""
    print(f"\n{'='*60}")
    print("运动统计分析")
    print(f"{'='*60}")
    
    if "transl" in smpl_params:
        transl = smpl_params["transl"]
        if isinstance(transl, torch.Tensor):
            # 计算运动距离
            movement = torch.diff(transl, dim=0)
            speed = torch.norm(movement, dim=1)
            total_distance = speed.sum().item()
            
            print(f"\n移动统计:")
            print(f"  总帧数: {len(transl)}")
            print(f"  总移动距离: {total_distance:.2f} 米")
            print(f"  平均速度: {speed.mean().item():.4f} 米/帧")
            print(f"  最大速度: {speed.max().item():.4f} 米/帧")
            print(f"  起始位置: [{transl[0, 0]:.2f}, {transl[0, 1]:.2f}, {transl[0, 2]:.2f}]")
            print(f"  结束位置: [{transl[-1, 0]:.2f}, {transl[-1, 1]:.2f}, {transl[-1, 2]:.2f}]")
    
    if "body_pose" in smpl_params:
        body_pose = smpl_params["body_pose"]
        if isinstance(body_pose, torch.Tensor):
            # 计算姿态变化
            pose_change = torch.diff(body_pose, dim=0)
            pose_velocity = torch.norm(pose_change, dim=1)
            
            print(f"\n姿态变化:")
            print(f"  平均姿态变化速率: {pose_velocity.mean().item():.4f} rad/帧")
            print(f"  最大姿态变化速率: {pose_velocity.max().item():.4f} rad/帧")


def extract_joint_angles(body_pose):
    """提取各关节角度信息"""
    print(f"\n{'='*60}")
    print("关节角度信息 (Body Pose)")
    print(f"{'='*60}")
    
    # SMPL关节名称 (21个身体关节)
    joint_names = [
        "Left Hip", "Right Hip", "Spine1", "Left Knee", "Right Knee",
        "Spine2", "Left Ankle", "Right Ankle", "Spine3", "Left Foot",
        "Right Foot", "Neck", "Left Collar", "Right Collar", "Head",
        "Left Shoulder", "Right Shoulder", "Left Elbow", "Right Elbow",
        "Left Wrist", "Right Wrist"
    ]
    
    if isinstance(body_pose, torch.Tensor):
        num_frames = body_pose.shape[0]
        body_pose_reshaped = body_pose.reshape(num_frames, 21, 3)
        
        print(f"\n帧数: {num_frames}, 关节数: 21")
        print(f"\n各关节旋转角度范围 (axis-angle, 弧度):")
        print(f"{'关节名称':<20} {'平均幅度':<12} {'最大幅度':<12}")
        print("-" * 50)
        
        for i, name in enumerate(joint_names):
            joint_angles = body_pose_reshaped[:, i, :]  # (F, 3)
            avg_magnitude = torch.norm(joint_angles, dim=1).mean().item()
            max_magnitude = torch.norm(joint_angles, dim=1).max().item()
            print(f"{name:<20} {avg_magnitude:>10.4f}  {max_magnitude:>10.4f}")


def inspect_hmr4d_results(result_path, verbose=False):
    """检查HMR4D结果文件"""
    result_path = Path(result_path)
    
    if not result_path.exists():
        print(f"错误: 文件不存在 {result_path}")
        return
    
    print(f"\n{'='*60}")
    print(f"加载文件: {result_path}")
    print(f"{'='*60}")
    
    # 加载结果
    results = torch.load(result_path)
    
    # 打印顶层结构
    print(f"\n顶层键值:")
    for key in results.keys():
        if isinstance(results[key], dict):
            print(f"  - {key}: dict (包含 {len(results[key])} 个子项)")
        elif isinstance(results[key], torch.Tensor):
            print(f"  - {key}: Tensor {tuple(results[key].shape)}")
        else:
            print(f"  - {key}: {type(results[key])}")
    
    # 1. 检查相机内参
    if "K_fullimg" in results:
        print(f"\n{'='*60}")
        print("相机内参矩阵 (Camera Intrinsics)")
        print(f"{'='*60}")
        K = results["K_fullimg"]
        print_tensor_info("K_fullimg", K, indent=2)
        if isinstance(K, torch.Tensor) and len(K.shape) >= 2:
            print(f"\n  第一帧相机内参:")
            print(f"    fx={K[0, 0, 0].item():.2f}, fy={K[0, 1, 1].item():.2f}")
            print(f"    cx={K[0, 0, 2].item():.2f}, cy={K[0, 1, 2].item():.2f}")
    
    # 2. 检查全局坐标系SMPL参数
    if "smpl_params_global" in results:
        print_smpl_params(results["smpl_params_global"], 
                         "SMPL参数 - 全局坐标系 (Global Coordinate)")
        
        if verbose:
            analyze_motion_statistics(results["smpl_params_global"])
            if "body_pose" in results["smpl_params_global"]:
                extract_joint_angles(results["smpl_params_global"]["body_pose"])
    
    # 3. 检查相机坐标系SMPL参数
    if "smpl_params_incam" in results:
        print_smpl_params(results["smpl_params_incam"], 
                         "SMPL参数 - 相机坐标系 (Camera Coordinate)")
    
    # 4. 检查网络输出
    if "net_outputs" in results and verbose:
        print(f"\n{'='*60}")
        print("网络中间输出")
        print(f"{'='*60}")
        net_outputs = results["net_outputs"]
        for key in net_outputs.keys():
            if isinstance(net_outputs[key], dict):
                print(f"\n{key}:")
                for k2, v2 in net_outputs[key].items():
                    if isinstance(v2, torch.Tensor):
                        print(f"  - {k2}: {tuple(v2.shape)}")
            elif isinstance(net_outputs[key], torch.Tensor):
                print(f"\n{key}: {tuple(net_outputs[key].shape)}")
    
    # 总结信息
    print(f"\n{'='*60}")
    print("总结")
    print(f"{'='*60}")
    
    if "smpl_params_global" in results:
        smpl_global = results["smpl_params_global"]
        if "transl" in smpl_global:
            num_frames = smpl_global["transl"].shape[0]
            duration = num_frames / 30.0  # 假设30fps
            print(f"总帧数: {num_frames}")
            print(f"视频时长: {duration:.2f} 秒 (假设30fps)")
            print(f"包含完整的SMPL参数用于人形机器人姿态重映射")
            
    print(f"\n数据用途说明:")
    print(f"  - body_pose: 可直接映射到机器人的21个身体关节")
    print(f"  - global_orient: 机器人的根部旋转")
    print(f"  - transl: 机器人在3D空间的位置")
    print(f"  - betas: 可用于调整机器人模型的体型比例")


def main():
    parser = argparse.ArgumentParser(description="检查HMR4D结果文件")
    parser.add_argument("result_path", type=str, 
                       help="hmr4d_results.pt文件路径")
    parser.add_argument("-v", "--verbose", action="store_true",
                       help="显示详细信息 (包括运动统计和关节分析)")
    
    args = parser.parse_args()
    inspect_hmr4d_results(args.result_path, verbose=args.verbose)


if __name__ == "__main__":
    main()

