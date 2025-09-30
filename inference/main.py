"""
主程序入口 - 3D CAD生成系统
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'  # 修复OpenMP冲突

import argparse
import sys
from pathlib import Path
import torch

from config import Config
from model import MultimodalCADModel
from data_processing import DataProcessor
from cad_generator import CADGenerator

def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="多模态3D CAD生成系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 使用点云和图像生成CAD
  python main.py --point_cloud input.ply --image input.jpg
  
  # 仅使用点云生成CAD
  python main.py --point_cloud input.xyz
  
  # 仅使用图像生成CAD
  python main.py --image input.jpg
  
  # 指定输出目录和前缀
  python main.py --point_cloud input.ply --image input.jpg --output_dir outputs --prefix my_cad
  
  # 使用GPU加速
  python main.py --point_cloud input.ply --image input.jpg --device cuda
        """
    )
    
    # 输入参数
    parser.add_argument("--point_cloud", type=str, help="点云文件路径 (.ply, .pcd, .xyz, .txt)")
    parser.add_argument("--image", type=str, help="图像文件路径 (.jpg, .png, .bmp)")
    
    # 模型参数
    parser.add_argument("--model", type=str, help="模型文件路径")
    parser.add_argument("--device", type=str, default="auto", 
                       choices=["auto", "cpu", "cuda"], help="计算设备")
    
    # 输出参数
    parser.add_argument("--output_dir", type=str, default="outputs", help="输出目录")
    parser.add_argument("--prefix", type=str, default="generated_cad", help="输出文件前缀")
    
    # 其他参数
    parser.add_argument("--resolution", type=int, default=64, help="3D CAD分辨率")
    parser.add_argument("--threshold", type=float, default=0.5, help="体素阈值")
    parser.add_argument("--visualize", action="store_true", help="生成可视化图像")
    
    args = parser.parse_args()
    
    # 检查输入
    if not args.point_cloud and not args.image:
        print("错误: 必须提供点云文件或图像文件")
        parser.print_help()
        sys.exit(1)
    
    # 配置
    config = Config()
    if args.device != "auto":
        config.DEVICE = args.device
    config.OUTPUT_CAD_RESOLUTION = args.resolution
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("多模态3D CAD生成系统")
    print("=" * 60)
    print(f"设备: {config.DEVICE}")
    print(f"输出目录: {output_dir}")
    print(f"输出前缀: {args.prefix}")
    print(f"3D分辨率: {args.resolution}")
    print()
    
    try:
        # 初始化模型
        print("初始化模型...")
        model = MultimodalCADModel(config)
        
        # 加载模型权重
        if args.model and Path(args.model).exists():
            print(f"加载模型权重: {args.model}")
            model.load_checkpoint(args.model)
        else:
            print("使用随机初始化的模型")
        
        model.eval()
        
        # 初始化数据处理器
        data_processor = DataProcessor(config)
        
        # 处理输入数据
        print("处理输入数据...")
        point_cloud_tensor, image_tensor = data_processor.process_inputs(
            args.point_cloud, args.image
        )
        
        print(f"点云形状: {point_cloud_tensor.shape}")
        print(f"图像形状: {image_tensor.shape}")
        
        # 移动到设备
        device = torch.device(config.DEVICE)
        point_cloud_tensor = point_cloud_tensor.to(device)
        image_tensor = image_tensor.to(device)
        
        # 推理
        print("开始模型推理...")
        import time
        start_time = time.time()
        
        with torch.no_grad():
            voxels = model(point_cloud_tensor, image_tensor)
        
        inference_time = time.time() - start_time
        print(f"推理完成，耗时: {inference_time:.2f}秒")
        print(f"生成体素形状: {voxels.shape}")
        print(f"体素值范围: [{voxels.min():.4f}, {voxels.max():.4f}]")
        
        # 生成CAD文件
        print("生成3D CAD文件...")
        cad_generator = CADGenerator(config)
        
        # 生成点云
        points = cad_generator.voxels_to_point_cloud(voxels, args.threshold)
        print(f"生成点云数量: {len(points)}")
        
        if len(points) > 0:
            # 保存点云
            xyz_path = output_dir / f"{args.prefix}_points.xyz"
            import numpy as np
            np.savetxt(xyz_path, points, fmt='%.6f')
            print(f"点云已保存到: {xyz_path}")
            
            # 尝试保存其他格式
            try:
                cad_generator.save_point_cloud(points, str(output_dir / f"{args.prefix}_points.ply"), "ply")
            except Exception as e:
                print(f"保存PLY格式失败: {e}")
        
        # 生成网格（如果支持）
        try:
            mesh = cad_generator.voxels_to_mesh(voxels, args.threshold)
            if mesh is not None:
                cad_generator.save_mesh(mesh, str(output_dir / f"{args.prefix}.obj"), "obj")
        except Exception as e:
            print(f"网格生成失败: {e}")
        
        # 生成可视化
        if args.visualize:
            print("生成可视化图像...")
            try:
                viz_path = output_dir / f"{args.prefix}_visualization.png"
                cad_generator.visualize_voxels(voxels, str(viz_path))
            except Exception as e:
                print(f"可视化生成失败: {e}")
        
        print()
        print("=" * 60)
        print("3D CAD生成完成!")
        print("=" * 60)
        
        # 列出生成的文件
        generated_files = list(output_dir.glob(f"{args.prefix}*"))
        if generated_files:
            print("生成的文件:")
            for file_path in generated_files:
                print(f"  - {file_path}")
        else:
            print("警告: 没有生成任何文件")
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
