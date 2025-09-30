"""
简化示例 - 演示基本功能，无需额外依赖
"""
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from config import Config
from model import MultimodalCADModel
from data_processing import DataProcessor
from cad_generator import CADGenerator

def create_sample_data():
    """创建示例数据"""
    print("创建示例数据...")
    
    # 创建示例点云（立方体）
    points = np.random.rand(1024, 3) * 2 - 1
    point_cloud_path = "sample_point_cloud.xyz"
    np.savetxt(point_cloud_path, points, fmt='%.6f')
    
    # 创建示例图像（随机噪声）
    image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    from PIL import Image
    pil_image = Image.fromarray(image)
    pil_image.save("sample_image.jpg")
    
    print(f"示例点云已保存到: {point_cloud_path}")
    print(f"示例图像已保存到: sample_image.jpg")
    
    return point_cloud_path, "sample_image.jpg"

def simple_inference_example():
    """简化的推理示例"""
    print("=== 简化推理示例 ===")
    
    # 创建示例数据
    point_cloud_path, image_path = create_sample_data()
    
    # 配置
    config = Config()
    config.DEVICE = "cpu"  # 使用CPU避免CUDA问题
    
    # 初始化模型
    print("初始化模型...")
    model = MultimodalCADModel(config)
    model.eval()
    
    # 初始化数据处理器
    data_processor = DataProcessor(config)
    
    # 处理输入数据
    print("处理输入数据...")
    point_cloud_tensor, image_tensor = data_processor.process_inputs(
        point_cloud_path, image_path
    )
    
    print(f"点云形状: {point_cloud_tensor.shape}")
    print(f"图像形状: {image_tensor.shape}")
    
    # 推理
    print("开始模型推理...")
    with torch.no_grad():
        voxels = model(point_cloud_tensor, image_tensor)
    
    print(f"生成体素形状: {voxels.shape}")
    
    # 生成点云输出
    print("生成点云输出...")
    cad_generator = CADGenerator(config)
    points = cad_generator.voxels_to_point_cloud(voxels)
    
    if len(points) > 0:
        # 保存点云
        output_dir = Path("simple_outputs")
        output_dir.mkdir(exist_ok=True)
        
        # 保存为xyz格式
        xyz_path = output_dir / "generated_points.xyz"
        np.savetxt(xyz_path, points, fmt='%.6f')
        print(f"点云已保存到: {xyz_path}")
        
        # 可视化
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=points[:, 2], cmap='viridis', alpha=0.6)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Generated 3D Points')
        
        viz_path = output_dir / "visualization.png"
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        print(f"可视化图像已保存到: {viz_path}")
        plt.show()
    else:
        print("警告: 没有生成有效的点云")
    
    print("简化示例完成!")

def test_model_components():
    """测试模型组件"""
    print("=== 测试模型组件 ===")
    
    config = Config()
    config.DEVICE = "cpu"
    
    # 测试模型
    model = MultimodalCADModel(config)
    
    # 创建测试输入
    point_cloud = torch.randn(1, 1024, 3)
    image = torch.randn(1, 3, 224, 224)
    
    print(f"输入点云形状: {point_cloud.shape}")
    print(f"输入图像形状: {image.shape}")
    
    # 前向传播
    with torch.no_grad():
        voxels = model(point_cloud, image)
    
    print(f"输出体素形状: {voxels.shape}")
    print(f"体素值范围: [{voxels.min():.4f}, {voxels.max():.4f}]")
    
    # 测试体素到点云转换
    cad_generator = CADGenerator(config)
    points = cad_generator.voxels_to_point_cloud(voxels)
    print(f"生成的点云数量: {len(points)}")
    
    print("模型组件测试完成!")

def cleanup_files():
    """清理文件"""
    files_to_remove = [
        "sample_point_cloud.xyz",
        "sample_image.jpg"
    ]
    
    for file_path in files_to_remove:
        if Path(file_path).exists():
            Path(file_path).unlink()
            print(f"已删除: {file_path}")

if __name__ == "__main__":
    try:
        # 测试模型组件
        test_model_components()
        print("\n" + "="*50 + "\n")
        
        # 运行简化示例
        simple_inference_example()
        
    except Exception as e:
        print(f"示例运行出错: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 清理文件
        cleanup_files()
