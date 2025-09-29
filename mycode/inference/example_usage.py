"""
使用示例 - 演示如何使用3D CAD生成系统
"""
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from config import Config
from model import MultimodalCADModel
from data_processing import DataProcessor
from cad_generator import CADGenerator
from inference import CADInference

def create_sample_data():
    """创建示例数据"""
    print("创建示例数据...")
    
    # 创建示例点云（立方体）
    points = np.random.rand(1024, 3) * 2 - 1
    point_cloud_path = "sample_point_cloud.xyz"
    np.savetxt(point_cloud_path, points, fmt='%.6f')
    
    # 创建示例图像（随机噪声）
    image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    import cv2
    cv2.imwrite("sample_image.jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    
    print(f"示例点云已保存到: {point_cloud_path}")
    print(f"示例图像已保存到: sample_image.jpg")
    
    return point_cloud_path, "sample_image.jpg"

def example_basic_usage():
    """基本使用示例"""
    print("=== 基本使用示例 ===")
    
    # 创建示例数据
    point_cloud_path, image_path = create_sample_data()
    
    # 初始化推理器
    config = Config()
    inference = CADInference(config)
    
    # 生成3D CAD
    output_files = inference.generate_cad(
        point_cloud_path=point_cloud_path,
        image_path=image_path,
        output_dir="example_outputs",
        prefix="example_cad"
    )
    
    print("生成的文件:")
    for file_type, file_path in output_files.items():
        print(f"  {file_type}: {file_path}")

def example_custom_model():
    """自定义模型示例"""
    print("=== 自定义模型示例 ===")
    
    # 创建自定义配置
    config = Config()
    config.HIDDEN_DIM = 256
    config.OUTPUT_CAD_RESOLUTION = 32
    
    # 初始化模型
    model = MultimodalCADModel(config)
    
    # 创建示例输入
    point_cloud = torch.randn(1, 1024, 3)
    image = torch.randn(1, 3, 224, 224)
    
    # 前向传播
    with torch.no_grad():
        voxels = model(point_cloud, image)
    
    print(f"输入点云形状: {point_cloud.shape}")
    print(f"输入图像形状: {image.shape}")
    print(f"输出体素形状: {voxels.shape}")
    
    # 生成CAD
    cad_generator = CADGenerator(config)
    output_files = cad_generator.generate_cad(
        voxels, "custom_outputs", "custom_cad"
    )
    
    print("自定义模型生成的文件:")
    for file_type, file_path in output_files.items():
        print(f"  {file_type}: {file_path}")

def example_data_processing():
    """数据处理示例"""
    print("=== 数据处理示例 ===")
    
    # 创建示例数据
    point_cloud_path, image_path = create_sample_data()
    
    # 初始化数据处理器
    config = Config()
    data_processor = DataProcessor(config)
    
    # 处理数据
    point_cloud_tensor, image_tensor = data_processor.process_inputs(
        point_cloud_path, image_path
    )
    
    print(f"处理后的点云形状: {point_cloud_tensor.shape}")
    print(f"处理后的图像形状: {image_tensor.shape}")
    
    # 可视化处理结果
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 点云可视化
    points = point_cloud_tensor.squeeze().numpy()
    axes[0].scatter(points[:, 0], points[:, 1], c=points[:, 2], cmap='viridis')
    axes[0].set_title('Processed Point Cloud')
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    
    # 图像可视化
    image = image_tensor.squeeze().permute(1, 2, 0).numpy()
    axes[1].imshow(image)
    axes[1].set_title('Processed Image')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig('data_processing_example.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("数据处理可视化已保存到: data_processing_example.png")

def example_batch_processing():
    """批量处理示例"""
    print("=== 批量处理示例 ===")
    
    # 创建多个示例数据
    num_samples = 3
    point_cloud_paths = []
    image_paths = []
    
    for i in range(num_samples):
        # 创建不同的点云
        points = np.random.rand(1024, 3) * 2 - 1
        point_cloud_path = f"sample_point_cloud_{i}.xyz"
        np.savetxt(point_cloud_path, points, fmt='%.6f')
        point_cloud_paths.append(point_cloud_path)
        
        # 创建不同的图像
        image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        image_path = f"sample_image_{i}.jpg"
        import cv2
        cv2.imwrite(image_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        image_paths.append(image_path)
    
    # 批量处理
    config = Config()
    inference = CADInference(config)
    
    for i in range(num_samples):
        print(f"处理样本 {i+1}/{num_samples}...")
        
        output_files = inference.generate_cad(
            point_cloud_path=point_cloud_paths[i],
            image_path=image_paths[i],
            output_dir=f"batch_outputs/sample_{i}",
            prefix=f"batch_cad_{i}"
        )
        
        print(f"样本 {i+1} 生成完成")
    
    print("批量处理完成!")

def cleanup_example_files():
    """清理示例文件"""
    print("清理示例文件...")
    
    # 删除示例数据文件
    example_files = [
        "sample_point_cloud.xyz",
        "sample_image.jpg",
        "data_processing_example.png"
    ]
    
    for i in range(3):
        example_files.extend([
            f"sample_point_cloud_{i}.xyz",
            f"sample_image_{i}.jpg"
        ])
    
    for file_path in example_files:
        if Path(file_path).exists():
            Path(file_path).unlink()
            print(f"已删除: {file_path}")

if __name__ == "__main__":
    try:
        # 运行示例
        example_basic_usage()
        print("\n" + "="*50 + "\n")
        
        example_custom_model()
        print("\n" + "="*50 + "\n")
        
        example_data_processing()
        print("\n" + "="*50 + "\n")
        
        example_batch_processing()
        
    except Exception as e:
        print(f"示例运行出错: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 清理示例文件
        cleanup_example_files()
