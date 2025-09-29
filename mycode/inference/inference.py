"""
主推理脚本 - 加载模型并生成3D CAD
"""
import torch
import argparse
from pathlib import Path
import time
from typing import Optional

from config import Config
from model import MultimodalCADModel
from data_processing import DataProcessor
from cad_generator import CADGenerator

class CADInference:
    """3D CAD推理类"""
    
    def __init__(self, config=None, model_path=None):
        self.config = config or Config()
        self.device = torch.device(self.config.DEVICE)
        
        # 初始化模型
        self.model = MultimodalCADModel(self.config).to(self.device)
        
        # 加载模型权重
        if model_path:
            self.load_model(model_path)
        else:
            # 尝试加载最佳模型
            if self.config.BEST_MODEL_PATH.exists():
                self.load_model(self.config.BEST_MODEL_PATH)
            else:
                print("警告: 未找到预训练模型，使用随机初始化的模型")
        
        self.model.eval()
        
        # 初始化处理器
        self.data_processor = DataProcessor(self.config)
        self.cad_generator = CADGenerator(self.config)
        
        print(f"模型已加载到设备: {self.device}")
    
    def load_model(self, model_path: str):
        """加载模型权重"""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print(f"模型权重已从 {model_path} 加载")
            else:
                self.model.load_state_dict(checkpoint)
                print(f"模型权重已从 {model_path} 加载")
                
        except Exception as e:
            print(f"加载模型失败: {e}")
            print("使用随机初始化的模型")
    
    def generate_cad(self, point_cloud_path: Optional[str] = None,
                    image_path: Optional[str] = None,
                    output_dir: str = "outputs",
                    prefix: str = "generated_cad") -> dict:
        """
        生成3D CAD
        
        Args:
            point_cloud_path: 点云文件路径
            image_path: 图像文件路径
            output_dir: 输出目录
            prefix: 输出文件前缀
            
        Returns:
            output_files: 生成的文件路径字典
        """
        print("开始处理输入数据...")
        
        # 处理输入数据
        point_cloud_tensor, image_tensor = self.data_processor.process_inputs(
            point_cloud_path, image_path
        )
        
        # 移动到设备
        point_cloud_tensor = point_cloud_tensor.to(self.device)
        image_tensor = image_tensor.to(self.device)
        
        print(f"点云形状: {point_cloud_tensor.shape}")
        print(f"图像形状: {image_tensor.shape}")
        
        # 推理
        print("开始模型推理...")
        start_time = time.time()
        
        with torch.no_grad():
            voxels = self.model(point_cloud_tensor, image_tensor)
        
        inference_time = time.time() - start_time
        print(f"推理完成，耗时: {inference_time:.2f}秒")
        print(f"生成体素形状: {voxels.shape}")
        
        # 生成CAD文件
        print("生成3D CAD文件...")
        output_files = self.cad_generator.generate_cad(
            voxels, output_dir, prefix
        )
        
        # 生成可视化
        viz_path = Path(output_dir) / f"{prefix}_visualization.png"
        self.cad_generator.visualize_voxels(voxels, str(viz_path))
        output_files["visualization"] = str(viz_path)
        
        print("3D CAD生成完成!")
        return output_files

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="3D CAD生成推理")
    parser.add_argument("--point_cloud", type=str, help="点云文件路径")
    parser.add_argument("--image", type=str, help="图像文件路径")
    parser.add_argument("--model", type=str, help="模型文件路径")
    parser.add_argument("--output_dir", type=str, default="outputs", help="输出目录")
    parser.add_argument("--prefix", type=str, default="generated_cad", help="输出文件前缀")
    parser.add_argument("--device", type=str, default="auto", help="设备 (cpu/cuda/auto)")
    
    args = parser.parse_args()
    
    # 配置
    config = Config()
    if args.device != "auto":
        config.DEVICE = args.device
    
    # 创建输出目录
    config.create_output_dir()
    
    # 初始化推理器
    inference = CADInference(config, args.model)
    
    # 生成CAD
    output_files = inference.generate_cad(
        point_cloud_path=args.point_cloud,
        image_path=args.image,
        output_dir=args.output_dir,
        prefix=args.prefix
    )
    
    # 打印结果
    print("\n生成的文件:")
    for file_type, file_path in output_files.items():
        print(f"  {file_type}: {file_path}")

if __name__ == "__main__":
    main()
