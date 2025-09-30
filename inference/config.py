"""
配置文件 - 定义模型和推理参数
"""
import os
from pathlib import Path

class Config:
    # 模型路径配置
    MODEL_DIR = Path("multimodal_cpu_512d_8h/checkpoints")
    BEST_MODEL_PATH = MODEL_DIR / "best_acc_multimodal.ckpt"
    BEST_LOSS_MODEL_PATH = MODEL_DIR / "best_loss_multimodal.ckpt"
    
    # 输入输出配置
    INPUT_POINT_CLOUD_SIZE = 1024  # 点云点数
    INPUT_IMAGE_SIZE = (224, 224)  # 图像尺寸
    OUTPUT_CAD_RESOLUTION = 64     # 3D CAD体素分辨率
    
    # 设备配置
    DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    
    # 输出配置
    OUTPUT_DIR = Path("outputs")
    CAD_OUTPUT_FORMAT = "obj"  # 支持 obj, ply, stl
    
    # 预处理配置
    POINT_CLOUD_NORMALIZE = True
    IMAGE_NORMALIZE = True
    
    # 模型参数
    HIDDEN_DIM = 512
    NUM_HEADS = 8
    NUM_LAYERS = 6
    
    @classmethod
    def create_output_dir(cls):
        """创建输出目录"""
        cls.OUTPUT_DIR.mkdir(exist_ok=True)
        return cls.OUTPUT_DIR
