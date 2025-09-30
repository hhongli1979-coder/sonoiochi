"""
多模态3D CAD生成模型
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import numpy as np
from config import Config

class PointCloudEncoder(nn.Module):
    """3D点云编码器"""
    
    def __init__(self, input_dim=3, hidden_dim=512):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # 点云特征提取
        self.point_mlp = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim)
        )
        
        # 全局特征聚合
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
    def forward(self, point_cloud):
        """
        Args:
            point_cloud: [B, N, 3] 点云数据
        Returns:
            features: [B, hidden_dim] 点云特征
        """
        B, N, _ = point_cloud.shape
        
        # 逐点特征提取
        point_features = self.point_mlp(point_cloud)  # [B, N, hidden_dim]
        
        # 全局特征聚合
        point_features = point_features.transpose(1, 2)  # [B, hidden_dim, N]
        global_features = self.global_pool(point_features)  # [B, hidden_dim, 1]
        global_features = global_features.squeeze(-1)  # [B, hidden_dim]
        
        return global_features

class ImageEncoder(nn.Module):
    """图像编码器"""
    
    def __init__(self, hidden_dim=512):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # 使用预训练的ResNet作为backbone
        import torchvision.models as models
        self.backbone = models.resnet50(pretrained=True)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, hidden_dim)
        
    def forward(self, images):
        """
        Args:
            images: [B, 3, H, W] 图像数据
        Returns:
            features: [B, hidden_dim] 图像特征
        """
        return self.backbone(images)

class MultimodalFusion(nn.Module):
    """多模态融合模块"""
    
    def __init__(self, hidden_dim=512, num_heads=8, num_layers=6):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # 模态融合层
        self.fusion_layer = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        # Transformer编码器
        encoder_layer = TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            batch_first=True
        )
        self.transformer = TransformerEncoder(encoder_layer, num_layers)
        
        # 输出投影
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(self, point_features, image_features):
        """
        Args:
            point_features: [B, hidden_dim] 点云特征
            image_features: [B, hidden_dim] 图像特征
        Returns:
            fused_features: [B, hidden_dim] 融合特征
        """
        # 将特征堆叠为序列
        features = torch.stack([point_features, image_features], dim=1)  # [B, 2, hidden_dim]
        
        # 自注意力融合
        fused_features, _ = self.fusion_layer(features, features, features)
        
        # Transformer编码
        encoded_features = self.transformer(fused_features)
        
        # 全局平均池化
        global_features = encoded_features.mean(dim=1)  # [B, hidden_dim]
        
        # 输出投影
        output = self.output_proj(global_features)
        
        return output

class CADGenerator(nn.Module):
    """3D CAD生成器"""
    
    def __init__(self, hidden_dim=512, resolution=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.resolution = resolution
        
        # 3D卷积解码器
        self.decoder = nn.Sequential(
            # 从特征向量到3D体素
            nn.Linear(hidden_dim, 512 * 4 * 4 * 4),
            nn.ReLU(),
            nn.Unflatten(1, (512, 4, 4, 4)),
            
            # 3D转置卷积层
            nn.ConvTranspose3d(512, 256, 4, 2, 1),
            nn.BatchNorm3d(256),
            nn.ReLU(),
            
            nn.ConvTranspose3d(256, 128, 4, 2, 1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            
            nn.ConvTranspose3d(128, 64, 4, 2, 1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            
            nn.ConvTranspose3d(64, 32, 4, 2, 1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            
            nn.ConvTranspose3d(32, 1, 3, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, features):
        """
        Args:
            features: [B, hidden_dim] 融合特征
        Returns:
            voxels: [B, 1, H, W, D] 3D体素
        """
        voxels = self.decoder(features)
        return voxels

class MultimodalCADModel(nn.Module):
    """完整的多模态3D CAD生成模型"""
    
    def __init__(self, config=None):
        super().__init__()
        if config is None:
            config = Config()
            
        self.config = config
        
        # 各模块
        self.point_encoder = PointCloudEncoder(hidden_dim=config.HIDDEN_DIM)
        self.image_encoder = ImageEncoder(hidden_dim=config.HIDDEN_DIM)
        self.fusion = MultimodalFusion(
            hidden_dim=config.HIDDEN_DIM,
            num_heads=config.NUM_HEADS,
            num_layers=config.NUM_LAYERS
        )
        self.cad_generator = CADGenerator(
            hidden_dim=config.HIDDEN_DIM,
            resolution=config.OUTPUT_CAD_RESOLUTION
        )
        
    def forward(self, point_cloud, images):
        """
        Args:
            point_cloud: [B, N, 3] 点云数据
            images: [B, 3, H, W] 图像数据
        Returns:
            voxels: [B, 1, H, W, D] 3D体素
        """
        # 编码
        point_features = self.point_encoder(point_cloud)
        image_features = self.image_encoder(images)
        
        # 融合
        fused_features = self.fusion(point_features, image_features)
        
        # 生成3D CAD
        voxels = self.cad_generator(fused_features)
        
        return voxels
    
    def load_checkpoint(self, checkpoint_path):
        """加载模型检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.config.DEVICE)
        
        if 'model_state_dict' in checkpoint:
            self.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.load_state_dict(checkpoint)
            
        print(f"模型已从 {checkpoint_path} 加载")
        return checkpoint
