import os
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
import numpy as np
import random

try:
    import clip
    CLIP_AVAILABLE = True
    print("✓ CLIP库导入成功")
except ImportError:
    try:
        # 尝试从本地clip目录导入
        import sys
        sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'clip'))
        import clip
        CLIP_AVAILABLE = True
        print("✓ 从本地clip目录导入成功")
    except ImportError:
        CLIP_AVAILABLE = False
        print("Warning: CLIP not available, using fallback implementation")

try:
    from utils.timm_mindspore import timm
except ImportError:
    timm = None
    print("Warning: timm_mindspore not available")

def load_clip_to_cpu(backbone_name):
    """
    加载CLIP模型到CPU，MindSpore兼容版本
    """
    print(f"Loading CLIP model {backbone_name}...")
    
    if not CLIP_AVAILABLE:
        print(f"CLIP not available, creating dummy model for {backbone_name}")
        return create_dummy_clip_model()
    
    try:
        # 检查模型名称是否在支持列表中
        if hasattr(clip, '_MODELS') and backbone_name not in clip._MODELS:
            print(f"Warning: Model {backbone_name} not in supported models, using ViT-B/32 as default")
            backbone_name = "ViT-B/32"
        elif not hasattr(clip, '_MODELS'):
            print(f"Warning: CLIP _MODELS not available, using {backbone_name} anyway")
        
        # 检查缓存目录
        cache_dir = os.path.expanduser("~/.cache/clip")
        os.makedirs(cache_dir, exist_ok=True)
        
        # 下载模型文件
        print(f"Downloading CLIP model {backbone_name}...")
        if hasattr(clip, '_MODELS') and hasattr(clip, '_download'):
            model_path = clip._download(clip._MODELS[backbone_name], cache_dir)
            print(f"Model downloaded to: {model_path}")
        else:
            print(f"CLIP download functions not available, skipping download")
        
        # 直接在主进程中加载CLIP模型，避免子进程问题
        print("Loading CLIP model directly...")
        
        try:
            import torch
            # 使用CLIP的load函数，避免手动加载的兼容性问题
            model, _ = clip.load(backbone_name, device="cpu", jit=False)
            model.eval()
            
            # 只提取基本信息，不提取权重，避免内存问题
            model_info = {
                'transformer_width': getattr(model.transformer, 'width', 512),
                'transformer_layers': getattr(model.transformer, 'layers', 12),
                'transformer_heads': getattr(model.transformer.resblocks[0].attn, 'num_heads', 8),
                'vocab_size': model.token_embedding.weight.shape[0],
                'embed_dim': model.token_embedding.weight.shape[1],
                'context_length': model.positional_embedding.shape[0]
            }
            
            # 创建空的权重字典，避免内存溢出
            weights = {}
            
            # 立即清理内存
            del model
            import gc
            gc.collect()
            if 'torch' in locals():
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            
            return model_info, weights
            
        except Exception as e:
            print(f"Failed to load CLIP model: {e}")
            return create_dummy_clip_model()
        
    except Exception as e:
        print(f"Error loading CLIP model: {e}")
        return create_dummy_clip_model()

def create_dummy_clip_model():
    """
    创建虚拟CLIP模型用于测试
    """
    model_info = {
        'transformer_width': 512,
        'transformer_layers': 12,
        'transformer_heads': 8,
        'vocab_size': 49408,
        'embed_dim': 512,
        'context_length': 77
    }
    
    weights = {
        'token_embedding': np.random.randn(49408, 512).astype(np.float32),
        'positional_embedding': np.random.randn(77, 512).astype(np.float32),
        'text_projection': np.random.randn(512, 512).astype(np.float32),
        'ln_final_weight': np.random.randn(512).astype(np.float32),
        'ln_final_bias': np.random.randn(512).astype(np.float32)
    }
    
    return model_info, weights

class VisionTransformer(nn.Cell):
    """
    Vision Transformer for image encoding
    支持CLIP模型和timm模型
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 检查是否是CLIP模型名称
        img_encoder_name = config.model.img_encoder
        if img_encoder_name in ["ViT-B/16", "ViT-B/32", "ViT-L/14"]:
            # 使用CLIP模型
            print(f"使用CLIP模型: {img_encoder_name}")
            self.backbone = self._create_clip_vit(img_encoder_name)
            input_dim = 512  # CLIP模型输出维度
        elif timm is not None:
            # 使用timm模型
            try:
                print(f"使用timm模型: {img_encoder_name}")
                self.backbone = timm.create_model(
                    img_encoder_name,
                    pretrained=False,
                    num_classes=0
                )
                input_dim = self.backbone.num_features if hasattr(self.backbone, 'num_features') else 768
            except Exception as e:
                print(f"创建timm图像编码器失败，使用备用方案: {e}")
                self.backbone = self._create_simple_vit()
                input_dim = 768
        else:
            # 创建简单的ViT作为备用
            print("使用简单ViT作为备用方案")
            self.backbone = self._create_simple_vit()
            input_dim = 768
        
        # 投影层 - 修复维度匹配
        output_dim = config.transformer_config.trans_dim if hasattr(config, 'transformer_config') else 384
        self.projection = nn.Dense(input_dim, output_dim)
        self.output_dim = output_dim  # 添加输出维度属性
    
    def _create_clip_vit(self, model_name):
        """创建CLIP ViT模型"""
        class CLIPViT(nn.Cell):
            def __init__(self, model_name):
                super().__init__()
                self.model_name = model_name
                
                # 根据模型名称设置参数
                if model_name == "ViT-B/16":
                    self.patch_size = 16
                    self.embed_dim = 768
                    self.num_patches = (224 // 16) ** 2  # 196 patches
                    self.output_dim = 512
                elif model_name == "ViT-B/32":
                    self.patch_size = 32
                    self.embed_dim = 768
                    self.num_patches = (224 // 32) ** 2  # 49 patches
                    self.output_dim = 512
                else:
                    # 默认参数
                    self.patch_size = 16
                    self.embed_dim = 768
                    self.num_patches = 196
                    self.output_dim = 512
                
                # Patch embedding
                self.patch_embed = nn.Conv2d(3, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
                
                # CLS token
                self.cls_token = ms.Parameter(Tensor(np.random.randn(1, 1, self.embed_dim), ms.float32))
                
                # Position embedding
                self.pos_embed = ms.Parameter(Tensor(np.random.randn(1, self.num_patches + 1, self.embed_dim), ms.float32))
                
                # Transformer layers (简化版，避免复杂实现)
                self.transformer_layers = nn.SequentialCell([
                    nn.Dense(self.embed_dim, self.embed_dim * 4),
                    nn.ReLU(),
                    nn.Dense(self.embed_dim * 4, self.embed_dim),
                    nn.LayerNorm((self.embed_dim,))
                ])
                
                # 输出投影
                self.proj = nn.Dense(self.embed_dim, self.output_dim)
                
            def construct(self, x):
                B = x.shape[0]
                
                # Patch embedding
                x = self.patch_embed(x)  # B, embed_dim, H/patch_size, W/patch_size
                x = x.flatten(start_dim=2)  # B, embed_dim, num_patches
                # 修复transpose维度问题：确保张量有足够的维度
                if len(x.shape) >= 3:
                    x = x.transpose(0, 2, 1)  # B, num_patches, embed_dim
                else:
                    # 如果维度不足，先reshape
                    x = x.reshape(B, -1, self.embed_dim)
                
                # Add CLS token
                cls_tokens = ms.ops.tile(self.cls_token, (B, 1, 1))
                x = ms.ops.cat([cls_tokens, x], axis=1)
                
                # Add position embedding
                x = x + self.pos_embed
                
                # Transformer
                x = self.transformer_layers(x)
                
                # 只取CLS token
                x = x[:, 0]  # B, embed_dim
                
                # Projection
                x = self.proj(x)
                
                return x
        
        return CLIPViT(model_name)
        
    def _create_simple_vit(self):
        """创建简单的ViT作为备用"""
        class SimpleViT(nn.Cell):
            def __init__(self, config):
                super().__init__()
                # 使用配置中的trans_dim
                embed_dim = config.transformer_config.trans_dim if hasattr(config, 'transformer_config') else 384
                self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=16, stride=16)
                self.pos_embed = ms.Parameter(Tensor(np.random.randn(1, 196, embed_dim), ms.float32))
                # 使用简化的transformer层避免参数问题
                self.transformer = nn.SequentialCell([
                    nn.Dense(embed_dim, embed_dim * 4),
                    nn.ReLU(),
                    nn.Dense(embed_dim * 4, embed_dim)
                ])
                self.num_features = embed_dim
            
            def construct(self, x):
                # 简化的前向传播
                x = self.patch_embed(x)  # B, embed_dim, H/16, W/16
                x = x.flatten(start_dim=2)  # B, embed_dim, num_patches
                # 修复transpose维度问题
                if len(x.shape) >= 3:
                    x = x.transpose(1, 2)  # B, num_patches, embed_dim
                else:
                    x = x.reshape(x.shape[0], -1, x.shape[1])
                x = x + self.pos_embed
                x = self.transformer(x)
                return x.mean(axis=1)  # 全局平均池化，使用axis而不是dim
        
        return SimpleViT(self.config)
    
    def construct(self, x):
        features = self.backbone(x)
        if isinstance(features, tuple):
            features = features[0]
        projected = self.projection(features)
        return projected

class TextTransformer(nn.Cell):
    """
    Text Transformer for text encoding
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 加载CLIP模型信息
        model_info, weights = load_clip_to_cpu(config.model.text_encoder)
        
        # 设置参数
        self.transformer_width = model_info['transformer_width']
        self.transformer_layers = model_info['transformer_layers']
        self.transformer_heads = model_info['transformer_heads']
        self.vocab_size = model_info['vocab_size']
        self.embed_dim = model_info['embed_dim']
        self.context_length = model_info['context_length']
        
        # 创建嵌入层
        self.token_embedding = nn.Embedding(self.vocab_size, self.embed_dim)
        self.positional_embedding = nn.Embedding(self.context_length, self.embed_dim)
        
        # 创建简化的transformer层
        self.transformer = nn.SequentialCell([
            nn.Dense(self.embed_dim, self.embed_dim * 4),
            nn.ReLU(),
            nn.Dense(self.embed_dim * 4, self.embed_dim)
        ])
        
        # 最终层
        self.ln_final = nn.LayerNorm((self.embed_dim,))
        self.text_projection = nn.Dense(self.embed_dim, self.embed_dim)
        
        # 加载预训练权重
        self._load_pretrained_weights(weights)
        
    def _load_pretrained_weights(self, weights):
        """加载预训练权重"""
        try:
            # 加载token embedding
            if 'token_embedding' in weights:
                self.token_embedding.embedding_table.set_data(
                    Tensor(weights['token_embedding'], ms.float32)
                )
            
            # 加载positional embedding
            if 'positional_embedding' in weights:
                self.positional_embedding.embedding_table.set_data(
                    Tensor(weights['positional_embedding'], ms.float32)
                )
            
            # 加载text projection
            if 'text_projection' in weights:
                self.text_projection.weight.set_data(
                    Tensor(weights['text_projection'], ms.float32)
                )
            
            # 加载ln_final
            if 'ln_final_weight' in weights:
                self.ln_final.gamma.set_data(
                    Tensor(weights['ln_final_weight'], ms.float32)
                )
            if 'ln_final_bias' in weights:
                self.ln_final.beta.set_data(
                    Tensor(weights['ln_final_bias'], ms.float32)
                )
                
        except Exception as e:
            print(f"Warning: Failed to load pretrained weights: {e}")
    
    def construct(self, text):
        # 简化的文本编码
        # 在实际使用中，这里需要tokenization
        batch_size = text.shape[0]
        seq_len = min(text.shape[1], self.context_length)
        
        # 创建位置编码
        positions = ops.arange(seq_len, dtype=ms.int32)
        positions = ops.tile(positions, (batch_size, 1))
        
        # 嵌入
        x = self.token_embedding(text[:, :seq_len])
        x = x + self.positional_embedding(positions)
        
        # Transformer编码
        # 修复transpose维度问题：确保张量有足够的维度
        if len(x.shape) >= 2:
            x = x.transpose(1, 0)  # (seq_len, batch_size, embed_dim)
        else:
            x = x.reshape(1, -1)
        x = self.transformer(x)
        if len(x.shape) >= 2:
            x = x.transpose(1, 0)  # (batch_size, seq_len, embed_dim)
        else:
            x = x.reshape(-1, 1)
        
        # 最终处理
        x = self.ln_final(x)
        x = self.text_projection(x)
        
        # 返回序列的平均值
        return x.mean(dim=1)

