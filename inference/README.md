# 3D CAD生成系统

一个基于深度学习的多模态3D CAD生成系统，可以从3D点云和图像输入生成3D CAD模型。

## 功能特性

- 🎯 **多模态输入**: 支持3D点云和图像输入
- 🧠 **深度学习**: 基于Transformer的多模态融合网络
- 🎨 **3D生成**: 生成高质量的3D CAD模型
- 📁 **多格式输出**: 支持OBJ、PLY、STL等格式
- ⚡ **高效推理**: 优化的推理流程
- 🔧 **易于使用**: 简单的API接口

## 项目结构

```
├── config.py              # 配置文件
├── model.py               # 模型定义
├── data_processing.py     # 数据处理模块
├── cad_generator.py       # 3D CAD生成模块
├── inference.py           # 主推理脚本
├── example_usage.py       # 使用示例
├── requirements.txt       # 依赖包
└── README.md             # 项目说明
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 基本使用

```python
from inference import CADInference

# 初始化推理器
inference = CADInference()

# 生成3D CAD
output_files = inference.generate_cad(
    point_cloud_path="input.ply",
    image_path="input.jpg",
    output_dir="outputs",
    prefix="my_cad"
)
```

### 2. 命令行使用

```bash
# 使用点云和图像生成CAD
python inference.py --point_cloud input.ply --image input.jpg --output_dir outputs

# 仅使用点云生成CAD
python inference.py --point_cloud input.ply --output_dir outputs

# 仅使用图像生成CAD
python inference.py --image input.jpg --output_dir outputs

# 指定模型文件
python inference.py --point_cloud input.ply --image input.jpg --model path/to/model.ckpt
```

### 3. 运行示例

```bash
python example_usage.py
```

## 支持的输入格式

### 点云格式
- `.ply` - PLY格式
- `.pcd` - PCD格式
- `.xyz` - XYZ格式
- `.txt` - 文本格式

### 图像格式
- `.jpg` - JPEG格式
- `.png` - PNG格式
- `.bmp` - BMP格式

## 输出格式

### 3D模型格式
- `.obj` - OBJ格式
- `.ply` - PLY格式
- `.stl` - STL格式

### 点云格式
- `.ply` - PLY格式
- `.pcd` - PCD格式
- `.xyz` - XYZ格式

### 可视化
- `.png` - 3D体素可视化图像

## 配置选项

在 `config.py` 中可以配置以下参数：

```python
class Config:
    # 模型路径
    MODEL_DIR = "multimodal_cpu_512d_8h/checkpoints"
    BEST_MODEL_PATH = MODEL_DIR / "best_acc_multimodal.ckpt"
    
    # 输入配置
    INPUT_POINT_CLOUD_SIZE = 1024  # 点云点数
    INPUT_IMAGE_SIZE = (224, 224)  # 图像尺寸
    
    # 输出配置
    OUTPUT_CAD_RESOLUTION = 64     # 3D CAD体素分辨率
    OUTPUT_DIR = "outputs"         # 输出目录
    
    # 设备配置
    DEVICE = "cuda"  # 或 "cpu"
```

## 模型架构

系统采用多模态融合架构：

1. **点云编码器**: 使用MLP提取点云特征
2. **图像编码器**: 使用ResNet50提取图像特征
3. **多模态融合**: 使用Transformer进行特征融合
4. **3D生成器**: 使用3D转置卷积生成体素

## 使用示例

### 示例1: 基本使用

```python
from inference import CADInference

# 初始化
inference = CADInference()

# 生成CAD
output_files = inference.generate_cad(
    point_cloud_path="chair.ply",
    image_path="chair.jpg"
)

print("生成的文件:")
for file_type, file_path in output_files.items():
    print(f"  {file_type}: {file_path}")
```

### 示例2: 自定义配置

```python
from config import Config
from inference import CADInference

# 自定义配置
config = Config()
config.OUTPUT_CAD_RESOLUTION = 128
config.DEVICE = "cuda"

# 初始化
inference = CADInference(config)

# 生成CAD
output_files = inference.generate_cad(
    point_cloud_path="table.ply",
    image_path="table.jpg",
    output_dir="high_res_outputs"
)
```

### 示例3: 批量处理

```python
import os
from pathlib import Path

# 批量处理
input_dir = Path("input_data")
output_dir = Path("batch_outputs")

for i, file_path in enumerate(input_dir.glob("*.ply")):
    image_path = file_path.with_suffix(".jpg")
    
    if image_path.exists():
        output_files = inference.generate_cad(
            point_cloud_path=str(file_path),
            image_path=str(image_path),
            output_dir=str(output_dir / f"sample_{i}"),
            prefix=f"batch_cad_{i}"
        )
```

## 性能优化

### GPU加速
```python
# 使用GPU
config = Config()
config.DEVICE = "cuda"
inference = CADInference(config)
```

### 批量处理
```python
# 批量处理多个样本
for i in range(batch_size):
    output_files = inference.generate_cad(
        point_cloud_path=point_cloud_paths[i],
        image_path=image_paths[i],
        output_dir=f"outputs/batch_{i}"
    )
```

## 故障排除

### 常见问题

1. **CUDA内存不足**
   ```python
   config.DEVICE = "cpu"  # 使用CPU
   ```

2. **模型文件不存在**
   - 确保模型文件路径正确
   - 检查 `multimodal_cpu_512d_8h/checkpoints/` 目录

3. **输入文件格式不支持**
   - 检查文件格式是否在支持列表中
   - 确保文件没有损坏

### 调试模式

```python
import torch
torch.autograd.set_detect_anomaly(True)  # 启用异常检测
```

## 贡献

欢迎提交Issue和Pull Request！

## 许可证

MIT License

## 联系方式

如有问题，请提交Issue或联系开发者。
