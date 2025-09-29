"""
3D CAD生成和导出模块
"""
import torch
import numpy as np
from pathlib import Path
from typing import Union, Optional, Tuple
from config import Config

# 可选依赖
try:
    import trimesh
    HAS_TRIMESH = True
except ImportError:
    HAS_TRIMESH = False
    print("警告: trimesh 未安装，3D网格生成功能受限")

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False
    print("警告: open3d 未安装，点云处理功能受限")

class CADGenerator:
    """3D CAD生成器"""
    
    def __init__(self, config=None):
        self.config = config or Config()
        
    def voxels_to_mesh(self, voxels: torch.Tensor, threshold: float = 0.5):
        """
        将体素转换为网格
        
        Args:
            voxels: [1, 1, H, W, D] 体素数据
            threshold: 阈值
            
        Returns:
            mesh: 三角网格或None
        """
        if not HAS_TRIMESH:
            print("警告: trimesh 未安装，无法生成网格")
            return None
            
        # 转换为numpy数组
        voxels_np = voxels.squeeze().cpu().numpy()
        
        # 应用阈值
        binary_voxels = voxels_np > threshold
        
        # 使用marching cubes算法生成网格
        try:
            vertices, faces, _, _ = trimesh.voxel.marching_cubes(binary_voxels)
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
            
            # 清理网格
            mesh.remove_duplicate_faces()
            mesh.remove_degenerate_faces()
            mesh.remove_unreferenced_vertices()
            
            return mesh
        except Exception as e:
            print(f"网格生成失败: {e}")
            # 返回一个简单的立方体作为fallback
            return trimesh.creation.box()
    
    def voxels_to_point_cloud(self, voxels: torch.Tensor, threshold: float = 0.5) -> np.ndarray:
        """
        将体素转换为点云
        
        Args:
            voxels: [1, 1, H, W, D] 体素数据
            threshold: 阈值
            
        Returns:
            points: [N, 3] 点云坐标
        """
        # 转换为numpy数组
        voxels_np = voxels.squeeze().cpu().numpy()
        
        # 找到体素位置
        indices = np.where(voxels_np > threshold)
        
        if len(indices[0]) == 0:
            # 如果没有体素，返回空点云
            return np.array([]).reshape(0, 3)
        
        # 转换为3D坐标
        points = np.column_stack(indices)
        
        # 归一化到[-1, 1]范围
        resolution = voxels_np.shape[0]
        points = (points / resolution) * 2 - 1
        
        return points
    
    def save_mesh(self, mesh, output_path: str, 
                  format: str = "obj") -> None:
        """
        保存网格到文件
        
        Args:
            mesh: 三角网格
            output_path: 输出路径
            format: 文件格式 (obj, ply, stl)
        """
        if mesh is None:
            print("警告: 网格为空，跳过保存")
            return
            
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format.lower() == "obj":
            mesh.export(str(output_path))
        elif format.lower() == "ply":
            mesh.export(str(output_path))
        elif format.lower() == "stl":
            mesh.export(str(output_path))
        else:
            raise ValueError(f"不支持的文件格式: {format}")
        
        print(f"网格已保存到: {output_path}")
    
    def save_point_cloud(self, points: np.ndarray, output_path: str, 
                        format: str = "ply") -> None:
        """
        保存点云到文件
        
        Args:
            points: [N, 3] 点云坐标
            output_path: 输出路径
            format: 文件格式 (ply, pcd, xyz)
        """
        if len(points) == 0:
            print("警告: 点云为空，跳过保存")
            return
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format.lower() == "ply" and HAS_OPEN3D:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            o3d.io.write_point_cloud(str(output_path), pcd)
        elif format.lower() == "pcd" and HAS_OPEN3D:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            o3d.io.write_point_cloud(str(output_path), pcd)
        elif format.lower() == "xyz":
            np.savetxt(output_path, points, fmt='%.6f')
        else:
            if not HAS_OPEN3D and format.lower() in ["ply", "pcd"]:
                print(f"警告: open3d 未安装，无法保存 {format} 格式，改为保存为 xyz 格式")
                output_path = output_path.with_suffix('.xyz')
                np.savetxt(output_path, points, fmt='%.6f')
            else:
                raise ValueError(f"不支持的文件格式: {format}")
        
        print(f"点云已保存到: {output_path}")
    
    def generate_cad(self, voxels: torch.Tensor, output_dir: str, 
                    prefix: str = "generated_cad") -> dict:
        """
        生成3D CAD文件
        
        Args:
            voxels: [1, 1, H, W, D] 体素数据
            output_dir: 输出目录
            prefix: 文件前缀
            
        Returns:
            output_files: 生成的文件路径字典
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_files = {}
        
        # 生成网格
        try:
            mesh = self.voxels_to_mesh(voxels)
            
            if mesh is not None:
                # 保存不同格式的网格
                for format in ["obj", "ply", "stl"]:
                    output_path = output_dir / f"{prefix}.{format}"
                    self.save_mesh(mesh, str(output_path), format)
                    output_files[f"mesh_{format}"] = str(output_path)
            else:
                print("网格生成失败，跳过网格保存")
                
        except Exception as e:
            print(f"网格生成失败: {e}")
        
        # 生成点云
        try:
            points = self.voxels_to_point_cloud(voxels)
            
            # 保存不同格式的点云
            for format in ["ply", "pcd", "xyz"]:
                output_path = output_dir / f"{prefix}_points.{format}"
                self.save_point_cloud(points, str(output_path), format)
                output_files[f"points_{format}"] = str(output_path)
                
        except Exception as e:
            print(f"点云生成失败: {e}")
        
        return output_files
    
    def visualize_voxels(self, voxels: torch.Tensor, output_path: Optional[str] = None) -> None:
        """
        可视化体素数据
        
        Args:
            voxels: [1, 1, H, W, D] 体素数据
            output_path: 可视化图像保存路径
        """
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
            
            voxels_np = voxels.squeeze().cpu().numpy()
            
            # 创建3D图形
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')
            
            # 找到体素位置
            indices = np.where(voxels_np > 0.5)
            
            if len(indices[0]) > 0:
                # 绘制体素
                ax.scatter(indices[0], indices[1], indices[2], 
                          c=voxels_np[indices], cmap='viridis', alpha=0.6)
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title('Generated 3D CAD Voxels')
            
            if output_path:
                plt.savefig(output_path, dpi=300, bbox_inches='tight')
                print(f"可视化图像已保存到: {output_path}")
            
            plt.close()  # 关闭图形以释放内存
            
        except Exception as e:
            print(f"可视化生成失败: {e}")
