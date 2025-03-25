import time
from dataclasses import dataclass
from typing import Dict, List

@dataclass
class FSDPProfilerStats:
    """FSDP性能统计"""
    all_gather_time: float = 0
    reduce_scatter_time: float = 0
    forward_time: float = 0
    backward_time: float = 0
    num_all_gathers: int = 0
    num_reduce_scatters: int = 0
    peak_memory: float = 0

class FSDPProfiler:
    """FSDP性能分析器"""
    
    def __init__(self):
        self.stats = FSDPProfilerStats()
        self._start_time = None
        
    def start_event(self, event_type: str):
        """开始记录事件"""
        self._start_time = time.time()
        
    def end_event(self, event_type: str):
        """结束记录事件"""
        if self._start_time is None:
            return
            
        duration = time.time() - self._start_time
        if event_type == "all_gather":
            self.stats.all_gather_time += duration
            self.stats.num_all_gathers += 1
        elif event_type == "reduce_scatter":
            self.stats.reduce_scatter_time += duration
            self.stats.num_reduce_scatters += 1
        elif event_type == "forward":
            self.stats.forward_time += duration
        elif event_type == "backward":
            self.stats.backward_time += duration
            
        # 记录峰值内存
        self.stats.peak_memory = max(
            self.stats.peak_memory,
            ms.cuda.max_memory_allocated()
        )
        
    def report(self) -> Dict[str, float]:
        """生成性能报告"""
        return {
            "all_gather_time": self.stats.all_gather_time,
            "reduce_scatter_time": self.stats.reduce_scatter_time,
            "forward_time": self.stats.forward_time,
            "backward_time": self.stats.backward_time,
            "num_all_gathers": self.stats.num_all_gathers,
            "num_reduce_scatters": self.stats.num_reduce_scatters,
            "peak_memory_gb": self.stats.peak_memory / 1024**3
        } 