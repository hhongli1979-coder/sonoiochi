# get_memory.py
import subprocess
import psutil
import time
import sys

def monitor_process_memory(target_pid, interval=0.1):
    """
    监控指定进程的内存占用情况。
    :param target_pid: 要监控的进程的 PID
    :param interval: 每次监控的时间间隔（秒）
    """
    try:
        process = psutil.Process(target_pid)
    except psutil.NoSuchProcess:
        print(f"进程 {target_pid} 不存在")
        return

    max_rss = 0  # 记录内存峰值（驻留集大小，RSS）
    count = 0 
    try:
        while count < 100:
            if process.status() == psutil.STATUS_ZOMBIE:
                break

            memory_info = process.memory_info()
            rss = memory_info.rss / (1024 ** 2)  # 驻留集大小（RSS），单位为 MB
            max_rss = max(max_rss, rss)
            # 想要查看内存增长过程，可以把下面的print打印。
            #print(f"进程 {target_pid} 的当前驻留集大小（RSS）: {rss:.2f} MB，峰值: {max_rss:.2f} MB")
            time.sleep(interval)
            count += 1
    except psutil.NoSuchProcess:
        print(f"进程 {target_pid} 已结束，监控结束")
    except KeyboardInterrupt:
        print(f"监控结束，进程 {target_pid} 的内存峰值（RSS）: {max_rss:.2f} MB")

    print(f"进程 {target_pid} 已完全结束，最终内存峰值（RSS）: {max_rss:.2f} MB")

if __name__ == "__main__":
    # 启动目标进程
    target_pid = int(sys.argv[1])
    print(f"目标进程 PID: {target_pid}")

    # 监控目标进程的内存占用
    monitor_process_memory(target_pid)
