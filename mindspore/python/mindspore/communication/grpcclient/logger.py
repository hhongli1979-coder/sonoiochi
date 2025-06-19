#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#  Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
'''
日志logger类
'''

import logging
import time
import sys
import os
from . import config


# 获取当前用户目录
home_dir = os.path.expanduser('~')
# 获取simulator_config.json文件路径
log_path = os.path.join(home_dir, 'simulator', 'log')
# 实例化配置类
config = config.Config()
# 文件日志级别
file_level = getattr(logging, config.log_file.upper(), logging.DEBUG)
console_level = getattr(logging, config.log_console.upper(), logging.WARNING)


class Logger(object):
    def __init__(self):
        # 获取时间
        time_part = time.strftime('%Y_%m_%d')
        # 获取进程号
        pid = os.getpid()
        # 文件的命名
        self.logname = os.path.join(log_path, f'grpc_client_{time_part}_{pid}.log')
        logging.basicConfig()
        # 创建日志记录器
        self.logger = logging.getLogger('pta-grpc-client')
        # 设置日志记录器的最低级别为DEBUG
        self.logger.setLevel(logging.DEBUG)
        self.logger.propagate = False
        # 创建文件处理器
        file_handler = logging.FileHandler(self.logname)
        file_handler.setLevel(file_level)
        # 创建控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(console_level)
        # 创建格式化器
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        # 避免重复添加处理器
        if not self.logger.handlers:
            # 将处理器添加到记录器
            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)
    
    def debug(self, message, *args, **kwargs):
        """
        记录DEBUG级别的日志。
        
        Args:
            message (str): 日志消息的格式字符串（例如："Connection established: %s:%d"）。
            *args: 用于填充格式字符串的参数（例如：ip, port）。
            **kwargs: 可选额外参数（例如：exc_info=True 用于记录异常）。
        """
        self.logger.debug(message, *args, **kwargs)
    
    def info(self, message, *args, **kwargs):
        """
        记录INFO级别的日志。
        """
        self.logger.info(message, *args, **kwargs)
    
    def warning(self, message, *args, **kwargs):
        """
        记录WARNING级别的日志。
        """
        self.logger.warning(message, *args, **kwargs)
    
    def error(self, message, *args, **kwargs):
        """
        记录ERROR级别的日志。
        """
        self.logger.error(message, *args, **kwargs)
    
    def exception(self, message, *args, **kwargs):
        # 自动记录异常堆栈
        self.logger.exception(message, *args, **kwargs)


logger_singleton = Logger()