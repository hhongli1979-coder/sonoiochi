#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#  Copyright (c) Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.

import json
import os


class Config:
    """Config类是一个读取以及存储相关配置项的类。
    
    ~/simulator/config/simulator_config.json配置文件中有很多配置项,
    Config类负责读取其中所有的配置项, 包括Dayu宿主机ip, Dayu通信端口,
    以及用户名等。
    """
    def __init__(self) -> None:
        # 服务器真实ip
        self.real_ip = None
        # Dayu所在服务器ip
        self.dayu_ip = None
        # Master-gRPC服务端服务器ip
        self.master_ip = None
        # Dayu对外使用端口
        self.dayu_port = None
        # Master-gRPC服务端服务器监测的端口
        self.master_port = None
        # 需要连接的服务器的ssh使用端口，一般为22
        self.ssh_port = None
        # Dayu所在服务器的用户名
        self.usr_name = None
        # DCN2.0_lite.exe所在路径，不包含DCN2.0_lite.exe
        self.dcn_file_path = None
        # Dayu容器名称
        self.docker_name = None
        # 写入文件的日志级别
        self.log_file = None
        # 控制台的日志级别
        self.log_console = None
        # 读取配置文件加载配置项
        self.load_config()
    
    def load_config(self) -> None:
        '''
        读取simulator_config.json配置文件中的各个配置项
        '''
        # 获取当前用户目录
        home_dir = os.path.expanduser('~')
        # 获取simulator_config.json文件路径
        config_file = os.path.join(home_dir, 'simulator', 'config', 'simulator_config.json')
        # 读取配置文件
        with open(config_file, 'r') as file:
            config = json.load(file)
        if 'server_ip' not in config:
            raise ValueError("The 'server_ip' item is missing in the simulator_config file. The program stops running.")
        self.real_ip = config.get('server_ip')
        if 'dayu_container_ip' not in config:
            raise ValueError("The 'dayu_container_ip' item is missing in the simulator_config file. \
                            The program stops running.")
        self.dayu_ip = config.get('dayu_container_ip')
        if 'dayu_master_ip' not in config:
            raise ValueError("The 'dayu_master_ip' item is missing in the simulator_config file. \
                            The program stops running.")
        self.master_ip = config.get('dayu_master_ip')
        self.ssh_port = config.get('ssh_port', 22)
        if 'port' not in config:
            raise ValueError("The 'dayu_port' item is missing in the simulator_config file. The program stops running.")
        self.dayu_port = config.get('port')
        if 'dayu_master_port' not in config:
            raise ValueError("The 'dayu_master_port' item is missing in the simulator_config file. \
                            The program stops running.")
        self.master_port = config.get('dayu_master_port', 50051)
        if 'username' not in config:
            raise ValueError("The 'username' item is missing in the simulator_config file. The program stops running.")
        self.usr_name = config.get('username')
        self.dcn_file_path = config.get('dcn_file_path', '/usr/dayu/testcase/Rank_8/')
        self.docker_name = config.get('dayu_container_name', 'dayu_env')
        # 从配置文件中读取写入文件和输出到控制台的文件级别
        if 'file_level' not in config:
            raise ValueError("The 'file_level' item is missing in the simulator_config file. \
                            The program stops running.")
        self.log_file = config.get('file_level')
        if 'console_level' not in config:
            raise ValueError("The 'console_level' item is missing in the simulator_config file. \
                            The program stops running.")
        self.log_console = config.get('console_level')