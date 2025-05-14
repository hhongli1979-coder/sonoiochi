#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#  Copyright (c) Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.

import os
import time
import grpc
from . import config
from .logger import logger_singleton as logger
from . import master_controler_pb2
from . import master_controler_pb2_grpc


class Client:
    '''
    gRPC客户端的实现。主要包含两个功能:
    ClientStartDayu: 向gRPC服务端发送启动Dayu的信息, 主要是Rank 0进程调用
    GetDayuStatus: 所有进程向gRPC服务端发送获取Dayu状态的消息, 消息返回Dayu即就绪
    '''
    def __init__(self) -> None:
        '''
        初始化Client类的实例时, 创建gRPC通道和客户端存根
        '''
        self.config = config.Config()
        # 最大重连次数
        self.max_retries = 5
        # 重连间隔
        self.retry_interval = 2
        # 超时时间
        self.timeout = 7200
        self.channel = None
        self.stub = None
        self._initialize_channel()
        
        self.logger = logger
        self.logger.debug('PTA gRPC Client | gRPC channel and stub was created successfully. | success | %s:%d', \
                    self.config.master_ip, self.config.master_port)
    
    def __del__(self):
        '''
        确保在删除客户端对象时关闭gRPC通道。
        '''
        self.close()

    def get_dayu_status(self) -> None:
        '''
        等待Master中的gRPC服务端推送Dayu就绪的消息
        '''
        try:
            # 接收通知消息
            notify_responses = self.stub.get_dayu_notify(master_controler_pb2.Empty())
            for notify_response in notify_responses:
                self.logger.debug('PTA gRPC Client | Received notification: %s | success | %s:%d', \
                            notify_response.notify, \
                            self.config.master_ip, \
                            self.config.master_port)
        except grpc.RpcError as e:
            self.logger.error('PTA gRPC Client | Failed to retrieve notifications after retries | error | %s:%d | %s', 
                          self.config.master_ip, self.config.master_port, e)

    def close(self) -> None:
        '''
        关闭gRPC通道
        '''
        if self.channel:
            self.channel.close()
            self.logger.debug('PTA gRPC Client | gRPC Client closed. | null |')

    def client_start_dayu(self, world_size:int) -> None:
        '''
        向Master中的gRPC服务端发送拉起Dayu的请求, 需要包含拉起Dayu的必要信息
        '''
        try:
            start_response = self._retry_connection(
                self.stub.start_dayu,
                master_controler_pb2.StartDayuRequest(\
                    ip=self.config.real_ip, \
                    dayu_ip=self.config.dayu_ip, \
                    ssh_port=self.config.ssh_port, \
                    usr_name=self.config.usr_name, \
                    dayu_path=self.config.dcn_file_path, \
                    dayu_name=self.config.docker_name, \
                    port=self.config.dayu_port, \
                    world_size=world_size
                ), 
                timeout=self.timeout
            )
            self.logger.info('PTA gRPC Client | Rank 0 send message to Master successfully. | success | %s:%d', \
                        self.config.master_ip, self.config.master_port)
        except grpc.RpcError as e:
            self.logger.error('PTA gRPC Client | Failed to start task | error | %s:%d | %s', \
                            self.config.master_ip, self.config.master_port, e)
    
    def report_back_up(self) -> None:
        '''
        向gRPCServer报告正在执行备份D过程
        '''
        try:
            report_response = self.stub.report_back_up(
                master_controler_pb2.ExecuteBackUp(
                    is_back_up=1
                ))
            self.logger.debug('PTA gRPC Client | Report back up successfully. | success | %s:%d', \
                        self.config.master_ip, self.config.master_port)
        except grpc.RpcError as e:
            self.logger.error('PTA gRPC Client | Failed to report back up | error | %s:%d | %s', \
                            self.config.master_ip, self.config.master_port, e)

    def get_back_up_status(self) -> bool:
        '''
        获取备份D的状态
        '''
        try:
            get_back_up_status_response = self.stub.get_back_up_status(master_controler_pb2.Empty())
            flag = get_back_up_status_response.flag
            if flag == 1:
                self.logger.debug('PTA gRPC Client | Get back up status successfully. | success | %s:%d', \
                        self.config.master_ip, self.config.master_port)
                return True
            else:
                self.logger.debug('PTA gRPC Client | Get back up status successfully. | success | %s:%d', \
                        self.config.master_ip, self.config.master_port)
                return False
        except grpc.RpcError as e:
            self.logger.error('PTA gRPC Client | Failed to get back up status | error | %s:%d | %s', \
                            self.config.master_ip, self.config.master_port, e)
            return False
        
    def _initialize_channel(self):
        '''
        使用重新连接选项初始化gRPC channel和stub。
        '''
        self.channel = grpc.insecure_channel(
            f'{self.config.master_ip}:{self.config.master_port}',
            options=[
                # 保活时间ms
                ('grpc.keepalive_time_ms', 7200000),
                # no response的超时时间
                ('grpc.keepalive_timeout_ms', 1200000),
                # 重试之间的最大退避时间
                ('grpc.max_reconnect_backoff_ms', 16000)
            ]
        )
        self.stub = master_controler_pb2_grpc.MasterControlerServiceStub(self.channel)

    def _retry_connection(self, func, *args, **kwargs):
        '''
        尝试调用gRPC函数, 并在失败时重试。
        '''
        attempt = 0
        while attempt < self.max_retries:
            try:
                return func(*args, **kwargs)
            except grpc.RpcError as e:
                self.logger.warning('Attempt %d/%d failed with error: %s', attempt+1, self.max_retries, e)
                attempt += 1
                if attempt < self.max_retries:
                    self.logger.info('Retrying in %d seconds...', self.retry_interval)
                    time.sleep(self.retry_interval)
                else:
                    self.logger.error('Max retries reached. Unable to connect to %s:%d', \
                                    self.config.master_ip, self.config.master_port)
                    raise e