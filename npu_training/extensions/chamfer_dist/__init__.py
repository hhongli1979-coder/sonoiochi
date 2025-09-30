# -*- coding: utf-8 -*-
# @Author: Thibault GROUEIX
# @Date:   2019-08-07 20:54:24
# @Last Modified by:   Haozhe Xie
# @Last Modified time: 2019-12-18 15:06:25
# @Email:  cshzxie@gmail.com

# MindSpore版本的Chamfer Distance实现
from .chamfer_distance_mindspore import ChamferDistanceL1, ChamferDistanceL2

# 为了保持向后兼容性，保留原有的类名
__all__ = ['ChamferDistanceL1', 'ChamferDistanceL2']

