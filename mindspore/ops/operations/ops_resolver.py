# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

import importlib
import os
import inspect

class ResolveOp:
    """
    Works as a proxy.
    When CALLED on an instance of this class, resolve the parameter to the corresponding white block op or black block op.

    example:
    ops_selector = ResolveOp.new_ops_selector("black.ops.packagename", "white.ops.packagename")
    
    @ops_selector
    class ReduceMean: pass
    """
    WHITE_BLOCK = "W"
    BLACK_BLOCK = "B"
    DEFAULT_OP_TYPE = BLACK_BLOCK
    KW_STR = "op_type"
    ENV_STR = "OP_TYPE"

    """
    We have 4 ways to control the op type:
        (1). call the real op with a parameter `op_type='B'` or `op_type='W'`
        (2). with the second parameter passed to the constructor of this class, like `ResolveOp(xx, 'B', xx, xx) or ResolveOp(xx, 'W', xx, xx)`
        (3). with the environment variable OP_TYPE=B or OP_TYPE=W
        (4). default op_type is "B"
    the order of highest priority to lowest priority is (1), (2), (3), (4)
    """
    def __init__(self, op, config_optype, black_block_pkg, white_block_pkg):
        self.op_name = op.__name__
        self.config_optype = config_optype
        self.white_block_pkg = white_block_pkg
        self.black_block_pkg = black_block_pkg
    
    def __call__(self, *args, **kwargs):
        if (ResolveOp.KW_STR in kwargs):
            _op_type = kwargs.get(ResolveOp.KW_STR)
        elif self.config_optype is not None:
            _op_type = self.config_optype
        else:
            _op_type = os.getenv(ResolveOp.ENV_STR, ResolveOp.DEFAULT_OP_TYPE)
        kwargs.pop(ResolveOp.KW_STR, None)
        if _op_type == ResolveOp.WHITE_BLOCK:
            pkg = self.white_block_pkg
        else:
            pkg = self.black_block_pkg
        op = getattr(importlib.import_module(pkg, __package__), self.op_name)
        return op(*args, **kwargs)

    @staticmethod
    def new_ops_selector(black_block_pkg, white_block_pkg):
        
        def ops_selector(cls_or_optype):

            _black_block_pkg = black_block_pkg
            _white_block_pkg = white_block_pkg

            def direct_arg(): 
                darg = None
                if  cls_or_optype is None:
                    darg = os.getenv(ResolveOp.ENV_STR)
                elif  not inspect.isclass(cls_or_optype):
                    darg = cls_or_optype
                return darg

            if direct_arg() is not None:
                def deco_cls(_real_cls):
                    return ResolveOp(_real_cls, direct_arg(), _black_block_pkg, _white_block_pkg)
                
                return deco_cls
            else:
                return ResolveOp(cls_or_optype, direct_arg(), _black_block_pkg, _white_block_pkg)

        return ops_selector