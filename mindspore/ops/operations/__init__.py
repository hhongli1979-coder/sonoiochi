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

"""
Primitive operator classes.

A collection of operators to build nerual networks or computing functions.
"""

from . import thor_ops, _quant_ops, array_ops, other_ops, nn_ops, random_ops, comm_ops, debug_ops, control_ops, inner_ops, math_ops
from .array_ops import *
from ._quant_ops import *
from .other_ops import *
from .nn_ops import *
from .random_ops import *
from .comm_ops import *
from .debug_ops import *
from .control_ops import *
from .inner_ops import *
from .math_ops import *
from .thor_ops import *

__all__ = []
__all__.extend(array_ops.__all__)
__all__.extend(thor_ops.__all__)
__all__.extend(other_ops.__all__)
__all__.extend(nn_ops.__all__)
__all__.extend(random_ops.__all__)
__all__.extend(comm_ops.__all__)
__all__.extend(debug_ops.__all__)
__all__.extend(control_ops.__all__)
__all__.extend(inner_ops.__all__)
__all__.extend(math_ops.__all__)
__all__.extend(_quant_ops.__all__)
__all__.sort()
