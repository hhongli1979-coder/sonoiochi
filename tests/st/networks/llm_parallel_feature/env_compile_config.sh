#!/bin/bash
# Copyright 2024 Huawei Technologies Co., Ltd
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

python - << EOF

import importlib
import os
import sys
import re
import mindspore

##################################################
#          MODIFY COMPILE CONFIG BEGIN
##################################################



os.environ['MS_JIT'] = 'COMPILE_PROFILE:1,COMPILE_PROFILE_FINISH_ACTION:validate'



##################################################
#          MODIFY COMPILE CONFIG END
##################################################
EOF
