# Copyright 2022-2022 Huawei Technologies Co., Ltd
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
The msadvisor analyzer.
"""

import os
import subprocess

from mindspore.profiler.common.validator.validate_path import validate_and_normalize_path


class Msadvisor:
    """
    The interface to call msadvisor(CANN) by command line.
    """
    def __init__(self, job_id, output_path, rank_id):
        self._job_id, self._device_id = job_id.split("/")
        self._output_path = output_path
        self._rank_id = rank_id

    def call_msadvisor(self):
        """
        call Msadvisor by command line.
        """
        output_path = os.path.join(self._output_path, "msadvisor")
        output_path = os.path.join(output_path, self._device_id)
        output_path = validate_and_normalize_path(output_path)
        subprocess.run(["msadvisor", "-d", output_path, "-c", "all"])

