# Copyright 2022 Huawei Technologies Co., Ltd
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
from .compiler.workspace import WorkSpace as ws
import mindspore.pandas as mpd


def explain(node):
    print(ws.explain(node))


def explain_detail(node):
    print(ws.explain(node, pr_stats=False, pr_details=True))


def explain_stats(node):
    print(ws.explain(node, pr_stats=True, pr_details=False))


def explain_full(node):
    print(ws.explain(node, pr_stats=True, pr_details=True))


def run(node, debug=False):
    if mpd.config.mode == 'lazy':
        result = ws.run(node, debug=debug)
        return result
    else:
        # no-op
        return node


def debug(node, pr_stats=False, pr_details=False, pr_runtime=False):
    result = ws.run(node, True, pr_stats, pr_details)
    if pr_runtime:
        ws.show_snapshot()
    return result


def disable(phase, op, rule):
    ws.disable(phase, op, rule)


def enable(phase, op, rule):
    ws.enable(phase, op, rule)
