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


class Optimizer:
    def __init__(self, workspace, plan, debug, pr_stats, pr_details):
        self.ws = workspace
        self.opt_plan = plan
        self.opt_graph = plan.graph
        self.opt_root = plan.root
        self.debug = debug
        self.pr_stats = pr_stats
        self.pr_details = pr_details

    def run(self):
        # Done nothing at this time
        if self.debug:
            print("=== Physical Plan (after Optimizer) ===")
            print(self.opt_plan.print(self.opt_root, self.pr_stats, self.pr_details))

        return self.opt_plan
