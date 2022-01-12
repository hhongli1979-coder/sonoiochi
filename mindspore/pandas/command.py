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
from . import config
from .compiler.logical_plan import LogicalPlan as lp
from .compiler.graph import DirectedGraph


def explain(node):
    print(lp.explain(node.node_id))


def explain_detail(node):
    print(lp.explain(node.node_id, concise=False))


def run(node):
    """
    pandas script
        |
     +-------+
     | Parse | -> Pre-validated plan
     +-------+       |
               +----------+
               | Semantic |
               |  check   | -> Validated logical plan
               +----------+       |
                            +-----------+
                            | Normalize | -> Normalized logical plan
                            +-----------+      |
                                          +---------+
                                          | Rewrite | -> Optimal logical plan
                                          +---------+       |
                                                      +----------+
                                                      | Optimize | -> Physical plan
                                                      +----------+       |
                                                                   +-------+
                                                                   | Build | -> Byte code
                                                                   +-------+     |
                                                                             +-----+
                                                                             | Run |
                                                                             +-----+
                                                                                 |
    Result <---------------------------------------------------------------------+

    """
    config.mode = 'eager'

    node_id = node.node_id
    # Perform semantic checking
    # This phase does not modify the input plan. It only flags the first error, if any.
    lp.check(node_id)
    # Transform the input plan into a normalized form
    graph1 = DirectedGraph()
    normalized_plan = lp.normalize(graph1, node_id)
    # Run the rule-based optimizer to rewrite the normalized plan into an optimal plan
    graph2 = DirectedGraph()
    optimal_plan = lp.rewrite(graph2, normalized_plan)
    # Run the cost-based optimizer to pick the lowest cost physical plan
    graph3 = DirectedGraph()
    physical_plan = lp.optimize(graph3, optimal_plan)
    # No "Build" phase yet.
    # We run the plan by processing each operator in the plan in post-order
    result = lp.run(physical_plan)

    config.mode = 'lazy'
    return result
