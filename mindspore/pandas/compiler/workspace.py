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
from . import DirectedGraph
from .checker import Checker
from .executor import Executor
from .optimizer import Optimizer
from .rewrite import Rewrite


class WorkSpace:
    dag = DirectedGraph()

    @classmethod
    def _cache(cls, node_id, result):
        result.node_id = node_id
        cls.dag.cache(node_id, result)

    @classmethod
    def explain(cls, plan, concise=True):
        node_id = plan.node_id
        out: str = ""
        out += "Plan:" + '\n'
        out += "=====" + '\n'
        out += cls.dag.print(node_id, concise)
        out += "== End ==" + '\n'

        """
        import networkx as nx
        import matplotlib.pyplot as plt
        nx.draw_networkx(cls.dag.graph, pos=nx.bipartite_layout(cls.dag.graph, set(cls.dag.graph[node])),
                         node_shape='s', node_size=450, node_color=None,
                         edge_color='y', arrows=True)
        plt.show()
        """

        return out

    @classmethod
    def _check(cls, workspace, root, debug):
        checker = Checker(workspace, root, debug)
        validated_plan = checker.run()
        return validated_plan

    @classmethod
    def _rewrite(cls, plan, debug):
        rewrite = Rewrite(plan, debug)
        logical_plan = rewrite.run()
        return logical_plan

    @classmethod
    def _optimize(cls, plan, debug):
        # TODO: Generate a physical plan from the logical plan
        optimizer = Optimizer(plan, debug)
        physical_plan = optimizer.run()
        return physical_plan

    @classmethod
    def _execute(cls, plan, debug):
        executor = Executor(plan, debug)
        result = executor.run()
        return result

    @classmethod
    def run(cls, node, debug=False):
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
        Result <---------------------------------------------------------+

        """

        from .. import config

        try:
            config.mode = 'eager'
            node_id = node.node_id
            # Perform semantic checking
            # This phase does not modify the input plan. It only flags the first error, if any.
            validated_plan = cls._check(cls.dag, node_id, debug)
            # Run the rule-based optimizer to rewrite the validated plan into an optimal logical plan
            logical_plan = cls._rewrite(validated_plan, debug)
            # Run the cost-based optimizer to pick the lowest cost physical plan
            physical_plan = cls._optimize(logical_plan, debug)
            # No "Build" phase yet.
            # We run the plan by processing each operator in the plan in post-order
            result = cls._execute(physical_plan, debug)
        finally:
            config.mode = 'lazy'

        # cache the result?
        cls._cache(node_id, result)
        return result
