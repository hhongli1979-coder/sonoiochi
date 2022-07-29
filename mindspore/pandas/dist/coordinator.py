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
import copy
import ray
import mindspore.pandas as mpd
import mindspore.pandas.dist.eager_executor as ex
from mindspore.pandas.compiler.query_plan import Operator, Function
from mindspore.pandas.compiler.function_factory import FunctionFactory as ff
from mindspore.pandas.compiler.query_compiler import QueryCompiler as qc

@ray.remote
class CoordinatorActor:
    def __init__(self, workspace, plan, debug, pr_stats, pr_details):
        if mpd.config.process_mode == 'batch':
            self.coordinator = BatchCoordinator(workspace, plan, debug, pr_stats, pr_details)
        else:
            self.coordinator = StreamCoordinator(workspace, plan, debug, pr_stats, pr_details)

    def run(self):
        return self.coordinator.run()


class BatchCoordinator:
    def __init__(self, workspace, plan, debug, pr_stats, pr_details):
        self.ws = workspace
        self.snapshot = workspace.snapshot
        self.plan = plan
        self.graph = plan.graph
        self.root = plan.root
        self.debug = debug
        self.pr_stats = pr_stats
        self.pr_details = pr_details


    def run_task_chain(self, node_id, **kwargs):
        _graph = kwargs['_graph']
        func = self.graph.nodes[node_id]['func']
        node_id = self.graph.nodes[node_id]['id']
        name = self.graph.nodes[node_id]['name']
        child_ids = self.plan.children(node_id)
        assert len(child_ids) == 1
        input_frame = self.plan.result(child_ids[0])
        #print('input_frame type', type(input_frame))
        #print('input_frame ', input_frame)
        #print('backend_frame shape', input_frame.backend_frame.partitions.shape)
        #print('partition type', type(input_frame.backend_frame.partitions[0,0]))
        fn = ff.task_chain(_graph)
        if fn is None:
            raise error
        if name == Operator.REDUCE:
            output_frame = qc.reduce(input_frame, fn)
        else:
            output_frame = qc.map(input_frame, fn)
        #print('output_frame type', type(output_frame))
        #print('output_frame ', output_frame)
        #print('output_frame shape', output_frame.backend_frame.partitions.shape)
        return output_frame


    def run(self):
        order_of_exec = self.plan.postorder_nodes(self.root)

        for node_id in order_of_exec:
            func = self.graph.nodes[node_id]['func']
            node_id = self.graph.nodes[node_id]['id']
            name = self.graph.nodes[node_id]['name']

            result = self.plan.result(node_id)
            #print('check node_id', node_id, ' cached result', type(result))
            
            if result is None:
                print("in lazy mode, executing", func, node_id, self.graph.nodes[node_id]['name']) 
                # This node has not yet processed. Process it.
                args = self.graph.nodes[node_id]['args']
                # Preserve the original plan
                # Make a copy of the plan arguments
                # TODO: Do we need to preserve the internal rewr plan/opt plan?
                kwargs = copy.deepcopy(args)

                if name == Operator.REGION:
                    #print('start region node_id', node_id)
                    #TODO: anyway to get rid of the recursive call?
                    temp_exec = BatchCoordinator(self.ws, func, self.debug, self.pr_stats, self.pr_details)
                    result = temp_exec.run()
                    result.node_id = node_id
                    self.plan.cache(node_id, result)
                    #print('end region node_id', node_id,' result', result)
                    continue
                elif name == Operator.TASKCHAIN:
                    remote_executor = ex.EagerExecutor.remote(self.ws, func, self.debug, self.pr_stats, self.pr_details)
                    result = ray.get(remote_executor.run.remote())
                    partitions = result.backend_frame.partitions
                    continue
                elif func == Function.TASKCHAIN:
                    func_call = self.run_task_chain
                    result = func_call(node_id, **kwargs)
                    result.node_id = node_id
                    self.plan.cache(node_id, result)
                else:
                    raise NotImplementedError("Coordintor: unexpected node ", name)


            if result is None:
                raise RuntimeError("Result of an intermediate operator is None.")

        final_result = self.plan.result(self.root)
        return final_result


class StreamCoordinator:
    def __init__(self, workspace, plan, debug, pr_stats, pr_details):
        self.ws = workspace
        self.snapshot = workspace.snapshot
        self.plan = plan
        self.graph = plan.graph
        self.root = plan.root
        self.debug = debug
        self.pr_stats = pr_stats
        self.pr_details = pr_details


    def run(self):
        #TODO: Add some complicated code here...
        return None
