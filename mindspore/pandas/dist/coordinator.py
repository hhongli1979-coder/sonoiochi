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
import mindspore.pandas.dist.stream_executor as strm
import mindspore.pandas.dist.multichain_stream_executor as mstrm
from mindspore.pandas.compiler.query_plan import Operator, Function
from mindspore.pandas.compiler.function_factory import FunctionFactory as ff
from mindspore.pandas.compiler.query_compiler import QueryCompiler as qc
from mindspore.pandas.compiler.graph import ExecutionPlan, PhysicalPlan


@ray.remote
class CoordinatorActor:
    def __init__(self, plan, debug, pr_stats, pr_details,
                 cfg_process_mode, cfg_concurrency, cfg_runtime, cfg_stream_parallelism, cfg_stream_repartition):
        if cfg_process_mode == 'batch':
            self.coordinator = BatchCoordinator(plan, debug, pr_stats, pr_details, cfg_concurrency, cfg_runtime)
        else:
            self.coordinator = StreamCoordinator(plan, debug, pr_stats, pr_details,
                                                 cfg_concurrency, cfg_runtime, cfg_stream_parallelism,
                                                 cfg_stream_repartition)

    def run(self):
        return self.coordinator.run()


## Coordinators access Eager frames which has partition list of all partitions.  
## Coordinator will loop over partitions and execute target function in parallel 
class BatchCoordinator:
    def __init__(self, plan, debug, pr_stats, pr_details, cfg_concurrency, cfg_runtime):
        # TODO: Does BatchCoordinator need cfg_concurrency and cfg_runtime? if no, then do not add
        self.plan = plan.create_copy()
        self.graph = plan.graph
        self.root = plan.root
        self.debug = debug
        self.pr_stats = pr_stats
        self.pr_details = pr_details
        self.cfg_concurrency = cfg_concurrency
        self.cfg_runtime = cfg_runtime


    def run_task_chain(self, node_id, **kwargs):
        _graph = kwargs['_graph']
        func = self.graph.nodes[node_id]['func']
        node_id = self.graph.nodes[node_id]['id']
        name = self.graph.nodes[node_id]['name']
        child_ids = self.plan.children(node_id)
        if len(child_ids) == 1:
            input_frame = self.plan.result(child_ids[0])
            fn = ff.task_chain(_graph, multi_input=False) 
        elif len(child_ids) == 2:
            input_frame1 = self.plan.result(child_ids[0])
            input_frame2 = self.plan.result(child_ids[1])
            fn = ff.task_chain(_graph, multi_input=True) 
        else:
            assert(0)
        if fn is None:
            raise error
        if name == Operator.REDUCEPARTITIONS:
            actual_reduce_node_id = list(_graph.graph.nodes)[0]
            axis = _graph.graph.nodes[actual_reduce_node_id]['args']['axis']
            return qc.reduce(input_frame, fn, axis) 
        elif name == Operator.MAP1:
            return qc.map(input_frame, fn)
        elif name == Operator.MAP2:
            assert (len(child_ids) ==2)
            return qc.map2(input_frame1, input_frame2, fn)
        else:
            assert(0) # not supported

    def run_reduce_key(self, node_id, **kwargs):
        child_ids = self.plan.children(node_id)
        assert len(child_ids) == 1
        input_frame = self.plan.result(child_ids[0])
        key_fn = kwargs.pop('keyby_fn')
        reduce_fn = kwargs.pop('reduce_fn')
        return qc.reduceByKey(input_frame, key_fn, reduce_fn)

    def run(self):
      try:
        order_of_exec = self.plan.postorder_nodes(self.root)

        for node_id in order_of_exec:
            func = self.graph.nodes[node_id]['func']
            node_id = self.graph.nodes[node_id]['id']
            name = self.graph.nodes[node_id]['name']

            result = self.plan.result(node_id)
            
            if result is None:
                print("in lazy distributed mode, executing", func, node_id, self.graph.nodes[node_id]['name']) 
                # This node has not yet processed. Process it.
                args = self.graph.nodes[node_id]['args']
                # Preserve the original plan
                # Make a copy of the plan arguments
                # TODO: Do we need to preserve the internal rewr plan/opt plan?
                kwargs = copy.deepcopy(args)

                if name == Operator.REGION:
                    #TODO: anyway to get rid of the recursive call?
                    temp_exec = BatchCoordinator(func, self.debug, self.pr_stats, self.pr_details,
                                                 self.cfg_concurrency, self.cfg_runtime)
                    result = temp_exec.run()
                    result.node_id = node_id
                    self.plan.cache(node_id, result)
                    #print('end region node_id', node_id,' result', result)
                    continue
                elif func == Function.TASKCHAIN:
                    func_call = self.run_task_chain
                elif name == Operator.REDUCEBYEY:
                    func_call = self.run_task_chain

                    #raise NotImplementedError("Coordintor: unexpected node ", name)

                try:
                    result = func_call(node_id, **kwargs)
                except Exception as e:
                    print("in coordinator hit excption calling func", node_id, result, e)
                try:
                    result.node_id = node_id
                except Exception as e:
                    print("in coordinator hit excption geting", e)
                self.plan.cache(node_id, result)

            if result is None:
                raise RuntimeError("Result of an intermediate operator is None.")

        final_result = self.plan.result(self.root)
        return final_result
      except Exception as e:
          #import time
          #time.sleep(2)
          print("hit exeception in Coordinator:", e)


class StreamCoordinator:
    def __init__(self, plan, debug, pr_stats, pr_details, cfg_concurrency, cfg_runtime, cfg_stream_parallelism,
                 cfg_stream_repartition):
        self.plan = plan
        self.graph = plan.graph
        self.root = plan.root
        self.debug = debug
        self.pr_stats = pr_stats
        self.pr_details = pr_details
        self.cfg_concurrency = cfg_concurrency
        self.cfg_runtime = cfg_runtime
        self.cfg_stream_parallelism = cfg_stream_parallelism
        self.cfg_stream_repartition = cfg_stream_repartition


    def run(self):
        order_of_exec = self.plan.postorder_nodes(self.root)

        for node_id in order_of_exec:
            func = self.graph.nodes[node_id]['func']
            node_id = self.graph.nodes[node_id]['id']
            name = self.graph.nodes[node_id]['name']

            result = self.plan.result(node_id)
            
            if result is None:
                print("in lazy mode, executing", func, node_id, self.graph.nodes[node_id]['name'])
                args = self.graph.nodes[node_id]['args']
                kwargs = copy.deepcopy(args)

                if name == Operator.REGION:
                    temp_exec = RegionCoordinator(func, self.debug, self.pr_stats, self.pr_details,
                                                  self.cfg_concurrency, self.cfg_runtime, self.cfg_stream_parallelism,
                                                  self.cfg_stream_repartition)
                    output = temp_exec.run()
                    result = mpd.Parallel(output)
                    result.node_id = node_id
                    self.plan.cache(node_id, result)

                else:
                    raise NotImplementedError("Coordintor: unexpected node ", name)


            if result is None:
                raise RuntimeError("Result of an intermediate operator is None.")

        final_result = self.plan.result(self.root)
        return final_result



class RegionCoordinator:
    def __init__(self, plan, debug, pr_stats, pr_details, cfg_concurrency, cfg_runtime, cfg_stream_parallelism,
                 cfg_stream_repartition):
        self.plan = plan
        self.graph = plan.graph
        self.root = plan.root
        self.debug = debug
        self.pr_stats = pr_stats
        self.pr_details = pr_details
        self.cfg_concurrency = cfg_concurrency
        self.cfg_runtime = cfg_runtime
        self.cfg_stream_parallelism = cfg_stream_parallelism
        self.cfg_stream_repartition = cfg_stream_repartition


        # Create Parallelized execution plan
        self.exec_plan = ExecutionPlan()
        self.executors = []
        self.source_node = None

        in_graph = plan.graph
        in_root = plan.root
        dfs_nodes = plan.preorder_nodes(plan.root)
        old_new_map = dict()
        source_dest_list = dict()
        new_dict = dict()
        all_taskchain_nodes = dict()
        #parallelize taskchain and build execution plan
        for node_id in dfs_nodes:
            node = in_graph.nodes[node_id]
            
            func = node['func']
            name = node['name']
            args = node['args']
            #print('physical graph node id', node_id, ' func', func, ' name', name)
            
            if name in [Operator.MAP1, Operator.GROUPBY, Operator.REDUCEBYKEY, Operator.PROJECT, Operator.MAP2]:
                if 'parallelism' in args:
                    parallelism = args['parallelism']
                else:
                    parallelism = self.cfg_stream_parallelism
                # last operator has to be insgle op
                # TODO: add sink with single parallelism as output if this is a parallel node 
                if node_id == in_root:
                    parallelism = 1

                for i in range(parallelism):
                    new_node_id = self.exec_plan.clone_node(node)
                    res = plan.result(node_id)
                    if res is not None:
                        self.exec_plan.cache(new_node_id, res)
                    
                    if not node_id in old_new_map:
                        old_new_map[node_id] = []
                    old_new_map[node_id].append(new_node_id)
 
            else:
                new_node_id = self.exec_plan.clone_node(node)
                res = plan.result(node_id)
                if res is not None:
                    self.exec_plan.cache(new_node_id, res)
                if not node_id in old_new_map:
                    old_new_map[node_id] = []
                old_new_map[node_id].append(new_node_id)
                
            if node_id == in_root:
                ##can have more than 1 root if last op is a map
                self.exec_plan.root = new_node_id

        for node_id in dfs_nodes:
            edges = plan.edges(node_id)
            for edge in edges:
                src_node = in_graph.nodes[edge[0]]
                dest_node = in_graph.nodes[edge[1]]
                new_src_nodes = old_new_map[edge[0]]
                new_dest_nodes = old_new_map[edge[1]]
                for i in range(len(new_src_nodes)):
                    for j in range(len(new_dest_nodes)):
                        u = new_src_nodes[i]
                        v = new_dest_nodes[j]
                        self.exec_plan.add_edge(new_src_nodes[i], new_dest_nodes[j])
                        

        if self.debug:
            print("=== Execution Plan (add parallelism) ===")
            print(self.exec_plan.print(self.exec_plan.root, self.pr_stats, self.pr_details))

        #add other Graph Partitioning algorithms here, return list of partitions
        if mpd.config.stream_graph_partitioning == 'longest_path':
            graph_partitions = self.exec_plan.longest_paths()
        else:
            graph_partitions = []
            print('No graph parititions. will use single chain executor')

        if graph_partitions:
            print('graph_partitions', graph_partitions)
            self.create_multi_chain_executors(graph_partitions)
        else:
            self.create_single_chain_executors()


    def create_chain_graph(self, node_id):
        node = self.exec_plan.graph.nodes[node_id]
        func = node['func']
        name = node['name']
        args = node['args']
        #print('execution graph node id', node_id, ' func', func, ' name', name, ' args', args)
        
        chain_graph = None
        if func == Function.TASKCHAIN:
            chain_graph = args['_graph']
        elif name == Operator.SOURCE and func == Function.UDF:
            chain_graph = PhysicalPlan()
            chain_graph.clone_node(node)
            self.source_node = node_id
        elif name == Operator.SOURCEREP and func == Function.UDF:
            chain_graph = PhysicalPlan()
            chain_graph.clone_node(node)
            self.source_node = node_id
        elif name == Operator.SOURCE and func != Function.NODE:
            chain_graph = PhysicalPlan()
            inner_node = chain_graph.clone_node(node)
            self.source_node = node_id
            res = self.exec_plan.result(node_id)
            if res is not None:
                chain_graph.cache(inner_node, res)
        
        if chain_graph is None:
            raise NotImplementedError("RegionCoordinator: unexpected node ", name)
        return chain_graph

    def create_single_chain_executors(self):
        # create executor actors 
        exec_nodes = self.exec_plan.preorder_nodes(self.exec_plan.root)
        for node_id in exec_nodes:
            name = self.exec_plan.graph.nodes[node_id]['name']
            chain_graph = self.create_chain_graph(node_id)
            # TODO: shoudl we pass all args as well?
            executor = strm.StreamExecutor.options(max_concurrency=5).remote(node_id, chain_graph, name)
            self.executors.append(executor)
            self.exec_plan.add_executor(node_id, executor, node_id)
        
        #link downstream (parent) executors
        exec_nodes = self.exec_plan.preorder_nodes(self.exec_plan.root)
        for node_id in exec_nodes:
            executor, _ = self.exec_plan.get_executor(node_id)
            parent_id_list = self.exec_plan.parents(node_id)
            child_id_list = self.exec_plan.children(node_id)
            ray.get(executor.set_num_children.remote(len(child_id_list)))
            #print('execution graph node id', node_id, ' parent_id_list', parent_id_list)
            dest_list = []
            dest_list2 = []
            for parent_id in parent_id_list:
                parent_executor, parent_exid = self.exec_plan.get_executor(parent_id)
                dest = Destination(parent_id, parent_executor, parent_exid)

                ## Send to 2nd input Queue if we are child of MAP AND we are 2nd input
                parent_name = self.exec_plan.graph.nodes[parent_id_list[0]]["name"]
                child_id_list_of_parent = self.exec_plan.children(parent_id)
                if parent_name == Operator.MAP2 and child_id_list_of_parent[0] != node_id:
                    dest_list2.append(dest)
                else:
                    dest_list.append(dest)
            dest_dict = {node_id:dest_list}
            rc = 0
            if dest_list:
                dest_dict = {node_id:dest_list}
                rc = ray.get(executor.add_destinations.remote(dest_dict))
            if dest_list2:
                dest_dict = {node_id:dest_list}
                rc = ray.get(executor.add_destinations2.remote(dest_dict))

            if rc == 0:
                print('parent_executor added')
            else:
                print('parent_executor failed to add')
        
        for executor in self.executors:
            rc = ray.get(executor.build_chain.remote())
            if rc == 0:
                print('executor plan built')
            else:
                print('error in building executor plan')


    def create_multi_chain_executors(self, graph_partitions):
        exec_nodes = self.exec_plan.preorder_nodes(self.exec_plan.root)
        chain_groups_list = []
        exid = 0
        for gpartition in graph_partitions:
            chain_group = []
            for node_id in gpartition:
                chain_graph = self.create_chain_graph(node_id)
                chain_group.append((node_id, chain_graph))
            #print('exid=', exid, ' chain_group=', chain_group)
            num_thread = len(chain_group)*3 + 3
            name = self.graph.nodes[node_id]['name']
            ##TODO, do we want to pass args?
            executor = mstrm.MultichainStreamExecutor.options(max_concurrency=num_thread).remote(exid, chain_group, name)
            self.executors.append(executor)
            for node_id in gpartition:
                self.exec_plan.add_executor(node_id, executor, exid)
            chain_groups_list.append((executor, chain_group))
            exid += 1

        #link downstream (parent) executors and chain ids
        for executor, chain_group in chain_groups_list:
            dest_dict = {}
            for node_id, chain_graph in chain_group:
                dest_list = []
                dest_list2 = []
                parent_id_list = self.exec_plan.parents(node_id)
                for parent_id in parent_id_list:
                    parent_executor, parent_exid = self.exec_plan.get_executor(parent_id)
                    dest = Destination(parent_id, parent_executor, parent_exid)
                    ## Send to 2nd input Queue if we are child of MAP AND we are 2nd input
                    parent_name = self.exec_plan.graph.nodes[parent_id_list[0]]["name"]
                    child_id_list_of_parent = self.exec_plan.children(parent_id)
                    if parent_name == Operator.MAP2 and child_id_list_of_parent[0] != node_id:
                        dest_list2.append(dest)
                    else:
                        dest_list.append(dest)
                if dest_list:
                    dest_dict = {node_id:dest_list}
                    rc = ray.get(executor.add_destinations.remote(dest_dict))
                if dest_list2:
                    dest_dict = {node_id:dest_list}
                    rc = ray.get(executor.add_destinations2.remote(dest_dict))

                dest_dict[node_id] = dest_list

            if rc == 0:
                print('destinations added')
            else:
                print('destinations failed to add')

        for executor in self.executors:
            rc = ray.get(executor.build_chain.remote())
            if rc == 0:
                print('executor plan built')
            else:
                print('error in building executor plan')


    def run(self):
        pending_fids = []
        ready_fids = []
        exec_nodes = self.exec_plan.preorder_nodes(self.exec_plan.root)
        for node_id in exec_nodes:
            if node_id != self.source_node:
                executor, _ = self.exec_plan.get_executor(node_id)
                run_fid = executor.run.remote(node_id)
                pending_fids.append(run_fid)
        executor, _ = self.exec_plan.get_executor(self.source_node)

        #timing execution time, excluding setup time.
        #import time
        #t1 = time.time()

        run_fid = executor.run.remote(self.source_node)
        pending_fids.append(run_fid)
        while pending_fids:
            #print('pending_fids', pending_fids)
            ready_fids, pending_fids = ray.wait(pending_fids)

        #t2 = time.time()
        #print('execution time', t2 - t1)
        #for debugging ray, slow down program termination so get all outputs
        #time.sleep(4)

        #print('all done')
        sink_executor, _ = self.exec_plan.get_executor(self.exec_plan.root)
        final_result = ray.get(sink_executor.get.remote())
        return final_result


class Destination:
    def __init__(self, chain_id, executor_handle, executor_id):
        self.chain_id = chain_id
        self.executor_handle = executor_handle
        self.executor_id = executor_id

    def __repr__(self):
        return 'Destination(chain_id='+str(self.chain_id)+' executor_id='+str(self.executor_id)+')'
