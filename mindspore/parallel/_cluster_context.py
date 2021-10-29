# Copyright 2021 Huawei Technologies Co., Ltd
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
"""Context for cluster"""

from mindspore._c_expression import ClusterContext

_cluster_context = None


def cluster_context():
    """
    Get the global _cluster_context, if it is not created, create a new one.

    Returns:
        _cluster_context, the global cluster context.
    """
    global _cluster_context
    if _cluster_context is None:
        _cluster_context = ClusterContext.get_instance()
    return _cluster_context


def _init_cluster():
    """
    Initialize cluster for distributed training.
    """
    cluster_context().initialize()


def _get_rank_id(group):
    """
    Get rank id of calling process in the cluster.

    Args:
        group (str): The communication group.

    Returns:
        Integer. The local rank id of the calling process.
    """
    return cluster_context().get_rank_id(group)


def _get_group_size(group):
    """
    Get group size of the specified group.

    Args:
        group (str): The communication group.

    Returns:
        Integer. The size of this group.
    """
    return cluster_context().get_group_size(group)


def _need_execute_graph():
    """
    Return whether this process needs to execute the graph. Scheduler and Server don't need to execute.

    Returns:
        Bool. Whether this process needs to execute the graph.
    """
    return cluster_context().need_execute_graph()
