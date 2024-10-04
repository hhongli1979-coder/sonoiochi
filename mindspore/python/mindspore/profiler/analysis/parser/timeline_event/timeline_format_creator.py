# Copyright 2023 Huawei Technologies Co., Ltd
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

from typing import Dict, List, Set

from mindspore.profiler.parser.ascend_analysis.constant import Constant
from mindspore.profiler.analysis.parser.timeline_event.base_event import BaseEvent


class TraceFormatCreator:
    """Chrome trace format json object creator."""

    @classmethod
    def create_x_event(cls, event: BaseEvent, cat: str = '') -> Dict:
        """Create a complete (X) event."""
        return {
            "ph": Constant.COMPLETE_EVENT,
            "name": event.name,
            "pid": event.pid,
            "tid": event.tid,
            "ts": str(event.ts),
            "dur": str(event.dur),
            "cat": cat,
            "args": event.args
        }

    @classmethod
    def create_i_event(cls, event: BaseEvent) -> Dict:
        """Create an instant (i) event."""
        return {
            "name": event.name,
            "ph": Constant.INSTANT_EVENT,
            "ts": str(event.ts),
            "pid": event.pid,
            "tid": event.tid,
            "args": event.args
        }

    @classmethod
    def _create_thread_metadata(cls, pid: int, tid: int) -> List[Dict]:
        """Create thread metadata events."""
        return [
            {
                "ph": Constant.META_EVENT,
                "name": Constant.THREAD_NAME,
                "pid": pid,
                "tid": tid,
                "args": {"name": f"Thread {tid}"}
            },
            {
                "ph": Constant.META_EVENT,
                "name": Constant.THREAD_SORT,
                "pid": pid,
                "tid": tid,
                "args": {"sort_index": tid}
            }
        ]

    @classmethod
    def create_mindspore_m_event(cls, tid_list: Set[int]) -> List[Dict]:
        """Create metadata events for MindSpore."""
        events = [
            {
                "ph": Constant.META_EVENT,
                "name": Constant.PROCESS_NAME,
                "pid": Constant.MINDSPORE_PID,
                "tid": 0,
                "args": {"name": "MindSpore"}
            },
            {
                "ph": Constant.META_EVENT,
                "name": Constant.PROCESS_SORT,
                "pid": Constant.MINDSPORE_PID,
                "tid": 0,
                "args": {"sort_index": Constant.MINDSPORE_SORT_IDX}
            },
            {
                "ph": Constant.META_EVENT,
                "name": Constant.PROCESS_LABEL,
                "pid": Constant.MINDSPORE_PID,
                "tid": 0,
                "args": {"labels": "CPU"}
            }
        ]

        for tid in tid_list:
            events.extend(cls._create_thread_metadata(Constant.MINDSPORE_PID, tid))
        return events

    @classmethod
    def create_cpu_op_m_event(cls, tid_list: Set[int]) -> List[Dict]:
        """Create metadata events for CPU operations."""
        events = [
            {
                "ph": Constant.META_EVENT,
                "name": Constant.PROCESS_NAME,
                "pid": Constant.CPU_OP_PID,
                "tid": 0,
                "args": {"name": "CPU OP"}
            },
            {
                "ph": Constant.META_EVENT,
                "name": Constant.PROCESS_SORT,
                "pid": Constant.CPU_OP_PID,
                "tid": 0,
                "args": {"sort_index": Constant.CPU_OP_SORT_IDX}
            }
        ]

        for tid in tid_list:
            events.extend(cls._create_thread_metadata(Constant.CPU_OP_PID, tid))
        return events

    @classmethod
    def create_scope_m_event(cls, tid_list: Set[int]) -> List[Dict]:
        """Create metadata events for scope."""
        events = [
            {
                "ph": Constant.META_EVENT,
                "name": Constant.PROCESS_NAME,
                "pid": Constant.SCOPE_LAYER_PID,
                "tid": 0,
                "args": {"name": "Scope Layer"}
            },
            {
                "ph": Constant.META_EVENT,
                "name": Constant.PROCESS_SORT,
                "pid": Constant.SCOPE_LAYER_PID,
                "tid": 0,
                "args": {"sort_index": Constant.SCOPE_LAYER_SORT_IDX}
            }
        ]

        for tid in tid_list:
            events.extend(cls._create_thread_metadata(Constant.SCOPE_LAYER_PID, tid))
        return events

    @classmethod
    def _create_flow_event_pair(cls, name: str, start_event: BaseEvent,
                                end_event: BaseEvent, cat: str, flow_id: str = None) -> List[Dict]:
        """Create a pair of flow events."""
        if flow_id is None:
            flow_id = str(end_event.ts)

        return [
            {
                "ph": Constant.START_FLOW,
                "bp": "e",
                "name": name,
                "id": flow_id,
                "pid": start_event.pid,
                "tid": start_event.tid,
                "ts": str(start_event.ts),
                "cat": cat
            },
            {
                "ph": Constant.END_FLOW,
                "bp": "e",
                "name": name,
                "id": flow_id,
                "pid": end_event.pid,
                "tid": end_event.tid,
                "ts": str(end_event.ts),
                "cat": cat
            }
        ]

    @classmethod
    def create_mindspore_to_npu_flow(cls, start_event: BaseEvent, end_event: BaseEvent) -> List[Dict]:
        """Create flow events linking MindSpore operator and NPU kernel."""
        return cls._create_flow_event_pair(
            "mindspore_to_npu",
            start_event,
            end_event,
            Constant.MINDSPORE_NPU_FLOW_CAT
        )

    @classmethod
    def create_mindspore_to_self_flow(cls, start_event: BaseEvent, end_event: BaseEvent) -> List[Dict]:
        """Create flow events linking MindSpore operator to itself."""
        return cls._create_flow_event_pair(
            "mindspore_to_self",
            start_event,
            end_event,
            Constant.MINDSPORE_SELF_FLOW_CAT,
            str(start_event.flow_id)
        )
