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

from enum import Enum
from typing import Dict, List, Optional, Set
from collections import defaultdict

from mindspore.profiler.analysis.parser.timeline_event.base_event import BaseEvent
from mindspore.profiler.parser.ascend_analysis.constant import Constant


class TimelineProcessEvents:
    """
        A class for managing events within a specific process ID (pid) in the timeline.

        This class stores and manages all events associated with a particular process,
        including regular events and cross-process flow events. Use add_event() and
        add_metadata() to populate the data. Events can be retrieved either by thread ID
        or thread name.
    """
    def __init__(self, pid):
        self.pid = pid
        self.name = ""
        self.xi_events: Dict[int, List[BaseEvent]] = defaultdict(list)  # Store complete and instant events
        self.metadata_events: List[Dict] = []  # Store metadata events
        self.cross_pid_flow_event: Dict[int, List[BaseEvent]] = defaultdict(list)  # Store cross flow events
        self.tid_to_name: Dict[int, str] = {}  # TID to names mapping (one-to-one)
        self.name_to_tid: Dict[str, int] = {}  # Name to TID mapping (one-to-one)

    def add_event(self, event: BaseEvent) -> None:
        """Add X, I event to timeline."""
        self.xi_events[event.tid].append(event)

    def add_metadata(self, event: Dict) -> None:
        """Add metadata event to timeline."""
        if event.get("ph") != Constant.META_EVENT or event.get("pid") != self.pid:
            return

        self.metadata_events.append(event)
        event_name = event.get("name")
        event_args = event.get("args", {})

        if event_name == Constant.PROCESS_NAME:
            self.name = event_args.get("name", "")
        elif event_name == Constant.THREAD_NAME:
            tid = event.get("tid")
            thread_name = event_args.get("name")
            if tid is not None and thread_name:
                self.tid_to_name[tid] = thread_name
                self.name_to_tid[thread_name] = tid

    def get_events_by_tid(self, tid: int) -> List[BaseEvent]:
        """Get all events for a specific thread ID."""
        events = self.xi_events.get(tid, [])
        return events

    def get_events_by_name(self, name: str) -> List[BaseEvent]:
        """Get all events for a specific name."""
        tid = self.name_to_tid.get(name)
        return self.xi_events.get(tid, [])

    def add_cross_pid_flow_event(self, event: BaseEvent) -> None:
        """Add cross process flow event to timeline."""
        self.cross_pid_flow_event[event.tid].append(event)

    def get_cross_pid_flow_event(self) -> Dict[int, List[BaseEvent]]:
        """Get all cross process flow events."""
        return self.cross_pid_flow_event

    def get_all_events(self) -> List[BaseEvent]:
        """Get all events in timeline."""
        all_events = []
        for events in self.xi_events.values():
            all_events.extend(events)
        return all_events

    def get_all_events_by_timeline_format(self) -> List[Dict]:
        """Get all events in timeline format."""
        events = []
        events.extend(self.metadata_events)
        events.extend([event.to_trace_format() for event in self.get_all_events()])
        return events

    def get_all_tids(self) -> Set[int]:
        """Get all thread IDs in timeline."""
        return set(self.xi_events.keys())

    def get_names_by_tid(self, tid: int) -> str:
        """Get all names associated with a thread ID."""
        return self.tid_to_name.get(tid, "")


class TimelineEventRecorder:
    """Timeline event recorder."""
    def __init__(self):
        """Initialize timeline event recorder."""
        self.processes: Dict[int, TimelineProcessEvents] = {}
        self.name_to_pid: Dict[str, int] = {}
        self.pid_to_name: Dict[int, str] = {}

    def add_process_events(self, process_dict: Dict[int, TimelineProcessEvents]) -> None:
        """Add process events to timeline."""
        for pid, process_data in process_dict.items():
            if process_data.name and process_data.name in self.name_to_pid:
                raise ValueError(f"Process name '{process_data.name}' already exists.")
            self.processes[pid] = process_data
            if process_data.name:
                self.name_to_pid[process_data.name] = pid
                self.pid_to_name[pid] = process_data.name

    def get_process_data_by_pid(self, pid: int) -> Optional[TimelineProcessEvents]:
        """Get process data by process ID."""
        return self.processes.get(pid)

    def get_process_data_by_name(self, name: str) -> Optional[TimelineProcessEvents]:
        """Get process data by process name."""
        pid = self.name_to_pid.get(name)
        return self.processes.get(pid) if pid is not None else None

    def get_pid_by_name(self, name: str) -> Optional[int]:
        """Get process ID by process name."""
        return self.name_to_pid.get(name)

    def get_name_by_pid(self, pid: int) -> Optional[str]:
        """Get process name by process ID."""
        return self.pid_to_name.get(pid)

    def get_all_process_names(self) -> List[str]:
        """Get all process names."""
        return list(self.name_to_pid.keys())

    def get_all_pids(self) -> List[int]:
        """Get all process IDs."""
        return list(self.processes.keys())

    def get_all_processes(self) -> List[TimelineProcessEvents]:
        """Get all process data."""
        return list(self.processes.values())
