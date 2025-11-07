# Copyright 2025 Huawei Technologies Co., Ltd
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

from enum import Enum, auto


class MetaStepType(Enum):
    FWD_RECV = auto()  # Forward receive
    FWD = auto()  # Forward computation
    FWD_SEND = auto()  # Forward send
    BWD_RECV = auto()  # Backward receive
    BWD = auto()  # Backward computation
    BWD_SEND = auto()  # Backward send


class MetaStep:
    def __init__(self, micro_index, type, stage_index):
        self._type = type  # Step type
        self._micro_index = micro_index  # Micro-batch index
        self._stage_index = stage_index  # Stage index

    def __eq__(self, other):
        return self._type == other._type and self._micro_index == other._micro_index and self._stage_index == other._stage_index

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash((self._type, self._micro_index, self._stage_index))

    def __repr__(self):
        return f"MetaStep(micro_index={self._micro_index}, type={self._type}, stage_index={self._stage_index})"


# def _time_schedule(compute_schedule, num_stages, num_ranks, num_microbatch):
#     """Internal function: Create initial time schedule table"""
#     scheduler = {}

    # # Create schedule for each rank
    # for rank in range(num_ranks):
    #     rank_schedule = []
    #
    #     # 1. Add same number of None as rank before running
    #     rank_schedule.extend([None] * rank)
    #
    #     # 2. Collect all FWD and BWD operations related to this rank
    #     fwd_operations = []
    #     bwd_operations = []
    #     for time_step, steps in compute_schedule.items():
    #         for step in steps:
    #             # Only focus on current rank operations (stage_index % num_ranks == rank)
    #             if step._stage_index % num_ranks == rank:
    #                 if step._type in [MetaStepType.FWD_RECV, MetaStepType.FWD, MetaStepType.FWD_SEND]:
    #                     fwd_operations.append(step)
    #                 elif step._type in [MetaStepType.BWD_RECV, MetaStepType.BWD, MetaStepType.BWD_SEND]:
    #                     bwd_operations.append(step)
    #
    #     # 3. Calculate number of None to insert
    #     num_fwd_before_none = (num_ranks - 1 - rank) * 2 + num_ranks
    #     # 4. Calculate position to insert None after BWD operations complete specific count
    #     stages_per_rank = num_stages // num_ranks
    #     bwd_threshold = num_microbatch * stages_per_rank - num_fwd_before_none
    #     # 5. Build final schedule
    #     fwd_count = 0
    #     bwd_count = 0
    #     bwd_none_inserted = False
    #
    #     for time_step in sorted(compute_schedule.keys()):
    #         steps = compute_schedule[time_step]
    #         for step in steps:
    #             # Only process operations related to current rank
    #             if step._stage_index % num_ranks == rank:
    #                 rank_schedule.append(step)
    #                 # If FWD related operation, count and check if need to insert None
    #                 if step._type in [MetaStepType.FWD_RECV, MetaStepType.FWD, MetaStepType.FWD_SEND]:
    #                     fwd_count += 1
    #                     if fwd_count == num_fwd_before_none:
    #                         # Insert specified number of None
    #                         num_none_to_insert = num_ranks - 1 - rank
    #                         rank_schedule.extend([None] * num_none_to_insert)
    #                 # If BWD related operation, count and check if need to insert None
    #                 elif step._type in [MetaStepType.BWD_RECV, MetaStepType.BWD, MetaStepType.BWD_SEND]:
    #                     bwd_count += 1
    #                     # Check if reached BWD threshold
    #                     if not bwd_none_inserted and bwd_count >= bwd_threshold:
    #                         rank_schedule.append(None)
    #                         bwd_none_inserted = True
    #                     # After reaching threshold, add one None for each BWD added
    #                     elif bwd_none_inserted:
    #                         rank_schedule.append(None)
    #     scheduler[rank] = rank_schedule
    # return scheduler


def add_send_recv(scheduler, num_stages, num_ranks, style='loop'):
    """
    Unified function combining _time_schedule_ and monitor_scheduler_execution functionality
    Create schedule for each rank and automatically add communication operations

    Args:
        scheduler: Compute schedule table with None
        num_stages: Number of stages
        num_ranks: Number of ranks
        style:

    Returns:
        Complete schedule table for each rank (including communication operations)
    """

    def _need_com(action, num_ranks, num_stages, style):
        """Internal function: Determine if communication is needed"""
        if action._type == MetaStepType.FWD:
            # Forward computation: If not last stage and next stage on different rank, need communication
            if action._stage_index == num_stages - 1:
                return False  # Last stage doesn't need forward communication
            next_stage_rank = stage_to_rank(action._stage_index + 1, num_ranks, num_stages, style)
            current_rank = stage_to_rank(action._stage_index, num_ranks, num_stages, style)
            return next_stage_rank != current_rank

        elif action._type == MetaStepType.BWD:
            # Backward computation: If not first stage and previous stage on different rank, need communication
            if action._stage_index == 0:
                return False  # First stage doesn't need backward communication
            prev_stage_rank = stage_to_rank(action._stage_index - 1, num_ranks, num_stages, style)
            current_rank = stage_to_rank(action._stage_index, num_ranks, num_stages, style)
            return prev_stage_rank != current_rank

        return False

    def stage_to_rank(stage_index, num_ranks, num_stages, style):
        """Internal function: Map stage index to rank"""
        if style == 'loop':
            return stage_index % num_ranks
        elif style == 'v':
            # First half stages allocated sequentially
            if stage_index < num_ranks:
                return stage_index
            # Second half stages allocated in reverse order
            else:
                return num_stages - 1 - stage_index

    def process_rank_communication(rank, operation, new_schedule):
        """Process communication operations for single rank"""
        if operation is None:  # Don't actively add communication
            return

        stage_index = operation._stage_index

        # Adjacent ranks
        pre_rank = stage_to_rank(stage_index - 1, num_ranks, num_stages, style) if stage_index > 0 else 0
        nxt_rank = stage_to_rank(stage_index + 1, num_ranks, num_stages, style) if stage_index < num_stages else None

        if (operation._type is MetaStepType.FWD and
                _need_com(operation, num_ranks, num_stages, style)):
            # Add FWD_SEND and FWD_RECV
            new_schedule[rank].append(MetaStep(micro_index=operation._micro_index,
                                               type=MetaStepType.FWD_SEND,
                                               stage_index=stage_index))
            new_schedule[nxt_rank].append(MetaStep(micro_index=operation._micro_index,
                                                   type=MetaStepType.FWD_RECV,
                                                   stage_index=stage_index + 1))
        elif (operation._type is MetaStepType.BWD and
              _need_com(operation, num_ranks, num_stages, style)):
            # Add BWD_RECV and BWD_SEND
            new_schedule[rank].append(MetaStep(micro_index=operation._micro_index,
                                               type=MetaStepType.BWD_SEND,
                                               stage_index=stage_index))
            new_schedule[pre_rank].append(MetaStep(micro_index=operation._micro_index,
                                                   type=MetaStepType.BWD_RECV,
                                                   stage_index=stage_index - 1))
    # 1. Find longest schedule sequence length
    max_length = max(len(schedule) for schedule in scheduler.values())

    # 2. Initialize new schedule table
    new_schedule = {rank: [] for rank in range(num_ranks)}

    # 3. Traverse by time step and add communication operations
    for time_step in range(max_length):
        current_operations = {}
        # Collect all rank operations for current time step
        for rank in range(num_ranks):
            if time_step < len(scheduler[rank]):
                operation = scheduler[rank][time_step]
                current_operations[rank] = operation
                new_schedule[rank].append(operation) if operation is not None else None
            else:
                current_operations[rank] = None

        # Process even rank communication
        for rank in range(0, num_ranks , 2):
            process_rank_communication(rank, current_operations[rank], new_schedule)

        # Process odd rank communication
        for rank in range(1, num_ranks, 2):
            process_rank_communication(rank, current_operations[rank], new_schedule)

    return new_schedule


# Test code
if __name__ == "__main__":
    # # Create test compute_schedule
    # compute_schedule = {
    #     0: [
    #         MetaStep(micro_index=0, type=MetaStepType.FWD, stage_index=0),
    #         MetaStep(micro_index=1, type=MetaStepType.FWD, stage_index=0),
    #         MetaStep(micro_index=2, type=MetaStepType.FWD, stage_index=0),
    #         MetaStep(micro_index=3, type=MetaStepType.FWD, stage_index=0),
    #         MetaStep(micro_index=0, type=MetaStepType.FWD, stage_index=4),
    #         MetaStep(micro_index=1, type=MetaStepType.FWD, stage_index=4),
    #         MetaStep(micro_index=2, type=MetaStepType.FWD, stage_index=4),
    #         MetaStep(micro_index=3, type=MetaStepType.FWD, stage_index=4),
    #         MetaStep(micro_index=4, type=MetaStepType.FWD, stage_index=0),
    #         MetaStep(micro_index=5, type=MetaStepType.FWD, stage_index=0),
    #
    #         MetaStep(micro_index=6, type=MetaStepType.FWD, stage_index=0),
    #         MetaStep(micro_index=0, type=MetaStepType.BWD, stage_index=4),
    #         MetaStep(micro_index=7, type=MetaStepType.FWD, stage_index=0),
    #         MetaStep(micro_index=1, type=MetaStepType.BWD, stage_index=4),
    #         MetaStep(micro_index=4, type=MetaStepType.FWD, stage_index=4),
    #         MetaStep(micro_index=2, type=MetaStepType.BWD, stage_index=4),
    #         MetaStep(micro_index=5, type=MetaStepType.FWD, stage_index=4),
    #         MetaStep(micro_index=3, type=MetaStepType.BWD, stage_index=4),
    #         MetaStep(micro_index=6, type=MetaStepType.FWD, stage_index=4),
    #         MetaStep(micro_index=0, type=MetaStepType.BWD, stage_index=0),
    #         MetaStep(micro_index=7, type=MetaStepType.FWD, stage_index=4),
    #         MetaStep(micro_index=1, type=MetaStepType.BWD, stage_index=0),
    #
    #         MetaStep(micro_index=2, type=MetaStepType.BWD, stage_index=0),
    #         MetaStep(micro_index=3, type=MetaStepType.BWD, stage_index=0),
    #         MetaStep(micro_index=4, type=MetaStepType.BWD, stage_index=4),
    #         MetaStep(micro_index=5, type=MetaStepType.BWD, stage_index=4),
    #         MetaStep(micro_index=6, type=MetaStepType.BWD, stage_index=4),
    #         MetaStep(micro_index=7, type=MetaStepType.BWD, stage_index=4),
    #         MetaStep(micro_index=4, type=MetaStepType.BWD, stage_index=0),
    #         MetaStep(micro_index=5, type=MetaStepType.BWD, stage_index=0),
    #         MetaStep(micro_index=6, type=MetaStepType.BWD, stage_index=0),
    #         MetaStep(micro_index=7, type=MetaStepType.BWD, stage_index=0),
    #     ],
    #     1: [
    #         MetaStep(micro_index=0, type=MetaStepType.FWD, stage_index=1),
    #         MetaStep(micro_index=1, type=MetaStepType.FWD, stage_index=1),
    #         MetaStep(micro_index=2, type=MetaStepType.FWD, stage_index=1),
    #         MetaStep(micro_index=3, type=MetaStepType.FWD, stage_index=1),
    #         MetaStep(micro_index=0, type=MetaStepType.FWD, stage_index=5),
    #         MetaStep(micro_index=1, type=MetaStepType.FWD, stage_index=5),
    #         MetaStep(micro_index=2, type=MetaStepType.FWD, stage_index=5),
    #         MetaStep(micro_index=3, type=MetaStepType.FWD, stage_index=5),
    #
    #         MetaStep(micro_index=4, type=MetaStepType.FWD, stage_index=1),
    #         MetaStep(micro_index=0, type=MetaStepType.BWD, stage_index=5),
    #         MetaStep(micro_index=5, type=MetaStepType.FWD, stage_index=1),
    #         MetaStep(micro_index=1, type=MetaStepType.BWD, stage_index=5),
    #         MetaStep(micro_index=6, type=MetaStepType.FWD, stage_index=1),
    #         MetaStep(micro_index=2, type=MetaStepType.BWD, stage_index=5),
    #         MetaStep(micro_index=7, type=MetaStepType.FWD, stage_index=1),
    #         MetaStep(micro_index=3, type=MetaStepType.BWD, stage_index=5),
    #         MetaStep(micro_index=4, type=MetaStepType.FWD, stage_index=5),
    #         MetaStep(micro_index=0, type=MetaStepType.BWD, stage_index=1),
    #         MetaStep(micro_index=5, type=MetaStepType.FWD, stage_index=5),
    #         MetaStep(micro_index=1, type=MetaStepType.BWD, stage_index=1),
    #         MetaStep(micro_index=6, type=MetaStepType.FWD, stage_index=5),
    #         MetaStep(micro_index=2, type=MetaStepType.BWD, stage_index=1),
    #         MetaStep(micro_index=7, type=MetaStepType.FWD, stage_index=5),
    #         MetaStep(micro_index=3, type=MetaStepType.BWD, stage_index=1),
    #
    #         MetaStep(micro_index=4, type=MetaStepType.BWD, stage_index=5),
    #         MetaStep(micro_index=5, type=MetaStepType.BWD, stage_index=5),
    #         MetaStep(micro_index=6, type=MetaStepType.BWD, stage_index=5),
    #         MetaStep(micro_index=7, type=MetaStepType.BWD, stage_index=5),
    #         MetaStep(micro_index=4, type=MetaStepType.BWD, stage_index=1),
    #         MetaStep(micro_index=5, type=MetaStepType.BWD, stage_index=1),
    #         MetaStep(micro_index=6, type=MetaStepType.BWD, stage_index=1),
    #         MetaStep(micro_index=7, type=MetaStepType.BWD, stage_index=1),
    #     ],
    #     2: [
    #         MetaStep(micro_index=0, type=MetaStepType.FWD, stage_index=2),
    #         MetaStep(micro_index=1, type=MetaStepType.FWD, stage_index=2),
    #         MetaStep(micro_index=2, type=MetaStepType.FWD, stage_index=2),
    #         MetaStep(micro_index=3, type=MetaStepType.FWD, stage_index=2),
    #         MetaStep(micro_index=0, type=MetaStepType.FWD, stage_index=6),
    #         MetaStep(micro_index=1, type=MetaStepType.FWD, stage_index=6),
    #
    #         MetaStep(micro_index=2, type=MetaStepType.FWD, stage_index=6),
    #         MetaStep(micro_index=0, type=MetaStepType.BWD, stage_index=6),
    #         MetaStep(micro_index=3, type=MetaStepType.FWD, stage_index=6),
    #         MetaStep(micro_index=1, type=MetaStepType.BWD, stage_index=6),
    #         MetaStep(micro_index=4, type=MetaStepType.FWD, stage_index=2),
    #         MetaStep(micro_index=2, type=MetaStepType.BWD, stage_index=6),
    #         MetaStep(micro_index=5, type=MetaStepType.FWD, stage_index=2),
    #         MetaStep(micro_index=3, type=MetaStepType.BWD, stage_index=6),
    #         MetaStep(micro_index=6, type=MetaStepType.FWD, stage_index=2),
    #         MetaStep(micro_index=0, type=MetaStepType.BWD, stage_index=2),
    #         MetaStep(micro_index=7, type=MetaStepType.FWD, stage_index=2),
    #         MetaStep(micro_index=1, type=MetaStepType.BWD, stage_index=2),
    #         MetaStep(micro_index=4, type=MetaStepType.FWD, stage_index=6),
    #         MetaStep(micro_index=2, type=MetaStepType.BWD, stage_index=2),
    #         MetaStep(micro_index=5, type=MetaStepType.FWD, stage_index=6),
    #         MetaStep(micro_index=3, type=MetaStepType.BWD, stage_index=2),
    #         MetaStep(micro_index=6, type=MetaStepType.FWD, stage_index=6),
    #         MetaStep(micro_index=4, type=MetaStepType.BWD, stage_index=6),
    #         MetaStep(micro_index=7, type=MetaStepType.FWD, stage_index=6),
    #         MetaStep(micro_index=5, type=MetaStepType.BWD, stage_index=6),
    #
    #         #None,
    #         MetaStep(micro_index=6, type=MetaStepType.BWD, stage_index=6),
    #         MetaStep(micro_index=7, type=MetaStepType.BWD, stage_index=6),
    #         MetaStep(micro_index=4, type=MetaStepType.BWD, stage_index=2),
    #         MetaStep(micro_index=5, type=MetaStepType.BWD, stage_index=2),
    #         MetaStep(micro_index=6, type=MetaStepType.BWD, stage_index=2),
    #         MetaStep(micro_index=7, type=MetaStepType.BWD, stage_index=2),
    #     ],
    #     3: [
    #         MetaStep(micro_index=0, type=MetaStepType.FWD, stage_index=3),
    #         MetaStep(micro_index=1, type=MetaStepType.FWD, stage_index=3),
    #         MetaStep(micro_index=2, type=MetaStepType.FWD, stage_index=3),
    #         MetaStep(micro_index=3, type=MetaStepType.FWD, stage_index=3),
    #
    #         MetaStep(micro_index=0, type=MetaStepType.FWD, stage_index=7),
    #         MetaStep(micro_index=0, type=MetaStepType.BWD, stage_index=7),
    #         MetaStep(micro_index=1, type=MetaStepType.FWD, stage_index=7),
    #         MetaStep(micro_index=1, type=MetaStepType.BWD, stage_index=7),
    #         MetaStep(micro_index=2, type=MetaStepType.FWD, stage_index=7),
    #         MetaStep(micro_index=2, type=MetaStepType.BWD, stage_index=7),
    #         MetaStep(micro_index=3, type=MetaStepType.FWD, stage_index=7),
    #         MetaStep(micro_index=3, type=MetaStepType.BWD, stage_index=7),
    #         MetaStep(micro_index=4, type=MetaStepType.FWD, stage_index=3),
    #         MetaStep(micro_index=0, type=MetaStepType.BWD, stage_index=3),
    #         MetaStep(micro_index=5, type=MetaStepType.FWD, stage_index=3),
    #         MetaStep(micro_index=1, type=MetaStepType.BWD, stage_index=3),
    #         MetaStep(micro_index=6, type=MetaStepType.FWD, stage_index=3),
    #         MetaStep(micro_index=2, type=MetaStepType.BWD, stage_index=3),
    #         MetaStep(micro_index=7, type=MetaStepType.FWD, stage_index=3),
    #         MetaStep(micro_index=3, type=MetaStepType.BWD, stage_index=3),
    #         MetaStep(micro_index=4, type=MetaStepType.FWD, stage_index=7),
    #         MetaStep(micro_index=4, type=MetaStepType.BWD, stage_index=7),
    #         MetaStep(micro_index=5, type=MetaStepType.FWD, stage_index=7),
    #         MetaStep(micro_index=5, type=MetaStepType.BWD, stage_index=7),
    #         MetaStep(micro_index=6, type=MetaStepType.FWD, stage_index=7),
    #         MetaStep(micro_index=6, type=MetaStepType.BWD, stage_index=7),
    #         MetaStep(micro_index=7, type=MetaStepType.FWD, stage_index=7),
    #         MetaStep(micro_index=7, type=MetaStepType.BWD, stage_index=7),
    #
    #         MetaStep(micro_index=4, type=MetaStepType.BWD, stage_index=3),
    #         MetaStep(micro_index=5, type=MetaStepType.BWD, stage_index=3),
    #         MetaStep(micro_index=6, type=MetaStepType.BWD, stage_index=3),
    #         MetaStep(micro_index=7, type=MetaStepType.BWD, stage_index=3),
    #     ]
    # }
    compute_schedule ={
        0: [
            MetaStep(micro_index=0, type=MetaStepType.FWD, stage_index=0),
            MetaStep(micro_index=1, type=MetaStepType.FWD, stage_index=0),
            MetaStep(micro_index=2, type=MetaStepType.FWD, stage_index=0),
            MetaStep(micro_index=0, type=MetaStepType.FWD, stage_index=3),
            MetaStep(micro_index=1, type=MetaStepType.FWD, stage_index=3),
            MetaStep(micro_index=2, type=MetaStepType.FWD, stage_index=3),
            MetaStep(micro_index=3, type=MetaStepType.FWD, stage_index=0),
            None,
            None,

            MetaStep(micro_index=4, type=MetaStepType.FWD, stage_index=0),
            MetaStep(micro_index=0, type=MetaStepType.BWD, stage_index=3),
            MetaStep(micro_index=5, type=MetaStepType.FWD, stage_index=0),
            MetaStep(micro_index=1, type=MetaStepType.BWD, stage_index=3),
            MetaStep(micro_index=3, type=MetaStepType.FWD, stage_index=3),
            MetaStep(micro_index=2, type=MetaStepType.BWD, stage_index=3),
            MetaStep(micro_index=4, type=MetaStepType.FWD, stage_index=3),
            MetaStep(micro_index=0, type=MetaStepType.BWD, stage_index=0),
            MetaStep(micro_index=5, type=MetaStepType.FWD, stage_index=4),
            MetaStep(micro_index=1, type=MetaStepType.BWD, stage_index=0),
            None,
            MetaStep(micro_index=2, type=MetaStepType.BWD, stage_index=0),
            None,
            MetaStep(micro_index=3, type=MetaStepType.BWD, stage_index=3),
            MetaStep(micro_index=4, type=MetaStepType.BWD, stage_index=3),
            MetaStep(micro_index=5, type=MetaStepType.BWD, stage_index=3),
            MetaStep(micro_index=3, type=MetaStepType.BWD, stage_index=0),
            MetaStep(micro_index=4, type=MetaStepType.BWD, stage_index=0),
            MetaStep(micro_index=5, type=MetaStepType.BWD, stage_index=0),
        ],
        1: [
            None,
            MetaStep(micro_index=0, type=MetaStepType.FWD, stage_index=1),
            MetaStep(micro_index=1, type=MetaStepType.FWD, stage_index=1),
            MetaStep(micro_index=2, type=MetaStepType.FWD, stage_index=1),
            MetaStep(micro_index=3, type=MetaStepType.FWD, stage_index=1),
            MetaStep(micro_index=0, type=MetaStepType.FWD, stage_index=4),
            MetaStep(micro_index=1, type=MetaStepType.FWD, stage_index=4),
            None,

            MetaStep(micro_index=2, type=MetaStepType.FWD, stage_index=4),
            MetaStep(micro_index=0, type=MetaStepType.BWD, stage_index=4),
            MetaStep(micro_index=3, type=MetaStepType.FWD, stage_index=1),
            MetaStep(micro_index=1, type=MetaStepType.BWD, stage_index=4),
            MetaStep(micro_index=4, type=MetaStepType.FWD, stage_index=1),
            MetaStep(micro_index=2, type=MetaStepType.BWD, stage_index=4),
            MetaStep(micro_index=5, type=MetaStepType.FWD, stage_index=1),
            MetaStep(micro_index=0, type=MetaStepType.BWD, stage_index=1),
            MetaStep(micro_index=3, type=MetaStepType.FWD, stage_index=4),
            MetaStep(micro_index=1, type=MetaStepType.BWD, stage_index=1),
            MetaStep(micro_index=4, type=MetaStepType.FWD, stage_index=4),
            MetaStep(micro_index=2, type=MetaStepType.BWD, stage_index=1),
            MetaStep(micro_index=5, type=MetaStepType.FWD, stage_index=4),
            MetaStep(micro_index=3, type=MetaStepType.BWD, stage_index=4),
            None,

            MetaStep(micro_index=4, type=MetaStepType.BWD, stage_index=4),
            MetaStep(micro_index=5, type=MetaStepType.BWD, stage_index=4),
            MetaStep(micro_index=3, type=MetaStepType.BWD, stage_index=1),
            MetaStep(micro_index=4, type=MetaStepType.BWD, stage_index=1),
            MetaStep(micro_index=5, type=MetaStepType.BWD, stage_index=1),
        ],
        2: [
            None,
            None,
            MetaStep(micro_index=0, type=MetaStepType.FWD, stage_index=2),
            MetaStep(micro_index=1, type=MetaStepType.FWD, stage_index=2),
            MetaStep(micro_index=2, type=MetaStepType.FWD, stage_index=2),

            MetaStep(micro_index=0, type=MetaStepType.FWD, stage_index=5),
            MetaStep(micro_index=0, type=MetaStepType.BWD, stage_index=5),
            MetaStep(micro_index=1, type=MetaStepType.FWD, stage_index=5),
            MetaStep(micro_index=1, type=MetaStepType.BWD, stage_index=5),
            MetaStep(micro_index=2, type=MetaStepType.FWD, stage_index=5),
            MetaStep(micro_index=2, type=MetaStepType.BWD, stage_index=5),
            MetaStep(micro_index=3, type=MetaStepType.FWD, stage_index=2),
            MetaStep(micro_index=0, type=MetaStepType.BWD, stage_index=2),
            MetaStep(micro_index=4, type=MetaStepType.FWD, stage_index=2),
            MetaStep(micro_index=1, type=MetaStepType.BWD, stage_index=2),
            MetaStep(micro_index=5, type=MetaStepType.FWD, stage_index=2),
            MetaStep(micro_index=2, type=MetaStepType.BWD, stage_index=2),
            MetaStep(micro_index=3, type=MetaStepType.FWD, stage_index=5),
            MetaStep(micro_index=3, type=MetaStepType.BWD, stage_index=5),
            MetaStep(micro_index=4, type=MetaStepType.FWD, stage_index=5),
            MetaStep(micro_index=4, type=MetaStepType.BWD, stage_index=5),
            MetaStep(micro_index=5, type=MetaStepType.FWD, stage_index=5),
            MetaStep(micro_index=5, type=MetaStepType.BWD, stage_index=5),

            MetaStep(micro_index=3, type=MetaStepType.BWD, stage_index=2),
            MetaStep(micro_index=4, type=MetaStepType.BWD, stage_index=2),
            MetaStep(micro_index=5, type=MetaStepType.BWD, stage_index=2),
        ]
    }
    #scheduler = _time_schedule(compute_schedule, num_stages=6, num_ranks=3,num_microbatch=6)
    new_scheduler = add_send_recv(compute_schedule, num_stages=6, num_ranks=3,style='loop')

    print("\nSchedule table after filtering None:")
    filtered_schedule = {}
    for rank, schedule in new_scheduler.items():
        filtered_ops = [op for op in schedule]
        filtered_schedule[rank] = filtered_ops
        print(f"Rank {rank}: {filtered_ops}")