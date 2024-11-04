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
import time
from typing import Dict, Any
from collections import defaultdict
from multiprocessing import Manager
from concurrent.futures import ProcessPoolExecutor, as_completed


from mindspore import log as logger
from mindspore.profiler.common.process_bar import ProcessBar
from mindspore.profiler.analysis.parser.base_parser import BaseParser


class TaskManager:
    """
    Manages the execution of workflows consisting of multiple parsers.
    """

    ROUND_DECIMAL = 2

    def __init__(self):
        """
        Initialize the TaskManager with empty workflows and cost time tracking.
        """
        self.workflows: Dict[str, BaseParser] = defaultdict(BaseParser)
        self.show_process: Dict[str, bool] = defaultdict(bool)
        self.flows_cost_time: Dict[str, Dict[str, Any]] = Manager().dict()

    @property
    def cost_time(self) -> Dict[str, Dict[str, Any]]:
        # convert Manager().dict() to dict for json serialization
        return dict(self.flows_cost_time)

    def create_flow(
        self, *parsers: BaseParser, flow_name: str, show_process: bool = False
    ) -> None:
        """
        Create a workflow with a list of parsers.

        Args:
            *parsers (BaseParser): The parsers to be executed in the workflow.
            flow_name (str): The name of the workflow.
            show_process (bool): Whether to show the process bar of the workflow.

        Raises:
            ValueError: If any of the provided parsers is not an instance of BaseParser.
        """
        if not parsers:
            logger.error("No parsers provided")
            return

        if not isinstance(parsers[0], BaseParser):
            raise ValueError(
                f"parser {parsers[0].__class__.__name__} must be a BaseParser"
            )

        head = parsers[0]
        for parser in parsers[1:]:
            if not isinstance(parser, BaseParser):
                raise ValueError(
                    f"parser {parser.__class__.__name__} must be a BaseParser"
                )
            head.set_next(parser)
            head = parser

        self.workflows[flow_name] = parsers[0]
        self.show_process[flow_name] = show_process

    def run(self, data: Any = None) -> None:
        """
        Run all workflows with the given data using a ProcessPoolExecutor.

        Args:
            data (Any): The data to be processed by the workflows.
        """
        with ProcessPoolExecutor() as executor:
            future_to_flow = {
                executor.submit(self._run_flow, flow_name, parsers, data): flow_name
                for flow_name, parsers in self.workflows.items()
            }
            for future in as_completed(future_to_flow):
                flow_name = future_to_flow[future]
                try:
                    future.result()
                except Exception as e:
                    logger.error("Flow %s encountered an error: %s", flow_name, e)

    def _run_flow(self, flow_name: str, parsers: BaseParser, data: Any) -> None:
        """
        Run a single workflow with the given data.

        Args:
            flow_name (str): The name of the workflow.
            parsers (BaseParser): The parsers to be executed in the workflow.
            data (Any): The data to be processed by the workflow.
        """
        start_time = time.perf_counter()
        parser_cost_time = defaultdict(float)

        parsers = (
            ProcessBar(parsers, desc="Parsing")
            if self.show_process[flow_name]
            else parsers
        )

        for parser in parsers:
            try:
                parser_start_time = time.perf_counter()
                data = parser.parse(data)
                parser_end_time = time.perf_counter()
                parser_cost_time[parser.__class__.__name__] = round(
                    parser_end_time - parser_start_time, self.ROUND_DECIMAL
                )
            except Exception as e:
                logger.error("Parser %s error: %s", parser.__class__.__name__, str(e))
                break

        end_time = time.perf_counter()
        # Record the cost time of the workflow
        self.flows_cost_time[flow_name] = {
            "total_time_seconds": round(end_time - start_time, self.ROUND_DECIMAL),
            "parser_times_seconds": parser_cost_time,
        }

    def print_cost_time_table(self) -> None:
        """
        Print a formatted table of the cost time for each parser in each workflow.
        """
        cost_time_header = "Cost Time (seconds)"
        percent_header = "Percentage (%)"

        flow_width = 30
        parser_width = 30
        cost_time_width = len(cost_time_header) + 5
        percent_width = len(percent_header) + 5

        print(
            f"{'Flow':<{flow_width}} {'Parser':<{parser_width}} {cost_time_header:<{cost_time_width}} {percent_header:<{percent_width}}"
        )
        print("=" * (flow_width + parser_width + cost_time_width + percent_width))

        for flow_name, cost_info in self.flows_cost_time.items():
            total_time = cost_info["total_time_seconds"]
            for parser_name, cost_time in cost_info["parser_times_seconds"].items():
                percentage = (cost_time / total_time) * 100 if total_time > 0 else 0
                print(
                    f"{flow_name:<{flow_width}} {parser_name:<{parser_width}} {cost_time:<{cost_time_width}.2f} {percentage:<{percent_width}.2f}"
                )

        print("=" * (flow_width + parser_width + cost_time_width + percent_width))
