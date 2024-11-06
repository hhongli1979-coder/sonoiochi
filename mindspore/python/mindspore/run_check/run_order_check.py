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

"""
mindspore.comm_order_check

The goal is to provide a convenient API to check if the communication cycle waiting check.
"""
import csv
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
from typing import List, Dict, Union, Optional


class ExecuteOrder:
    """Represents a single record from the execute_order.csv file."""

    def __init__(self, graph_id: str, index: str, group: str, comm_rank: str,
                 primitive: str, src_rank: str = '', dest_rank: str = '', root_rank: str = ''):
        self.graph_id = graph_id
        self.index = index
        self.group = group
        self.comm_rank = comm_rank.split()  # Split comm_rank into a list of individual ranks
        self.primitive = primitive
        self.src_rank = src_rank
        self.dest_rank = dest_rank
        self.root_rank = root_rank

    def generate_key(self, rank: str, count: int) -> str:
        # 没有 src dest root等属性，表示集合通信，例如allGather等
        if not self.src_rank and not self.dest_rank and not self.root_rank:
            comm_str = ",".join(self.comm_rank)
            return f"{self.primitive}_{self.group}_({comm_str})_{count}th"

        # Send 或 Receive 情况
        if self.src_rank or self.dest_rank or self.root_rank:
            if self.primitive == "Send":
                return f"Send_Receive_{self.group}_({rank})->({self.dest_rank})_{count}th"
            elif self.primitive == "Receive":
                return f"Send_Receive_{self.group}_({self.src_rank})->({rank})_{count}th"

            # 除了 Send Receive，比如broadCast等
            parts = [
                f"{self.primitive}_{self.group}",
                f"commRank:({','.join(self.comm_rank)})"
            ]
            if self.src_rank:
                parts.append(f"srcRank:({self.src_rank})")
            if self.dest_rank:
                parts.append(f"destRank:({self.dest_rank})")
            if self.root_rank:
                parts.append(f"rootRank:({self.root_rank})")
            return "_".join(parts) + f"_{count}th"


class RankFolderParser:
    """
    Parses specified folder(s) and reads execute_order.csv files within rank_x folders.
    """

    REQUIRED_COLUMNS = [
        "graph_id", "index", "group", "comm_rank", "primitive",
        "src_rank", "dest_rank", "root_rank"
    ]

    def __init__(self, folders: Union[str, List[str]]):
        # Ensure folders is always a list of absolute paths
        if isinstance(folders, str):
            self.folders = [folders]
        else:
            self.folders = folders

        # Validate provided folders or rank_{x} paths
        self._validate_paths()

        # Store results here
        self.result_map: Dict[str, List[ExecuteOrder]] = {}

        # Determine optimal number of workers based on CPU count
        self.cpu_cores = cpu_count()
        self.max_threads = min(32, self.cpu_cores * 2)  # For I/O-bound tasks
        self.max_processes = min(32, self.cpu_cores)  # For CPU-bound tasks

    def _validate_paths(self):
        """
        Validate all provided paths.
        Each path must be either:
        - A valid absolute directory containing rank_{x} folders, or
        - A valid absolute path directly pointing to a rank_{x} folder.
        """
        for path in self.folders:
            if not os.path.isabs(path):
                raise ValueError(
                    f"Invalid path: {path}. "
                    f"Please provide an absolute path, e.g., '/absolute/path/to/folder' or '/absolute/path/to/rank_x'."
                )
            if not os.path.exists(path):
                raise ValueError(
                    f"Path does not exist: {path}. "
                    f"Ensure the path exists and is accessible."
                )

            # Check if it is a specific rank_{x} folder
            if os.path.isdir(path) and os.path.basename(path).startswith("rank_"):
                continue  # Valid rank_{x} folder

            # Check if it is a directory containing rank_{x} folders
            if os.path.isdir(path):
                if any(d.startswith("rank_") for d in os.listdir(path)):
                    continue  # Valid directory containing rank_{x} folders
                else:
                    raise ValueError(
                        f"No rank_x folders found in {path}. "
                        f"Ensure the directory contains at least one folder named 'rank_x', where x is an integer."
                    )

            # Invalid case
            raise ValueError(
                f"Invalid path: {path}. "
                f"Paths must either be rank_x folders or directories containing rank_x folders."
            )

    def parse(self) -> Dict[str, List[ExecuteOrder]]:
        """
        Main parsing function using a ProcessPoolExecutor to handle multiple paths.
        Each rank_{x} folder is processed in parallel.
        """
        with ProcessPoolExecutor(max_workers=self.max_processes) as process_executor:
            futures = [process_executor.submit(self._parse_path, path) for path in self.folders]
            for future in as_completed(futures):
                try:
                    path_result = future.result()
                    if path_result:
                        self.result_map.update(path_result)
                except Exception as e:
                    print(f"Error parsing path: {e}. Please check the folder's structure and content.")

        return self.result_map

    def _parse_path(self, path: str) -> Dict[str, List[ExecuteOrder]]:
        """
        Helper function to parse a single path. Handles both:
        - Direct rank_{x} folder paths.
        - Parent directories containing multiple rank_{x} folders.
        """
        result = {}

        # If the path is a rank_{x} folder, parse it directly
        if os.path.basename(path).startswith("rank_"):
            rank_id = os.path.basename(path).split("_")[1]
            rank_result = self._parse_rank_folder(path, rank_id)
            if rank_result:
                result[rank_id] = rank_result[1]  # Extract execute orders
            return result

        # If the path is a directory containing rank_{x} folders, parse all
        with ThreadPoolExecutor(max_workers=self.max_threads) as thread_executor:
            futures = []
            for d in os.listdir(path):
                if d.startswith("rank_"):
                    rank_id = d.split("_")[1]
                    rank_folder_path = os.path.join(path, d)
                    futures.append(thread_executor.submit(self._parse_rank_folder, rank_folder_path, rank_id))

            for future in as_completed(futures):
                try:
                    rank_id, execute_orders = future.result()
                    if execute_orders:
                        result[rank_id] = execute_orders
                except Exception as e:
                    print(f"Error processing rank folder: {e}. Please ensure the folder structure is correct.")

        return result

    def _parse_rank_folder(self, rank_folder_path: str, rank_id: str) -> Optional[tuple]:
        """
        Parse a single rank_{x} folders execute_order.csv file with header validation.
        """
        execute_order_file = os.path.join(rank_folder_path, "execute_order.csv")

        if not os.path.exists(execute_order_file):
            print(
                f"No execute_order.csv found in {rank_folder_path}. Skipping this folder. "
                f"Ensure the rank_{rank_id} folder contains a valid execute_order.csv file."
            )
            return rank_id, None

        execute_orders = []

        try:
            with open(execute_order_file, mode='r', encoding='utf-8') as file:
                csv_reader = csv.DictReader(file)

                # Validate the header
                if csv_reader.fieldnames != self.REQUIRED_COLUMNS:
                    print(
                        f"Invalid header in {execute_order_file}. Skipping this file. "
                        f"Expected columns: {self.REQUIRED_COLUMNS}. "
                        f"Ensure the file contains the correct column names."
                    )
                    return rank_id, None

                # Read and parse data rows
                for row in csv_reader:
                    execute_order = ExecuteOrder(
                        graph_id=row["graph_id"],
                        index=row["index"],
                        group=row["group"],
                        comm_rank=row["comm_rank"],
                        primitive=row["primitive"],
                        src_rank=row["src_rank"],
                        dest_rank=row["dest_rank"],
                        root_rank=row["root_rank"]
                    )
                    execute_orders.append(execute_order)
        except Exception as e:
            print(
                f"Error reading {execute_order_file}: {e}. "
                f"Please check the file format and encoding (UTF-8 required)."
            )
            return rank_id, None

        return rank_id, execute_orders


def modify_execute_orders(execute_orders_map: dict) -> dict:
    result = {}

    for rank, execute_orders in execute_orders_map.items():
        count_map = defaultdict(int)

        new_orders = []
        for order in execute_orders:
            count_key = (
                order.primitive, order.group, tuple(order.comm_rank), order.src_rank, order.dest_rank,
                order.root_rank)
            count_map[count_key] += 1
            new_key = order.generate_key(rank, count_map[count_key])
            new_orders.append(new_key)

        result[rank] = new_orders

    return result


def parse_and_validate(data: dict, all_rank: bool = True):
    def parse_elements(value: str) -> set:
        """Extract unique elements inside parentheses from a string."""
        return {item.strip() for group in re.findall(r'\((.*?)\)', value) for item in group.split(',')}

    if not isinstance(data, dict):
        print("ERROR: Input must be a dictionary with string keys and lists of strings as values.")
        return

    key_to_values = {key: set(values) for key, values in data.items() if
                     isinstance(values, list) and all(isinstance(v, str) for v in values)}

    for key, values in data.items():
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            print(f"ERROR: Values for key '{key}' must be a list of strings.")
            continue

        for value in values:
            try:
                elements = parse_elements(value)
            except Exception as e:
                print(f"ERROR: Unable to parse elements from value '{value}' in key '{key}'. Error: {e}")
                continue

            # Check for missing keys if all_rank is True
            if all_rank:
                missing_keys = elements - key_to_values.keys()
                if missing_keys:
                    print(f"ERROR: The following keys are missing for value '{value}': {missing_keys}")
                    continue

            # Check if the value is present in the referenced keys
            for element in (elements & key_to_values.keys() if not all_rank else elements):
                if value not in key_to_values[element]:
                    print(f"ERROR: Key '{element}' is missing the value '{value}'.")

    print("Validation complete.")


def detect_cycle_in_graph(ranks_map):
    """
    Detects a cycle in the directed graph constructed from ranks_map.

    Args:
    - ranks_map (dict): A dictionary where keys are rank names and values are lists of nodes.

    Returns:
    - tuple: (cycle_path, cycle_ranks) where cycle_path is a list of nodes forming the cycle and cycle_ranks
             is a list of rank transitions corresponding to the cycle path.
    """
    # Step 1: Build the directed graph and track edges with ranks
    graph = defaultdict(list)
    rank_edges = {}

    for rank, nodes in ranks_map.items():
        for i in range(len(nodes) - 1):
            u, v = nodes[i], nodes[i + 1]
            graph[u].append(v)
            rank_edges[(u, v)] = rank

    # Step 2: Detect cycle using DFS with path and rank tracking
    visited = set()
    recursion_stack = set()
    path = []
    cycle_path = []
    cycle_ranks = []

    def dfs(node):
        if node in recursion_stack:
            # Identify the cycle path from the recursion stack
            cycle_index = path.index(node)
            cycle_path.extend(path[cycle_index:])
            for i in range(cycle_index, len(path) - 1):
                u, v = path[i], path[i + 1]
                cycle_ranks.append(f"{rank_edges[(u, v)]} {u} -> {v}")
            # Add the closing edge for the cycle
            cycle_ranks.append(f"{rank_edges[(path[-1], node)]} {path[-1]} -> {node}")
            return True

        if node in visited:
            return False

        visited.add(node)
        recursion_stack.add(node)
        path.append(node)

        for neighbor in graph[node]:
            if dfs(neighbor):
                return True

        # Backtrack
        recursion_stack.remove(node)
        path.pop()
        return False

    nodes = list(graph.keys())
    for node in nodes:
        if node not in visited:
            if dfs(node):
                return cycle_path, cycle_ranks

    return None, None


def _determine_all_rank(folders_):
    """
    Determine the value of all_rank based on the input folders_.

    Args:
        folders_ (str | list): Folder path(s) to process.

    Returns:
        bool | None: Returns True/False for valid inputs, or None for invalid inputs.
    """
    if isinstance(folders_, str) and folders_:
        return True
    elif isinstance(folders_, list):
        if len(folders_) == 1:
            return True
        elif len(folders_) > 1:
            return False
        else:
            return None
    else:
        return None


def _output_cycle_results(cycle_path, cycle_ranks):
    """
    Helper function to output cycle detection results.

    Args:
        cycle_path (list): List of nodes forming a cycle, if any.
        cycle_ranks (list): List of ranks involved in the cycle.

    Returns:
        None: Outputs results to the console.
    """
    if cycle_path:
        print("Cycle detected:")
        print(" -> ".join(cycle_path) + f" -> {cycle_path[0]}")  # Close the cycle
        print("Involving ranks:")
        for rank in cycle_ranks:
            print(rank)
    else:
        print("No cycle detected.")


def run_order_check(folders_):
    """
    Main function to parse, validate, and detect cycles in rank folder execution orders.

    Args:
        folders_ (str | list): Folder path(s) to process. Can be a string or a list of strings.

    Returns:
        None: Outputs cycle detection results or validation status.
    """
    # Validate folders_ input and determine all_rank
    all_rank = _determine_all_rank(folders_)

    if all_rank is None:  # Input validation failed
        print("ERROR: Invalid input. `folders_` must be a non-empty string or a list with at least one string element.")
        return

    # Parse folders
    parser = RankFolderParser(folders_)
    result_map = parser.parse()

    # Modify execution orders
    modified_orders = modify_execute_orders(result_map)

    # Parse and validate execution orders
    parse_and_validate(modified_orders, all_rank)

    # Detect cycles
    cycle_path, cycle_ranks = detect_cycle_in_graph(modified_orders)

    # Output results
    _output_cycle_results(cycle_path, cycle_ranks)
