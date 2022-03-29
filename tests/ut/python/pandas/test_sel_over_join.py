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
# ==============================================================================
import math
import numpy as np
import mindspore.pandas as ms_pd
import pandas as pd
import time

# For profiling
import cProfile
import pstats
import io
from pstats import SortKey

N_PARTITIONS = 1
N_FACT_ROWS = 10000
N_FACT_COLS = 20
N_DIM_ROWS = 1000
N_DIM_COLS = 64
N_REPEATS = 100
SELECT_FF = pow(10, -2)
JOIN_FF = 0.04
START_VALUE = 1000000  # the starting value of the generated number
STEP = 1  # the increment of each generated number


def test_sel_over_join(args):
    def create_fact_df(module, lazy_mode):
        l_rows = rows
        # Fix the width of the fact table
        l_columns = N_FACT_COLS
        if l_rows < N_FACT_ROWS:
            l_rows = N_FACT_ROWS
        # the number of repetitions of each value in the dataset
        repeats = N_REPEATS

        start = START_VALUE
        step = STEP
        unique_values = math.ceil(l_rows / repeats)  # work on the rounding
        rows_after_rounding = unique_values * repeats

        # Generate a [rows x 1] array of numbers from <start> to <end> repeating <n> times
        joincol_value = np.arange(1, repeats + 1, 1).repeat(rows_after_rounding / repeats).reshape(rows_after_rounding, 1)
        array = np.arange(start, start + unique_values, step).repeat(repeats).reshape(rows_after_rounding, 1)
        data = np.concatenate((joincol_value, array), axis=1)
        np.random.shuffle(data)
        array = data[:, 1].reshape(rows_after_rounding, 1)
        for i in range(2, l_columns):
            temp_array = array.copy()
            # When the dataframe is large (100M), this shuffle below takes a significant portion of the entire run time.
            # np.random.shuffle(temp_array)
            data = np.concatenate((data, temp_array), axis=1)
        col_names = ['joincol']
        for i in range(1, l_columns):
            col_names.append('col'+str(i))
        if lazy_mode:
            module.config.mode = 'lazy'
            try:
                plan = module.DataFrame(data, columns=col_names)
                df = module.run(plan)
            finally:
                module.config.mode = 'eager'
        else:
            df = module.DataFrame(data, columns=col_names)

        # print(f"df.shape = {df.shape}")
        return df, rows_after_rounding

    def create_dim_df(fact_nrows, join_ff, module, lazy_mode):
        l_rows = math.ceil(fact_nrows / 100)
        if l_rows < N_DIM_ROWS:
            l_rows = N_DIM_ROWS
        l_columns = columns
        if l_columns < 0:
            l_columns = N_DIM_COLS
        start = 1
        step = 1

        # join_ff must be greater than 0
        # limit the expanding factor to not more than 4. This is not a hard limit.
        assert 0 < join_ff <= 4
        if join_ff < 0:
            join_ff = JOIN_FF
        if join_ff <= 1.0:
            unique_values = int(100 * join_ff)
            array1 = np.arange(start, start + unique_values, step).reshape(unique_values, 1)
        else:  # join_ff > 1.0
            unique_values = 100
            multiplying_factor = int(join_ff)
            array1 = np.arange(start, start + unique_values, step).repeat(multiplying_factor).reshape\
                (unique_values * multiplying_factor, 1)
        remaining_rows = l_rows - unique_values
        array2 = np.arange(101, remaining_rows + 101, step).reshape(remaining_rows, 1)
        array = np.concatenate((array1, array2), axis=0)
        np.random.shuffle(array)
        data = array
        for i in range(1, l_columns):
            temp_array = array.copy()
            data = np.concatenate((data, temp_array), axis=1)

        col_names = ['dcol'+str(i) for i in range(1, l_columns+1)]
        if lazy_mode:
            module.config.mode = 'lazy'
            try:
                plan = module.DataFrame(data, columns=col_names)
                df = module.run(plan)
            finally:
                module.config.mode = 'eager'
        else:
            df = module.DataFrame(data, columns=col_names)

        # print(f"df.shape = {df.shape}")
        return df

    def create_test_data(module, lazy_mode, join_ff):
        fact_df, fact_nrows = create_fact_df(module, lazy_mode)
        dim_df = create_dim_df(fact_nrows, join_ff, module, lazy_mode)
        return fact_df, dim_df

    def generate_test(num_output_columns, selectivity: float):
        output_columns = ['joincol']

        # Pick one column in the fact table to use in the local predicate
        suffix = np.random.randint(1, N_FACT_COLS)
        pred_col = 'col' + str(suffix)
        # Include the predicate column to check the result.
        # Even it is already in the output, we still add it
        # so that we have a consistent shape of the result across all the configurations.
        # Note: Each configuration picks a random set of output columns and the column used in the predicate.
        output_columns.append(pred_col)
        comp_op = '<'
        alt_comp_op = 'lt'

        # Add more output columns from the dimension table by randomly picking them
        for i in range(1, num_output_columns):
            suffix = np.random.randint(1, N_DIM_COLS)
            while 'dcol' + str(suffix) in output_columns:
                suffix = np.random.randint(1, N_DIM_COLS)
            output_columns.append('dcol' + str(suffix))

        l_rows = rows
        repeats = N_REPEATS  # the number of repetitions of the same number in the dataset
        start = START_VALUE  # the starting value of the generated number
        unique_values = math.ceil(l_rows / repeats)  # work on the rounding
        if selectivity <= pow(10, -3):
            l_selectivity = pow(10, -3)
        elif selectivity <= pow(10, -2):
            l_selectivity = pow(10, -2)
        elif selectivity <= pow(10, -1):
            l_selectivity = pow(10, -1)
        else:
            l_selectivity = pow(10, 0)
        constant = start + int(unique_values * l_selectivity)

        stmt1 = "df1.merge(df2, how='inner', left_on='joincol', right_on='dcol1')"
        stmt2 = "r1[r1.{0} {1} {2}][{3}]".format(pred_col, comp_op, constant, output_columns)
        return stmt1, stmt2

    def test_pandas(df1, df2, num_output_columns, selectivity):
        command1, command2 = generate_test(num_output_columns, selectivity)
        r1 = eval(command1)
        res = eval(command2)
        return command1 + "\n... " + command2, res

    def test_mindspore(df1, df2, num_output_columns, selectivity):
        # It generates the same statement as in pandas mode.
        command1, command2 = generate_test(num_output_columns, selectivity)
        r1 = eval(command1)
        res = eval(command2)
        # print(f"shape(df1.join(df2)) = {r1.shape}")
        # print(f"{r1[['joincol']]}")
        # print(f"{r1[['joincol', 'col3']].groupby(by='joincol').min()}")
        # print(f"{r1[['joincol', 'col3']].groupby(by='joincol').max()}")
        # print(f"shape(res) = {res.shape}")
        # print(res)
        """
        df1, df2 = create_test_data(module, lazy_mode)
        print("df1 =")
        print(df1)
        print("df2 =")
        print(df2)
        res = df1.merge(df2, left_on='joincol', right_on='dcol1')
        print(f"shape(df1.join(df2)) = {res.shape}")
        """

        return command1 + "\n... " + command2, res

    def test_mindspore_lazy_mode(df1, df2, num_output_columns, selectivity):
        command1, command2 = generate_test(num_output_columns, selectivity)
        ms_pd.config.mode = 'lazy'
        try:
            r1 = eval(command1)
            plan = eval(command2)
            # res = ms_pd.debug(plan, pr_stats=False, pr_details=True, pr_runtime=True)
            res = ms_pd.run(plan)
        finally:
            ms_pd.config.mode = 'eager'

        return command1 + "\n... " + command2, res

    def run_test(test_modules, create_fn):
        print("create function is", create_fn.__name__)

        prev_module = ""
        prev_lazy = False
        prev_parallelism = ""
        prev_part_size = (0, 0)
        prev_df1 = prev_df2 = None
        if rows <= N_FACT_ROWS:
            exponent_list = [-2, -1]
        elif rows <= pow(10, 5):
            exponent_list = [-3, -2, -1]
        elif rows <= pow(10, 6):
            exponent_list = [-3, -2, -1]
        else:
            exponent_list = [-4, -3, -2]

        baseline_result = dict()
        for _test_suite, _module, _lazy_mode, _parallelism, _part_size in test_modules:
            if _module == ms_pd:
                print("setting mindspore config, old val", module.config.concurrency, "new val", _parallelism)
                _module.config.concurrency = _parallelism
                _module.config.partition_shape = _part_size
            for i in range(1, repeat + 1):
                for num_output_columns in [16, 32]:
                    assert num_output_columns < columns
                    for exponent in exponent_list:
                        selectivity = pow(10, exponent)
                        if prev_module == _module and prev_lazy == _lazy_mode and \
                                prev_parallelism == _parallelism and prev_part_size == _part_size:
                            skip_create_fn = True
                            df1 = prev_df1
                            df2 = prev_df2
                        else:
                            skip_create_fn = False
                            prev_module = _module
                            prev_lazy = _lazy_mode
                            prev_parallelism = _parallelism
                            prev_part_size = _part_size
                        print("### rows={0}, columns={1}, out_columns={2}, ff(local_pred)= 10^{3}, "
                              "ff(join_pred)= {4}, run={5}".format(
                            rows, columns, num_output_columns, exponent, join_ff, i))
                        t1 = time.time()
                        if not skip_create_fn:
                            # Try to influence Python to free up the memory
                            # when df holds up the big df from previous run
                            df1 = df2 = None
                            df1, df2 = create_fn(_module, _lazy_mode, join_ff)
                            prev_df1 = df1
                            prev_df2 = df2
                        t2 = time.time()
                        # Run profiler to capture the run-time stats
                        if profiling:
                            pr = cProfile.Profile()
                            pr.enable()
                        run_command, run_result = _test_suite(df1, df2, num_output_columns, selectivity)
                        if profiling:
                            pr.disable()
                        t3 = time.time()
                        if skip_create_fn:
                            create_time = "<skip>"
                        else:
                            create_time = t2 - t1
                        function_time = t3 - t2
                        total_time = t3 - t1
                        print(f"### {_test_suite.__name__}:{_module.__name__}:lazy={_lazy_mode}, {_parallelism}, " +
                              f"partitions={_part_size[0]}x{_part_size[1]}, run_time={function_time}, " +
                              f"create_time={create_time},total={total_time}")
                        print(">>> {0}".format(run_command))
                        print(f"shape(result) = {run_result.shape}")

                        if show_result:
                            print(f"\nresult = \n{run_result.head}")

                        if profiling:
                            print("\nprofiling data")
                            # Output the run-time stats
                            s = io.StringIO()
                            sortby = SortKey.CUMULATIVE
                            ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
                            ps.print_stats()
                            print(s.getvalue())

                        # Check the result with the baseline
                        if _test_suite == test_pandas:
                            # We only compare the shape of the result
                            baseline_result[(num_output_columns, exponent)] = run_result.shape
                        else:
                            try:
                                orig_result = baseline_result[(num_output_columns, exponent)]
                            except KeyError:
                                print("No baseline result to compare.")
                            else:
                                # Check the answer
                                assert orig_result == run_result.shape

    print("Run the selection/projection performance test")

    rows = args.rows
    columns = args.columns
    if rows < 0:
        rows = N_FACT_ROWS
    # Round to the closest pow(10,n)
    elif rows < 1000:
        rows = 1000
    # Round to the closest of pow(10,n)
    else:
        for exp in range(4, 10):
            if rows < pow(10, exp):
                rows = round(rows / (pow(10, exp - 1)) * pow(10, exp - 1))
                break
    if rows > pow(10, 9):
        # Cap the maximum to 1 billion rows
        rows = pow(10, 9)

    # Cap the maximum to 128 columns
    if columns <= 0 or columns > N_DIM_COLS:
        columns = N_DIM_COLS

    # Join predicate filter factor
    if args.join_ff == 1:
        join_ff = JOIN_FF
    elif args.join_ff == 2:
        join_ff = 0.10
    elif args.join_ff == 3:
        join_ff = 1.00
    else:
        join_ff = 2.00

    # Parse and interpret other input arguments
    if args.mode != 'pd':
        if args.mode != 'ms':
            print("Warning: change mode to 'mindspore.pandas'")
        module = ms_pd
        if args.parallelism == 'mt':
            parallelism = 'multithread'
        elif args.parallelism == 'mp':
            print("Warning: parallelism mp is not yet supported, change mode to 'mt'")
            parallelism = 'multithread'
        else:
            if args.parallelism != 'st':
                print("Warning: change parallelism to 'st'")
            parallelism = 'singlethread'
        if args.partitions > 0 and args.partitions <= 1024:
            if args.partitions < 16:
                partitions = (args.partitions, N_PARTITIONS)
            else:
                partitions = (args.partitions, 16)
        else:
            partitions = (N_PARTITIONS, N_PARTITIONS)
        if args.lazy_mode:
            lazy_mode = True
            test_suite = test_mindspore_lazy_mode
        else:
            lazy_mode = False
            test_suite = test_mindspore
    else:
        module = pd
        if args.parallelism != 'st':
            print("Warning: parallelism is ignore in mode 'pandas'")
        parallelism = 'singlethread'
        if args.partitions != 1:
            print("Warning: partitions is ignore in mode 'pandas'")
        partitions = (N_PARTITIONS, N_PARTITIONS)
        if args.lazy_mode:
            print("Warning: lazy_mode is ignore in mode 'pandas'")
        lazy_mode = False
        test_suite = test_pandas

    if args.compare_result:
        modules = [(test_pandas, pd, 'singlethread', '')]
    else:
        modules = []
    modules.append((test_suite, module, lazy_mode, parallelism, partitions))

    if args.repeat <= 1:
        repeat = 1
    elif args.repeat > 10:
        repeat = 10
    else:
        repeat = args.repeat
    profiling = args.profiling
    show_result = args.show_result
    run_test(modules, create_test_data)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    # default is pandas, valid options are {"pd", "ms"}
    parser.add_argument("--mode", default="pd", type=str, help="valid values: pd or ms")
    # default is run_test1, 0 is ms_pd baseline, 2 is run_test2
    parser.add_argument("--rows", default=N_FACT_ROWS, type=int, help=f"default: {N_FACT_COLS}")
    parser.add_argument("--columns", default=N_DIM_COLS, type=int, help=f"default: {N_DIM_COLS}")
    parser.add_argument("--join_ff", default=1, type=int, help="1: 0.04, 2: 0.10, 3: 1.00, 4: 2.00")
    # valid only when mode="ms"
    parser.add_argument("--partitions", default=N_PARTITIONS, type=int, help=f"default: {N_PARTITIONS}")
    # default is single-threading, valid options are {"st", "mt", "mp"}, "mt" and "mp" are valid only when mode="ms"
    parser.add_argument("--parallelism", default="st", type=str, help="valid values: st or mt")
    parser.add_argument("--repeat", default=1, type=int, help="run N times")
    parser.add_argument("--profiling", action='store_true', help="print cProfile output")
    parser.add_argument("--show_result", action='store_true', help="print (part of) the result")
    parser.add_argument("--compare_result", action='store_true', help="run the baseline and compare result")
    parser.add_argument("--lazy_mode", action='store_true', help="run the input plan in lazy mode")

    try:
        args = parser.parse_args()
    except argparse.ArgumentError:
        parser.print_help()
    else:
        print(f"Start time = {time.asctime()}")
        t_start = time.time()
        test_sel_over_join(args)
        t_end = time.time()
        print(f"End time = {time.asctime()}")
        print(f"Total execution time = {t_end - t_start} seconds")
