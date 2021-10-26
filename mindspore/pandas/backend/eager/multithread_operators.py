import concurrent.futures
import numpy as np
import pandas

from .partition import Partition

def map(partitions, map_func):
    num_rows, num_cols = partitions.shape
    output_partitions_list = [[0]*num_cols]*num_rows
    with concurrent.futures.ThreadPoolExecutor() as executor:
        future_parts = {executor.submit(part.apply, map_func) : part for row_parts in partitions for part in row_parts}
        for future in concurrent.futures.as_completed(future_parts):
            input_part = future_parts[future]
            output_part = future.result()
            output_partitions_list[output_part.coord[0]][output_part.coord[1]] = output_part
    return np.array(output_partitions_list)

def reduce(partitions, reduce_func):
    num_rows, num_cols = partitions.shape
    col_parts = []
    for j in range(num_cols):
        col_parts.append(Partition(pandas.concat([part.get() for part in partitions[:, j]])))
    output_partitions = np.array(
        [
            [part.apply(reduce_func) ]
            for part in col_parts
        ]
    )
    return output_partitions

def repartition(partitions, output_shape):
    input_shape = partitions.shape
    
    def slice_task(df, i, j, part_row_size, part_col_size, p, q):
        return Partition(
                    df.iloc[i : i + part_row_size, j : j + part_col_size].copy(),
                    (p, q), 
                    part_row_size,
                    part_col_size)
    
    if input_shape == (1,1):
        df = partitions[0,0].get()
        part_row_size = max(1, round(len(df) / output_shape[0]))
        part_col_size = max(1, round(len(df.columns) / output_shape[1]))
        output_partitions_list = [[0]*output_shape[1]]*output_shape[0]
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future_parts = {}
            for i, p in zip(range(0, len(df), part_row_size), range(output_shape[0])):
                for j, q in zip(range(0, len(df.columns), part_col_size), range(output_shape[1])):
                    future_parts[executor.submit(slice_task, df, i, j, part_row_size, part_col_size, p, q)] = (p,q)
            
            for future in concurrent.futures.as_completed(future_parts):
                input_coord = future_parts[future]
                print("input_coord", input_coord)
                output_part = future.result()
                output_partitions_list[output_part.coord[0]][output_part.coord[1]] = output_part
        
        return np.array(output_partitions_list)
    else:
        print('Repartition not supported')
        return None

def to_pandas(partitions):
    row_dfs = [pandas.concat([part.get() for part in row_parts], axis=1) for row_parts in partitions]
    output_df = pandas.concat(row_dfs)
    return output_df

