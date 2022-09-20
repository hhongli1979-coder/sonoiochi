/**
 * Copyright 2022 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <math.h>
#include "mode_impl.cuh"
#include <map>
#include <algorithm>
#include <iostream>
#include <stdio.h>
template <typename T, typename S>
__global__ void Mode(const size_t size, const size_t inner_size,T *input, T *values, S *indices, int dim, bool keepdim) {
for (size_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < size; pos += blockDim.x * gridDim.x) {
    //printf("e1");
    //printf("%d " ,static_cast<int>(pos));
    //printf("input[%d]=%d",static_cast<int>(pos),input[static_cast<int>(pos)]);
    size_t idx[999]={0};
    for(size_t i=0;i<inner_size;i++)
        idx[i]=i;
    size_t  x = pos;
    //printf("outer_size = %d\n",size);
    //printf("inner_size = %d\n",inner_size);
    //printf("x= %d,y= %d\n",x,y);
    //printf("e2");
    //printf("e3");
    for(size_t m=x*inner_size;m<x*inner_size+inner_size;m++){//控制比较轮次，一共 n-1 趟
            //printf("@x*inner_size=%d@\n",x*inner_size);
            for(size_t n=x*inner_size;n<x*inner_size+x*inner_size+inner_size-m-1;n++){//控制两个挨着的元素进行比较

            if(input[n] > input[n+1]){
                T temp = input[n];
                input[n] = input[n+1];
                input[n+1] = temp;
                size_t temp_index=idx[n%inner_size];
                idx[n%inner_size]=idx[(n+1)%inner_size];
                idx[(n+1)%inner_size]=temp_index;
            }
        }
    }
     //end sort
     /*
     for(size_t i=x*inner_size;i<x*inner_size+inner_size;i++){//控制比较轮次，一共 n-1 趟
        printf("i=%d\n",i);
        printf("input=%d\n",input[i]);
        }*/
	size_t i = x*inner_size;
	int  MaxCount=0 ;
	size_t index = x*inner_size;//??
    //printf("e4");
    T mode_data;
	while (i < x*inner_size+inner_size-1 )//遍历
	{
		int count = 1;
		size_t j;
		for (j = i; j < x*inner_size+inner_size-1; j++)
		{   //printf("e4.1");
			if (input[j] == input[j + 1])//存在连续两个数相等，则众数+1
			{
				count++;
				//printf("e4.1.1 ");
			}
			else
			{   //printf("e4.1.2");
				break;

			}
		}
		//printf("e4.2");
		if (MaxCount < count)
		{
			MaxCount = count;//当前最大众数
			index = j;//当前众数标记位置
			mode_data=input[j];
		}
		++j;
		i = j;//位置后移到下一个未出现的数字
		//printf("e4.3");
		//printf("MaxCount = %d",MaxCount);
	}
	//printf("e5");
	values[pos] = mode_data;
	//printf("moda_data=%d",mode_data);
	//printf("##index= %d##",index);
	//printf("e6");
	 //for(size_t i=0;i<inner_size;i++)
   // {
     // if(input[x*inner_size+i]==a[index]) idx=i;
   // }
    indices[pos]=idx[index%inner_size];
    //printf("e7");
    }
  return;
}



template <typename T, typename S>
void CalMode(const size_t size, const size_t inner_size,T *input, T *values, S *indices, int dim, bool keepdim, const uint32_t &device_id, cudaStream_t cuda_stream) {

  //printf("add1");
  Mode<<<CUDA_BLOCKS(device_id, size), CUDA_THREADS(device_id), 0, cuda_stream>>>(size,inner_size,input,values,indices, dim, keepdim);
  //printf("add2");
  return;
}

template
CUDA_LIB_EXPORT void CalMode<half,int64_t>(const size_t size,const size_t inner_size,  half *input,  half *values,
                                        int64_t *indices, int dim, bool keepdim,const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalMode<float,int64_t>(const size_t size, const size_t inner_size, float *input,  float *values,
                                        int64_t *indices, int dim, bool keepdim,const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalMode<double,int64_t>(const size_t size,const size_t inner_size,  double *input,  double *values,
                                        int64_t *indices, int dim, bool keepdim,const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalMode<uint8_t,int64_t>(const size_t size, const size_t inner_size, uint8_t *input,  uint8_t *values,
                                        int64_t *indices, int dim, bool keepdim,const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalMode<int16_t,int64_t>(const size_t size,const size_t inner_size,  int16_t *input,  int16_t *values,
                                        int64_t *indices, int dim, bool keepdim,const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalMode<int32_t,int64_t>(const size_t size, const size_t inner_size, int32_t *input,  int32_t *values,
                                        int64_t *indices, int dim, bool keepdim,const uint32_t &device_id, cudaStream_t cuda_stream);
template
CUDA_LIB_EXPORT void CalMode<int64_t,int64_t>(const size_t size, const size_t inner_size, int64_t *input,  int64_t *values,
                                        int64_t *indices, int dim, bool keepdim,const uint32_t &device_id, cudaStream_t cuda_stream);

//end
