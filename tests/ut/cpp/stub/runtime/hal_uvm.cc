/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#include <unistd.h>
#include "acl/acl_rt.h"
#include "uvm_dom_mng.h"

/**
 * @ingroup AscendCL
 * @brief Create domain
 *
 * @param domName [IN]     domain name
 * @param domId [IN]       domain id
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halCreateDom(const char *domName, uint32_t domId) { return ACL_SUCCESS; }

/**
 * @ingroup AscendCL
 * @brief Destroy domain
 *
 * @param domName [IN]     domain name
 * @param domId [IN]       domain id
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halDestroyDom(const char *domName, uint32_t domId) { return ACL_SUCCESS; }

/**
 * @ingroup AscendCL
 * @brief Add process to domain
 *
 * @param domName [IN]     domain name
 * @param domId [IN]       domain id
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halDomAddProc(const char *domName, uint32_t domId) { return ACL_SUCCESS; }

/**
 * @ingroup AscendCL
 * @brief Delete process from domain
 *
 * @param domName [IN]     domain name
 * @param domId [IN]       domain id
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halDomDelProc(const char *domName, uint32_t domId) { return ACL_SUCCESS; }

/**
 * @ingroup AscendCL
 * @brief Allocate managed memory
 *
 * @param ptr [OUT]        pointer to allocated memory
 * @param size [IN]        size of memory to allocate
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halUvmAllocManaged(void **const ptr, const uint64_t size) { 
  *ptr = nullptr;
  return ACL_SUCCESS; 
}

/**
 * @ingroup AscendCL
 * @brief Free managed memory
 *
 * @param ptr [IN]         pointer to memory to free
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halUvmFreeManaged(const void *const ptr) { return ACL_SUCCESS; }

/**
 * @ingroup AscendCL
 * @brief Advise memory management
 *
 * @param ptr [IN]         pointer to memory
 * @param size [IN]        size of memory
 * @param advice [IN]      advice type
 * @param location [IN]    memory location
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halUvmMemAdvise(const void *const ptr, uint64_t size, uint32_t advice,
                                            memManagedLocation location) { return ACL_SUCCESS; }

/**
 * @ingroup AscendCL
 * @brief Query memory information
 *
 * @param ptr [IN]         pointer to memory
 * @param info [OUT]       memory query information
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halUvmMemQuery(const void *const ptr, uvm_query_info *info) { return ACL_SUCCESS; }

/**
 * @ingroup AscendCL
 * @brief Prefetch memory
 *
 * @param ptr [IN]         pointer to memory
 * @param size [IN]        size of memory
 * @param srcLoc [IN]      source location
 * @param dstLoc [IN]      destination location
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halUvmPrefetch(const void *const ptr, uint64_t size, memManagedLocation srcLoc,
                                           memManagedLocation dstLoc) { return ACL_SUCCESS; }

/**
 * @ingroup AscendCL
 * @brief Asynchronously prefetch memory
 *
 * @param ptr [IN]         pointer to memory
 * @param size [IN]        size of memory
 * @param srcLoc [IN]      source location
 * @param dstLoc [IN]      destination location
 * @param stream [IN]      stream for asynchronous operation
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halUvmPrefetchAsync(void *const ptr, uint64_t size, memManagedLocation srcLoc,
                                                memManagedLocation dstLoc, void *stream) { return ACL_SUCCESS; }

/**
 * @ingroup AscendCL
 * @brief Check if prefetching is in progress
 *
 * @param ptr [IN]         pointer to memory
 * @param location [IN]    memory location
 * @param stream [IN]      stream for operation
 * @param isPrefetching [OUT]  prefetching status
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halUvmIsPrefetching(void *const ptr, memManagedLocation location, void *stream,
                                                bool *isPrefetching) { 
  *isPrefetching = false;
  return ACL_SUCCESS; 
}

/**
 * @ingroup AscendCL
 * @brief Wait for prefetch to finish
 *
 * @param ptr [IN]         pointer to memory
 * @param location [IN]    memory location
 * @param stream [IN]      stream for operation
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halUvmWaitPrefetchFinished(void *const ptr, memManagedLocation location, void *stream) { 
  return ACL_SUCCESS; 
}

/**
 * @ingroup AscendCL
 * @brief Copy memory
 *
 * @param dst [IN]         destination pointer
 * @param src [IN]         source pointer
 * @param size [IN]        size of memory to copy
 * @param srcLoc [IN]      source location
 * @param dstLoc [IN]      destination location
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halUvmMemcpy(const void *const dst, const void *const src, uint64_t size,
                                         memManagedLocation srcLoc, memManagedLocation dstLoc) { return ACL_SUCCESS; }

/**
 * @ingroup AscendCL
 * @brief Asynchronously copy memory
 *
 * @param dst [IN]         destination pointer
 * @param src [IN]         source pointer
 * @param size [IN]        size of memory to copy
 * @param srcLoc [IN]      source location
 * @param dstLoc [IN]      destination location
 * @param stream [IN]      stream for asynchronous operation
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halUvmMemcpyAsync(const void *const dst, const void *const src, uint64_t size,
                                              memManagedLocation srcLoc, memManagedLocation dstLoc, void *stream) { 
  return ACL_SUCCESS; 
}

/**
 * @ingroup AscendCL
 * @brief Wait for asynchronous memory copy to finish
 *
 * @param ptr [IN]         pointer to memory
 * @param dstLoc [IN]      destination location
 * @param stream [IN]      stream for operation
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halUvmWaitMemcpyAsyncFinished(void *const ptr, memManagedLocation dstLoc, void *stream) { 
  return ACL_SUCCESS; 
}

/**
 * @ingroup AscendCL
 * @brief Asynchronously free physical memory
 *
 * @param ptr [IN]         pointer to memory
 * @param size [IN]        size of memory
 * @param stream [IN]      stream for asynchronous operation
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halUvmFreePhyMemAsync(void *const ptr, uint64_t size, void *stream) { return ACL_SUCCESS; }

/**
 * @ingroup AscendCL
 * @brief Free physical memory
 *
 * @param ptr [IN]         pointer to memory
 * @param chipId [IN]      chip id
 * @param size [IN]        size of memory
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halUvmFreePhyMem(void *const ptr, uint32_t chipId, uint64_t size) { return ACL_SUCCESS; }

/**
 * @ingroup AscendCL
 * @brief Set memory content
 *
 * @param ptr [IN]         pointer to memory
 * @param value [IN]       value to set
 * @param size [IN]        size of memory
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halUvmMemset(void *ptr, uint32_t value, size_t size) { return ACL_SUCCESS; }

/**
 * @ingroup AscendCL
 * @brief Asynchronously set managed memory content
 *
 * @param ptr [IN]         pointer to memory
 * @param value [IN]       value to set
 * @param size [IN]        size of memory
 * @param stream [IN]      stream for asynchronous operation
 *
 * @retval ACL_SUCCESS The function is successfully executed.
 * @retval OtherValues Failure
 */
ACL_FUNC_VISIBILITY aclError halUvmMemsetManagedAsync(void *const ptr, uint64_t value, uint64_t size, void *stream) { 
  return ACL_SUCCESS; 
}