/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_CUDA_CONTEXT_H_
#define GPB_CUDA_CONTEXT_H_
// Only included by the CUDA sources (src/GPBoost/*.cu)
#ifdef USE_CUDA_GP
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <LightGBM/utils/log.h>

// The checks return false from the enclosing function; its caller then computes on the CPU
#define CUDA_CHECK(call)                                                                                            \
    {                                                                                                               \
        const cudaError_t cuda_check_status = (call);                                                               \
        if (cuda_check_status != cudaSuccess) {                                                                     \
            LightGBM::Log::REDebug("CUDA error at %s:%d: %s", __FILE__, __LINE__, cudaGetErrorString(cuda_check_status)); \
            return false;                                                                                           \
        }                                                                                                           \
    }

#define CUBLAS_CHECK(call)                                                                                          \
    {                                                                                                               \
        const cublasStatus_t cublas_check_status = (call);                                                          \
        if (cublas_check_status != CUBLAS_STATUS_SUCCESS) {                                                         \
            LightGBM::Log::REDebug("cuBLAS error %d at %s:%d", (int)cublas_check_status, __FILE__, __LINE__);       \
            return false;                                                                                           \
        }                                                                                                           \
    }

#define CUSPARSE_CHECK(call)                                                                                        \
    {                                                                                                               \
        const cusparseStatus_t cusparse_check_status = (call);                                                      \
        if (cusparse_check_status != CUSPARSE_STATUS_SUCCESS) {                                                     \
            LightGBM::Log::REDebug("cuSPARSE error at %s:%d: %s", __FILE__, __LINE__, cusparseGetErrorString(cusparse_check_status)); \
            return false;                                                                                           \
        }                                                                                                           \
    }

namespace GPBoost {

    /*!
    * \brief CUDA stream, cuBLAS and cuSPARSE handles, and device properties, created on first use and shared by all models
    *		of the process. The functions that use it hold its mutex while they use it, since the handles are bound to its
    *		stream. Device memory is taken from a stream-ordered pool of GPBoost, which keeps freed memory for later
    *		allocations instead of returning it to the driver at every synchronization, until ReleaseUnusedMemory() is called.
    *		The default pool of the device, which other libraries can use, is not changed.
    *		The object is never destroyed: at the exit of the process, the CUDA runtime can be unloaded before the
    *		destructors of static objects run, and the driver releases the resources anyway.
    */
    class GPUContext {
    public:
        static GPUContext& Get() {
            static GPUContext* context = new GPUContext();
            return *context;
        }

        bool Available() const {
            return available_;
        }

        cudaStream_t Stream() const {
            return stream_;
        }

        cublasHandle_t Cublas() const {
            return cublas_;
        }

        cusparseHandle_t Cusparse() const {
            return cusparse_;
        }

        cudaMemPool_t Pool() const {
            return pool_;
        }

        /*!
        * \brief Returns the memory of the pool that no allocation uses to the driver, e.g., after a model has been deleted, so that
        *		other libraries can use it. Must be called while the mutex is held
        */
        void ReleaseUnusedMemory() {
            // memory that is freed on the stream is unused only when the stream has reached the free
            if (cudaStreamSynchronize(stream_) == cudaSuccess) {
                cudaMemPoolTrimTo(pool_, 0);
            }
            // clears the error of a failed call, which would otherwise be reported by the next check
            cudaGetLastError();
        }

        int MaxThreadsPerBlock() const {
            return max_threads_per_block_;
        }

        size_t SharedMemPerBlock() const {
            return shared_mem_per_block_;
        }

        /*! \brief Ratio of the single-precision to the double-precision throughput of the device */
        int SingleToDoublePrecisionPerfRatio() const {
            return single_to_double_precision_perf_ratio_;
        }

        std::mutex& Mutex() {
            return mutex_;
        }

        GPUContext(const GPUContext&) = delete;
        GPUContext& operator=(const GPUContext&) = delete;

    private:
        GPUContext() {
            int device_count = 0;
            if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
                return;
            }
            int device = 0;
            cudaDeviceProp properties;
            if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&properties, device) != cudaSuccess) {
                return;
            }
            max_threads_per_block_ = properties.maxThreadsPerBlock;
            shared_mem_per_block_ = properties.sharedMemPerBlock;
            if (cudaDeviceGetAttribute(&single_to_double_precision_perf_ratio_, cudaDevAttrSingleToDoublePrecisionPerfRatio,
                device) != cudaSuccess) {
                return;
            }
            if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
                return;
            }
            cudaMemPoolProps pool_properties = {};
            pool_properties.allocType = cudaMemAllocationTypePinned;
            pool_properties.handleTypes = cudaMemHandleTypeNone;
            pool_properties.location.type = cudaMemLocationTypeDevice;
            pool_properties.location.id = device;
            if (cudaMemPoolCreate(&pool_, &pool_properties) != cudaSuccess) {
                return;
            }
            // the conjugate gradient algorithms allocate their work space again in every solve
            uint64_t release_threshold = std::numeric_limits<uint64_t>::max();
            if (cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &release_threshold) != cudaSuccess) {
                return;
            }
            if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS || cublasSetStream(cublas_, stream_) != CUBLAS_STATUS_SUCCESS) {
                return;
            }
            if (cusparseCreate(&cusparse_) != CUSPARSE_STATUS_SUCCESS || cusparseSetStream(cusparse_, stream_) != CUSPARSE_STATUS_SUCCESS) {
                return;
            }
            available_ = true;
        }

        bool available_ = false;
        cudaStream_t stream_ = nullptr;
        cublasHandle_t cublas_ = nullptr;
        cusparseHandle_t cusparse_ = nullptr;
        cudaMemPool_t pool_ = nullptr;
        int max_threads_per_block_ = 0;
        size_t shared_mem_per_block_ = 0;
        int single_to_double_precision_perf_ratio_ = 1;
        std::mutex mutex_;
    };

    /*!
    * \brief Allocates 'bytes' bytes on 'stream' from the pool of the GPU context; false if this fails. With the environment
    *       variable GPBOOST_TEST_GPU_FALLBACK=1, every allocation fails, so that tests can check the computations on the CPU
    *       that replace failed computations on the GPU
    */
    inline bool AllocateFromPool(void** ptr,
        size_t bytes,
        cudaStream_t stream) {
        const char* test_fallback = std::getenv("GPBOOST_TEST_GPU_FALLBACK");
        if ((test_fallback != nullptr && std::strcmp(test_fallback, "1") == 0) ||
            cudaMallocFromPoolAsync(ptr, bytes, GPUContext::Get().Pool(), stream) != cudaSuccess) {
            *ptr = nullptr;
            // clears the error, which would otherwise be reported by the next check after a kernel launch
            cudaGetLastError();
            return false;
        }
        return true;
    }

    /*! \brief Device memory from the pool of the context, returned to the pool when it is reallocated or at the end of the scope */
    class DeviceBuffer {
    public:
        explicit DeviceBuffer(cudaStream_t stream) : stream_(stream) {
        }

        ~DeviceBuffer() {
            Free();
        }

        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;

        /*! \brief Allocates 'bytes' bytes (at least one, so that an empty buffer has a valid address); false if this fails */
        bool Allocate(size_t bytes) {
            Free();
            return AllocateFromPool(&ptr_, bytes > 0 ? bytes : 1, stream_);
        }

        void Free() {
            if (ptr_ != nullptr) {
                cudaFreeAsync(ptr_, stream_);
                ptr_ = nullptr;
            }
        }

        template <typename T>
        T* Get() const {
            return static_cast<T*>(ptr_);
        }

    private:
        void* ptr_ = nullptr;
        cudaStream_t stream_;
    };

}  // namespace GPBoost

#endif  // USE_CUDA_GP
#endif  // GPB_CUDA_CONTEXT_H_
