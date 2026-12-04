/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifdef USE_CUDA_GP
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <limits>
#include <math.h>
#include <memory>
#include <mutex>
#include <vector>
#include <GPBoost/GP_utils.h>
#include <GPBoost/cuda_context.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <device_launch_parameters.h>
#include <LightGBM/utils/log.h>
using LightGBM::Log;

// Define infinity
#ifndef CUDART_INF
#define CUDART_INF __longlong_as_double(0x7ff0000000000000ULL)
#endif

// Maximum neighbor size per data point
#define MAX_K 64

namespace GPBoost {

    bool gpu_context_available() {
        return GPUContext::Get().Available();
    }

    /*! \brief Descriptors of a sparse-sparse product, destroyed at the end of the scope */
    struct SpGEMMDescriptors {
        cusparseSpMatDescr_t A = nullptr;
        cusparseSpMatDescr_t B = nullptr;
        cusparseSpMatDescr_t C = nullptr;
        cusparseSpGEMMDescr_t spgemm = nullptr;

        ~SpGEMMDescriptors() {
            if (spgemm != nullptr) {
                cusparseSpGEMM_destroyDescr(spgemm);
            }
            if (C != nullptr) {
                cusparseDestroySpMat(C);
            }
            if (B != nullptr) {
                cusparseDestroySpMat(B);
            }
            if (A != nullptr) {
                cusparseDestroySpMat(A);
            }
        }
    };


    __device__ double Matern_GPU_case(double var, double range_dist, int shape) {
        switch (shape) {
        case 5:  return var * exp(-range_dist);
        case 15: return var * (1. + range_dist) * exp(-range_dist);
        case 25: return var * (1. + range_dist + range_dist * range_dist / 3.) * exp(-range_dist);
        default: return 0.0;
        }
    }


    // Device function: compute distance
    __device__ __forceinline__ double distances_funct_device(
        double corr_diag_i,            // index i
        double corr_diag_j,    // indices j
        int num_ip,                      // number of inducing points
        int dim_coords,             // coordinate dimension
        const double* __restrict__ col_i,      // precomputed
        const double* __restrict__ col_j,      // precomputed
        const double* __restrict__ coord_i_ptr,      // precomputed
        const double* __restrict__ coord_j_ptr,      // precomputed
        const double var,
        const int shape,
        const double range,
        double EPSILON_NUMBERS
    ) {
        // Step 1: dot product
        double dot = 0.0;
        for (int d = 0; d < num_ip; d++) {
            dot = fma(col_j[d], col_i[d], dot);
        }
        // Step 2: Euclidean distance
        double sum = 0.0;
        for (int d = 0; d < dim_coords; d++) {
            double diff = coord_j_ptr[d] - coord_i_ptr[d];
            sum = fma(diff, diff, sum);
        }
        double range_dist = range * sqrt(sum);
        double cov = Matern_GPU_case(var, range_dist, shape);
        double num = cov - dot;
        return  corr_diag_i * corr_diag_j / (num * num);
    }


    // Brute-force kNN kernel -----------------
    __global__ void knn_bruteforce_kernel(
        int n, int d, int k,
        const double* coords,              // [n * d], row-major
        const double* corr_diag,           // [n]
        const double* chol_ip_cross_cov,   // [num_ip * n]
        const double* __restrict__ pars,      // precomputed
        int num_ip,
        const int shape,
        const double range,
        double EPSILON_NUMBERS,
        int dist_funct,
        int* knn_idx,   // [n * k], output
        int start_at,
        int end_at,
        int start_dim
    ) {

        if (k > MAX_K) return;

        int i = blockIdx.x + start_at;   // one block per query point
        if (i >= n) return;

        int tid = threadIdx.x;

        extern __shared__ double shmem[];
        double* dist_buf = shmem;          // [blockDim.x * k]
        int* idx_buf = (int*)&dist_buf[blockDim.x * k];
        // local top-k buffers
        double local_dist[MAX_K];
        int local_idx[MAX_K];
        for (int kk = 0; kk < k; kk++) {
            local_dist[kk] = CUDART_INF;
            local_idx[kk] = -1;
        }
        const double* __restrict__ col_i = chol_ip_cross_cov + (size_t)i * num_ip;
        const double* __restrict__ coord_i_ptr = coords + i * d;
        double corr_diag_i;
        if (dist_funct != 3) {
            corr_diag_i = corr_diag[i];
        }
        // each thread checks candidates j < i
        int end_at_i = min(i, end_at);
        for (int j = tid; j < end_at_i; j += blockDim.x) {
            const double* __restrict__ col_j = chol_ip_cross_cov + (size_t)j * num_ip;
            const double* __restrict__ coord_j_ptr = coords + j * d;
            double sum = 0.0;
            for (int dd = start_dim; dd < d; dd++) {
                double diff = coord_j_ptr[dd] - coord_i_ptr[dd];
                sum = fma(diff, diff, sum);
            }
            double inv_r = rsqrt(sum);
            double range_dist = 0.;
            double var;
            if (dist_funct != 3) {
                var = pars[0];
            }
            double dot = 0.0;
            for (int dd = 0; dd < num_ip; dd++) {
                dot = fma(col_j[dd], col_i[dd], dot);
            }
            if (dist_funct == 1) {
                range_dist = range / inv_r;
            }
            else if (dist_funct == 2) {
                double dt = fabs(coord_i_ptr[0] - coord_j_ptr[0]);
                double d_aux_time_log = (dt < EPSILON_NUMBERS) ? 0. : log(pars[1] * exp(log(dt) * 2 * pars[3]) + 1.);
                range_dist = pars[2] / (exp(d_aux_time_log * pars[5] * 0.5) * inv_r);
                var = pars[0] / (exp(d_aux_time_log * (pars[6] + pars[5] * (d - 1) * 0.5)));
            }
            double dij;
            if (dist_funct == 3) {
                dij = sum;
            }
            else {
                double cov = Matern_GPU_case(var, range_dist, shape);

                double num = cov - dot;
                dij = corr_diag_i * corr_diag[j] / (num * num);
            }
            // insert into local top-k
            int worst = 0;
            for (int kk = 1; kk < k; kk++) {
                if (local_dist[kk] > local_dist[worst]) worst = kk;
            }
            if (dij < local_dist[worst]) {
                local_dist[worst] = dij;
                local_idx[worst] = j;
            }
        }
        // write local results to shared memory
        for (int kk = 0; kk < k; kk++) {
            dist_buf[tid * k + kk] = local_dist[kk];
            idx_buf[tid * k + kk] = local_idx[kk];
        }
        __syncthreads();

        // block reduction: keep only best k
        if (tid == 0) {
            double final_dist[MAX_K];
            int final_idx[MAX_K];
            for (int kk = 0; kk < k; kk++) {
                final_dist[kk] = CUDART_INF;
                final_idx[kk] = -1;
            }

            int total = blockDim.x * k;
            for (int t = 0; t < total; t++) {
                double dval = dist_buf[t];
                int jval = idx_buf[t];
                if (jval < 0) continue;

                int worst = 0;
                for (int kk = 1; kk < k; kk++) {
                    if (final_dist[kk] > final_dist[worst]) worst = kk;
                }
                if (dval < final_dist[worst]) {
                    final_dist[worst] = dval;
                    final_idx[worst] = jval;
                }
            }

            // insertion sort: sort results ascending (closest first)
            for (int a = 1; a < k; a++) {
                double key_dist = final_dist[a];
                int key_idx = final_idx[a];
                int b = a - 1;
                while (b >= 0 && final_dist[b] > key_dist) {
                    final_dist[b + 1] = final_dist[b];
                    final_idx[b + 1] = final_idx[b];
                    b--;
                }
                final_dist[b + 1] = key_dist;
                final_idx[b + 1] = key_idx;
            }

            // write out
            for (int kk = 0; kk < k; kk++) {
                knn_idx[(size_t)(i - start_at) * k + kk] = final_idx[kk];
            }
        }
    }

    bool find_nearest_neighbors_bruteforce_GPU(
        const den_mat_t& coords,
        int num_data,
        int num_neighbors,
        const vec_t& pars,
        int start_at,
        int brute_force_threshold,
        int end_at,
        int dim_coords,
        const vec_t& corr_diag,
        const den_mat_t& chol_ip_cross_cov,
        const int shape,
        const double range,
        double EPSILON_NUMBERS,
        int dist_funct,
        std::vector<std::vector<int>>& neighbors,
        int start_dim
    ) {
        GPUContext& context = GPUContext::Get();
        if (!context.Available() || num_neighbors > MAX_K) {
            return false;
        }
        // one block per query point; the points before 'brute_force_threshold' are searched on the CPU, which covers all
        //	points for small data
        const int num_queries = num_data - brute_force_threshold;
        if (num_queries <= 0) {
            return true;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        const size_t num_neighbor_entries = (size_t)num_queries * num_neighbors;
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> coords_row = coords;
        DeviceBuffer d_coords(stream), d_corr_diag(stream), d_chol_ip_cross_cov(stream), d_pars(stream), d_neighbors(stream);
        if (!d_coords.Allocate(coords_row.size() * sizeof(double)) || !d_neighbors.Allocate(num_neighbor_entries * sizeof(int))) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_coords.Get<double>(), coords_row.data(), coords_row.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
        if (dist_funct != 3) {
            if (!d_corr_diag.Allocate(corr_diag.size() * sizeof(double)) || !d_pars.Allocate(pars.size() * sizeof(double)) ||
                !d_chol_ip_cross_cov.Allocate(chol_ip_cross_cov.size() * sizeof(double))) {
                return false;
            }
            CUDA_CHECK(cudaMemcpyAsync(d_corr_diag.Get<double>(), corr_diag.data(), corr_diag.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pars.Get<double>(), pars.data(), pars.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_chol_ip_cross_cov.Get<double>(), chol_ip_cross_cov.data(), chol_ip_cross_cov.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
        }
        // largest multiple of the warp size for which the buffers of the block reduction fit into shared memory
        int threads = (context.MaxThreadsPerBlock() / 32) * 32;
        if (threads < 32) {
            threads = 32;
        }
        const size_t shared_mem_per_thread = (size_t)num_neighbors * (sizeof(double) + sizeof(int));
        while (threads > 32 && threads * shared_mem_per_thread > context.SharedMemPerBlock()) {
            threads /= 2;
        }
        const size_t shmem_size = threads * shared_mem_per_thread;
        Log::REDebug("Brute-force neighbor search on the GPU: %d blocks of %d threads, %d bytes of shared memory per block",
            num_queries, threads, (int)shmem_size);
        knn_bruteforce_kernel << <num_queries, threads, shmem_size, stream >> > (
            num_data, dim_coords, num_neighbors,
            d_coords.Get<double>(), d_corr_diag.Get<double>(), d_chol_ip_cross_cov.Get<double>(), d_pars.Get<double>(),
            (int)chol_ip_cross_cov.rows(), shape,
            range, EPSILON_NUMBERS, dist_funct,
            d_neighbors.Get<int>(), brute_force_threshold, end_at, start_dim
            );
        CUDA_CHECK(cudaGetLastError());
        std::vector<int> h_neighbors(num_neighbor_entries);
        CUDA_CHECK(cudaMemcpyAsync(h_neighbors.data(), d_neighbors.Get<int>(), num_neighbor_entries * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
#pragma omp parallel for schedule(static)
        for (int i = brute_force_threshold; i < num_data; i++) {
            for (int j = 0; j < num_neighbors; j++) {
                neighbors[i - start_at][j] = h_neighbors[(size_t)(i - brute_force_threshold) * num_neighbors + j];
            }
        }
        return true;
    }


    __device__ void SortVectorsDecreasing_GPU(double* a, int* b, int n) {
        int j, k, l;
        double v;
        for (j = 1; j <= n - 1; j++) {
            k = j;
            while (k > 0 && a[k] < a[k - 1]) {  // decreasing order!
                v = a[k];
                l = b[k];
                a[k] = a[k - 1];
                b[k] = b[k - 1];
                a[k - 1] = v;
                b[k - 1] = l;
                k--;
            }
        }
    }

    __device__ void find_nearest_neighbors_fast_internal_GPU(
        const int i,
        const int num_data,
        const int num_neighbors,
        const int end_search_at,
        const int dim_coords,
        const double* coords,          // [num_data * dim_coords], row-major
        const int* sort_sum,           // [num_data]
        const int* sort_inv_sum,       // [num_data]
        const double* coords_sum,      // [num_data]
        int* neighbors_i,              // [num_neighbors], output
        double* nn_square_dist         // [num_neighbors], output
    ) {

        bool down = true;
        bool up = true;
        int up_i = sort_inv_sum[i];
        int down_i = sort_inv_sum[i];

        double smd, sed;
        while (up || down) {
            if (down_i == 0) { down = false; }
            if (up_i == (num_data - 1)) { up = false; }

            if (down) {
                down_i--;
                int cand = sort_sum[down_i];
                if (cand < i && cand <= end_search_at) {
                    smd = (coords_sum[cand] - coords_sum[i]) * (coords_sum[cand] - coords_sum[i]);
                    if (smd > dim_coords * nn_square_dist[num_neighbors - 1]) {
                        down = false;
                    }
                    else {
                        // squared Euclidean distance
                        sed = 0.0;
                        for (int d = 0; d < dim_coords; d++) {
                            double diff = coords[cand * dim_coords + d] - coords[i * dim_coords + d];
                            sed += diff * diff;
                        }
                        if (sed < nn_square_dist[num_neighbors - 1]) {
                            nn_square_dist[num_neighbors - 1] = sed;
                            neighbors_i[num_neighbors - 1] = cand;
                            SortVectorsDecreasing_GPU(nn_square_dist, neighbors_i, num_neighbors);
                        }
                    }
                }
            }
            if (up) {
                up_i++;
                int cand = sort_sum[up_i];
                if (cand < i && cand <= end_search_at) {
                    smd = (coords_sum[cand] - coords_sum[i]) * (coords_sum[cand] - coords_sum[i]);
                    if (smd > dim_coords * nn_square_dist[num_neighbors - 1]) {
                        up = false;
                    }
                    else {
                        // squared Euclidean distance
                        sed = 0.0;
                        for (int d = 0; d < dim_coords; d++) {
                            double diff = coords[cand * dim_coords + d] - coords[i * dim_coords + d];
                            sed += diff * diff;
                        }
                        if (sed < nn_square_dist[num_neighbors - 1]) {
                            nn_square_dist[num_neighbors - 1] = sed;
                            neighbors_i[num_neighbors - 1] = cand;
                            SortVectorsDecreasing_GPU(nn_square_dist, neighbors_i, num_neighbors);
                        }
                    }
                }
            }
        }
    }

    // Kernel
    __global__ void find_neighbors_kernel(
        int first_i,
        int num_data,
        int num_neighbors,
        int num_close_neighbors,
        int start_at,
        int end_search_at,
        int dim_coords,
        const double* coords,         // [num_data * dim_coords]
        const int* sort_sum,          // [num_data]
        const int* sort_inv_sum,      // [num_data]
        const double* coords_sum,     // [num_data]
        int* neighbors,               // [(num_data - first_i) * num_neighbors]
        double* dist_obs_neighbors,   // same shape (optional)
        bool save_distances,
        bool check_has_duplicates,
        int* has_duplicates_flag     // global flag (0 or 1)
    ) {
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        int i = first_i + tid;
        if (i >= num_data) return;
        // output pointers for this thread
        int* neighbors_i = &neighbors[(size_t)(i - first_i) * num_neighbors];
        double* dist_i = nullptr;
        if (save_distances) {
            dist_i = &dist_obs_neighbors[(size_t)(i - first_i) * num_neighbors];
        }
        double nn_square_dist[MAX_K];

        // sanity checks
        if (num_neighbors > MAX_K) {
            // out-of-bounds risk, just bail
            return;
        }
        // initialize nearest
        for (int j = 0; j < num_neighbors; j++) {
            nn_square_dist[j] = CUDART_INF;
            neighbors_i[j] = -1;
        }
        find_nearest_neighbors_fast_internal_GPU(
            i, num_data, num_neighbors, end_search_at,
            dim_coords, coords, sort_sum, sort_inv_sum, coords_sum,
            neighbors_i, nn_square_dist
        );
        // --- distances & duplicates ---
        if (save_distances || (check_has_duplicates && (*has_duplicates_flag == 0))) {
            for (int j = 0; j < num_neighbors; j++) {
                double dij = sqrt(nn_square_dist[j]);
                if (save_distances) dist_i[j] = dij;
                if (check_has_duplicates && (*has_duplicates_flag == 0) && dij < 1e-12) {
                    atomicExch(has_duplicates_flag, 1);
                }
            }
        }
    }

    bool find_nearest_neighbors_Vecchia_fast_GPU(
        const den_mat_t& coords,
        int num_data,
        int num_neighbors,
        int num_close_neighbors,
        int start_at,
        int end_search_at,
        int dim_coords,
        const std::vector<int>& sort_sum,
        const std::vector<int>& sort_inv_sum,
        const std::vector<double>& coords_sum,
        std::vector<std::vector<int>>& neighbors,
        std::vector<den_mat_t>& dist_obs_neighbors,
        bool save_distances,
        bool& has_duplicates,
        bool check_has_duplicates
    ) {
        GPUContext& context = GPUContext::Get();
        if (!context.Available()) {
            return false;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        int first_i = (start_at <= num_neighbors) ? (num_neighbors + 1) : start_at;
        // one thread per query point
        const int num_queries = num_data - first_i;
        const size_t num_neighbor_entries = (size_t)num_queries * num_neighbors;
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> coords_row = coords;
        DeviceBuffer d_coords(stream), d_sort_sum(stream), d_sort_inv_sum(stream), d_coords_sum(stream), d_neighbors(stream),
            d_dist_obs_neighbors(stream), d_has_duplicates(stream);
        if (!d_coords.Allocate(coords_row.size() * sizeof(double)) || !d_sort_sum.Allocate(num_data * sizeof(int)) ||
            !d_sort_inv_sum.Allocate(num_data * sizeof(int)) || !d_coords_sum.Allocate(num_data * sizeof(double)) ||
            !d_neighbors.Allocate(num_neighbor_entries * sizeof(int)) || !d_has_duplicates.Allocate(sizeof(int))) {
            return false;
        }
        if (save_distances && !d_dist_obs_neighbors.Allocate(num_neighbor_entries * sizeof(double))) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_coords.Get<double>(), coords_row.data(), (size_t)num_data * dim_coords * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sort_sum.Get<int>(), sort_sum.data(), num_data * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sort_inv_sum.Get<int>(), sort_inv_sum.data(), num_data * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_coords_sum.Get<double>(), coords_sum.data(), num_data * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_has_duplicates.Get<int>(), 0, sizeof(int), stream));
        const int threads = 256;
        const int blocks = (num_queries + threads - 1) / threads;
        Log::REDebug("Neighbor search on the GPU: %d blocks of %d threads for %d points", blocks, threads, num_queries);
        find_neighbors_kernel << <blocks, threads, 0, stream >> > (
            first_i,
            num_data,
            num_neighbors,
            num_close_neighbors,
            start_at,
            end_search_at,
            dim_coords,
            d_coords.Get<double>(),
            d_sort_sum.Get<int>(),
            d_sort_inv_sum.Get<int>(),
            d_coords_sum.Get<double>(),
            d_neighbors.Get<int>(),
            d_dist_obs_neighbors.Get<double>(),
            save_distances,
            check_has_duplicates,
            d_has_duplicates.Get<int>()
            );
        CUDA_CHECK(cudaGetLastError());
        std::vector<int> h_neighbors(num_neighbor_entries);
        CUDA_CHECK(cudaMemcpyAsync(h_neighbors.data(), d_neighbors.Get<int>(), num_neighbor_entries * sizeof(int), cudaMemcpyDeviceToHost, stream));
        std::vector<double> h_dist;
        if (save_distances) {
            h_dist.resize(num_neighbor_entries);
            CUDA_CHECK(cudaMemcpyAsync(h_dist.data(), d_dist_obs_neighbors.Get<double>(), num_neighbor_entries * sizeof(double), cudaMemcpyDeviceToHost, stream));
        }
        int h_has_duplicates = 0;
        if (check_has_duplicates) {
            CUDA_CHECK(cudaMemcpyAsync(&h_has_duplicates, d_has_duplicates.Get<int>(), sizeof(int), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (check_has_duplicates) {
            has_duplicates = (h_has_duplicates == 1);
        }
        for (int i = first_i; i < num_data; i++) {
            const size_t offset = (size_t)(i - first_i) * num_neighbors;
            for (int j = 0; j < num_neighbors; j++) {
                neighbors[i - start_at][j] = h_neighbors[offset + j];
            }
            if (save_distances) {
                dist_obs_neighbors[i - start_at].resize(num_neighbors, 1);
                for (int j = 0; j < num_neighbors; j++) {
                    dist_obs_neighbors[i - start_at](j, 0) = h_dist[offset + j];
                }
            }
        }
        return true;
    }


    bool try_matmul_gpu(const den_mat_t& A, bool transpose_A, const den_mat_t& B, den_mat_t& C) {
        GPUContext& context = GPUContext::Get();
        // op(A) = A or A^T is M x K
        const int M = (int)(transpose_A ? A.cols() : A.rows());
        const int K = (int)(transpose_A ? A.rows() : A.cols());
        const int N = (int)B.cols();
        if (!context.Available() || K != B.rows()) {
            return false;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        const size_t size_A = (size_t)M * K * sizeof(double);
        const size_t size_B = (size_t)K * N * sizeof(double);
        const size_t size_C = (size_t)M * N * sizeof(double);
        DeviceBuffer d_A(stream), d_B(stream), d_C(stream);
        if (!d_A.Allocate(size_A) || !d_B.Allocate(size_B) || !d_C.Allocate(size_C)) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_A.Get<double>(), A.data(), size_A, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_B.Get<double>(), B.data(), size_B, cudaMemcpyHostToDevice, stream));
        const double alpha = 1.0;
        const double beta = 0.0;
        // column-major: C (M x N) = op(A) (M x K) * B (K x N); the leading dimension of A is its number of rows
        const cublasOperation_t op_A = transpose_A ? CUBLAS_OP_T : CUBLAS_OP_N;
        CUBLAS_CHECK(cublasDgemm(context.Cublas(), op_A, CUBLAS_OP_N, M, N, K,
            &alpha, d_A.Get<double>(), (int)A.rows(), d_B.Get<double>(), K, &beta, d_C.Get<double>(), M));
        C.resize(M, N);
        CUDA_CHECK(cudaMemcpyAsync(C.data(), d_C.Get<double>(), size_C, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    namespace {

        /*! \brief Y = diag(d) X for an n x k column-major matrix X (Y = X is allowed) */
        __global__ void ScaleRowsColumnMajor(int64_t n,
            int64_t size,
            const double* d,
            const double* X,
            double* Y) {
            const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < size) {
                Y[idx] = d[idx % n] * X[idx];
            }
        }

        /*! \brief Copy on the GPU of a matrix with a version from NewMatrixVersion() */
        struct KeptMatrix {
            KeptMatrix(int64_t version_, cudaStream_t stream) : version(version_), data(stream) {
            }
            int64_t version;
            DeviceBuffer data;
            uint64_t last_use = 0;
        };

        // Matrices kept on the GPU for later products (e.g., the cross-covariances of FITC and of its preconditioner); the
        //	one that was used least recently is released when another one is added. The vector is used with the mutex of the
        //	GPU context held, and it is never destroyed, since releasing a matrix at the exit of the process could come after
        //	its destruction
        constexpr size_t kMaxKeptMatrices = 2;
        std::vector<std::unique_ptr<KeptMatrix>>& KeptMatrices() {
            static std::vector<std::unique_ptr<KeptMatrix>>* kept = new std::vector<std::unique_ptr<KeptMatrix>>();
            return *kept;
        }
        uint64_t num_uses_kept_matrices = 0;
        // false as long as no matrix has been kept, so that releasing one does not start the GPU context
        std::atomic<bool> any_kept_matrix(false);

        /*!
        * \brief The copy of A on the GPU: the kept copy with version 'A_version', uploaded first if it is not there, or, for
        *       A_version < 0, a copy in 'temporary'. nullptr if the memory cannot be allocated
        */
        const double* DeviceCopy(const den_mat_t& A,
            int64_t A_version,
            DeviceBuffer& temporary,
            cudaStream_t stream) {
            const size_t bytes = sizeof(double) * (size_t)A.rows() * (size_t)A.cols();
            if (A_version < 0) {
                if (!temporary.Allocate(bytes) ||
                    cudaMemcpyAsync(temporary.Get<double>(), A.data(), bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    return nullptr;
                }
                return temporary.Get<double>();
            }
            std::vector<std::unique_ptr<KeptMatrix>>& kept = KeptMatrices();
            for (const std::unique_ptr<KeptMatrix>& matrix : kept) {
                if (matrix->version == A_version) {
                    matrix->last_use = ++num_uses_kept_matrices;
                    return matrix->data.Get<double>();
                }
            }
            if (kept.size() == kMaxKeptMatrices) {
                auto least_recent = std::min_element(kept.begin(), kept.end(),
                    [](const std::unique_ptr<KeptMatrix>& a, const std::unique_ptr<KeptMatrix>& b) { return a->last_use < b->last_use; });
                kept.erase(least_recent);
            }
            std::unique_ptr<KeptMatrix> matrix(new KeptMatrix(A_version, stream));
            if (!matrix->data.Allocate(bytes) ||
                cudaMemcpyAsync(matrix->data.Get<double>(), A.data(), bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return nullptr;
            }
            matrix->last_use = ++num_uses_kept_matrices;
            kept.push_back(std::move(matrix));
            any_kept_matrix = true;
            return kept.back()->data.Get<double>();
        }

    }  // namespace

    void ReleaseMatrixOnGPU(int64_t version) {
        if (version < 0 || !any_kept_matrix) {
            return;
        }
        GPUContext& context = GPUContext::Get();
        std::lock_guard<std::mutex> lock(context.Mutex());
        std::vector<std::unique_ptr<KeptMatrix>>& kept = KeptMatrices();
        kept.erase(std::remove_if(kept.begin(), kept.end(),
            [version](const std::unique_ptr<KeptMatrix>& matrix) { return matrix->version == version; }), kept.end());
    }

    bool try_matmul_AtDB_gpu(const den_mat_t& A,
        int64_t A_version,
        const vec_t* d,
        const den_mat_t* B,
        den_mat_t& C) {
        GPUContext& context = GPUContext::Get();
        const den_mat_t& B_mat = (B == nullptr) ? A : *B;
        if (!context.Available() || A.rows() != B_mat.rows()) {
            return false;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        const int n = (int)A.rows();
        const int k = (int)A.cols();
        const int l = (int)B_mat.cols();
        DeviceBuffer A_temporary(stream), B_copy(stream), d_copy(stream), d_C(stream);
        const double* d_A = DeviceCopy(A, A_version, A_temporary, stream);
        if (d_A == nullptr) {
            return false;
        }
        // diag(d) B is formed on the GPU from the copy of B, or of A if B = A
        const double* d_B = d_A;
        if (B != nullptr || d != nullptr) {
            const int64_t size_B = (int64_t)n * l;
            if (!B_copy.Allocate(sizeof(double) * size_B)) {
                return false;
            }
            if (B != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(B_copy.Get<double>(), B->data(), sizeof(double) * size_B, cudaMemcpyHostToDevice, stream));
            }
            else {
                CUDA_CHECK(cudaMemcpyAsync(B_copy.Get<double>(), d_A, sizeof(double) * size_B, cudaMemcpyDeviceToDevice, stream));
            }
            if (d != nullptr) {
                if (!d_copy.Allocate(sizeof(double) * n)) {
                    return false;
                }
                CUDA_CHECK(cudaMemcpyAsync(d_copy.Get<double>(), d->data(), sizeof(double) * n, cudaMemcpyHostToDevice, stream));
                const int threads = 256;
                ScaleRowsColumnMajor<<<(unsigned int)((size_B + threads - 1) / threads), threads, 0, stream>>>(n, size_B,
                    d_copy.Get<double>(), B_copy.Get<double>(), B_copy.Get<double>());
                CUDA_CHECK(cudaGetLastError());
            }
            d_B = B_copy.Get<double>();
        }
        if (!d_C.Allocate(sizeof(double) * k * l)) {
            return false;
        }
        const double alpha = 1.0;
        const double beta = 0.0;
        // column-major: C (k x l) = A^T (k x n) * diag(d) B (n x l)
        CUBLAS_CHECK(cublasDgemm(context.Cublas(), CUBLAS_OP_T, CUBLAS_OP_N, k, l, n, &alpha, d_A, n, d_B, n, &beta, d_C.Get<double>(), k));
        C.resize(k, l);
        CUDA_CHECK(cudaMemcpyAsync(C.data(), d_C.Get<double>(), sizeof(double) * k * l, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    namespace {

        /*! \brief Copy on the GPU of a compressed row-major sparse matrix */
        struct DeviceCsr {
            explicit DeviceCsr(cudaStream_t stream) : row_ptr(stream), col_idx(stream), values(stream) {
            }

            bool Upload(const sp_mat_rm_t& M, cudaStream_t stream) {
                num_rows = (int)M.rows();
                num_cols = (int)M.cols();
                nnz = (int)M.nonZeros();
                if (!row_ptr.Allocate(sizeof(int) * (num_rows + 1)) || !col_idx.Allocate(sizeof(int) * nnz) ||
                    !values.Allocate(sizeof(double) * nnz)) {
                    return false;
                }
                CUDA_CHECK(cudaMemcpyAsync(row_ptr.Get<int>(), M.outerIndexPtr(), sizeof(int) * (num_rows + 1), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(col_idx.Get<int>(), M.innerIndexPtr(), sizeof(int) * nnz, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(values.Get<double>(), M.valuePtr(), sizeof(double) * nnz, cudaMemcpyHostToDevice, stream));
                return true;
            }

            int num_rows = 0;
            int num_cols = 0;
            int nnz = 0;
            DeviceBuffer row_ptr;
            DeviceBuffer col_idx;
            DeviceBuffer values;
        };

        /*!
        * \brief Y = A X for a CSR matrix A and column-major matrices X and Y with 'num_cols' columns and A.num_cols and A.num_rows
        *       rows. Every entry of Y is summed in the order of the entries of its row of A and without fused multiply-adds, as by
        *       Eigen for a row-major sparse matrix times a vector, which gives the same results as on the CPU in every run
        */
        __global__ void CsrTimesDense(int num_rows,
            int num_cols,
            int num_rows_X,
            const int* row_ptr,
            const int* col_idx,
            const double* values,
            const double* X,
            double* Y) {
            const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= (int64_t)num_rows * num_cols) {
                return;
            }
            const int row = (int)(idx % num_rows);
            const double* x = X + (idx / num_rows) * num_rows_X;
            double sum = 0.;
            for (int p = row_ptr[row]; p < row_ptr[row + 1]; ++p) {
                sum = __dadd_rn(sum, __dmul_rn(values[p], x[col_idx[p]]));
            }
            Y[idx] = sum;
        }

        bool MultiplySparseDense(const DeviceCsr& A,
            const double* X,
            double* Y,
            int num_cols,
            cudaStream_t stream) {
            const int64_t size = (int64_t)A.num_rows * num_cols;
            const int threads = 256;
            CsrTimesDense<<<(unsigned int)((size + threads - 1) / threads), threads, 0, stream>>>(A.num_rows, num_cols, A.num_cols,
                A.row_ptr.Get<int>(), A.col_idx.Get<int>(), A.values.Get<double>(), X, Y);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }

    }  // namespace

    bool try_vecchia_cross_cov_products_gpu(const sp_mat_rm_t& B,
        const vec_t& D_inv_diag,
        const sp_mat_rm_t& Bt_D_inv,
        const den_mat_t& cross_cov,
        int64_t cross_cov_version,
        den_mat_t& D_inv_B_cross_cov,
        den_mat_t& Bt_D_inv_B_cross_cov,
        den_mat_t& gram) {
        GPUContext& context = GPUContext::Get();
        const int n = (int)cross_cov.rows();
        const int k = (int)cross_cov.cols();
        // cuSPARSE reads the arrays of compressed matrices
        if (!context.Available() || !B.isCompressed() || !Bt_D_inv.isCompressed() || B.rows() != n || B.cols() != n ||
            Bt_D_inv.rows() != n || Bt_D_inv.cols() != n || D_inv_diag.size() != n) {
            return false;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        // the columns of Sigma_nm are processed in blocks, so that the two n x w matrices of a block take at most about 1 GB
        const int64_t max_block_bytes = (int64_t)1 << 30;
        const int width = (int)std::max<int64_t>(1, std::min<int64_t>(k, max_block_bytes / (2 * (int64_t)n * (int64_t)sizeof(double))));
        DeviceCsr d_B(stream), d_Bt_D_inv(stream);
        DeviceBuffer cross_cov_temporary(stream), d_D_inv(stream), d_X(stream), d_Z(stream), d_gram(stream);
        const double* d_cross_cov = DeviceCopy(cross_cov, cross_cov_version, cross_cov_temporary, stream);
        if (d_cross_cov == nullptr || !d_B.Upload(B, stream) || !d_Bt_D_inv.Upload(Bt_D_inv, stream) ||
            !d_D_inv.Allocate(sizeof(double) * n) || !d_X.Allocate(sizeof(double) * (size_t)n * width) ||
            !d_Z.Allocate(sizeof(double) * (size_t)n * width) || !d_gram.Allocate(sizeof(double) * (size_t)k * k)) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_D_inv.Get<double>(), D_inv_diag.data(), sizeof(double) * n, cudaMemcpyHostToDevice, stream));
        D_inv_B_cross_cov.resize(n, k);
        Bt_D_inv_B_cross_cov.resize(n, k);
        const double one = 1.0;
        const double zero = 0.0;
        const int threads = 256;
        for (int first_col = 0; first_col < k; first_col += width) {
            const int num_cols = std::min(width, k - first_col);
            const int64_t block_size = (int64_t)n * num_cols;
            const size_t offset = (size_t)n * first_col;
            // B Sigma_nm and B^T D^-1 B Sigma_nm for the columns of the block
            if (!MultiplySparseDense(d_B, d_cross_cov + offset, d_X.Get<double>(), num_cols, stream) ||
                !MultiplySparseDense(d_Bt_D_inv, d_X.Get<double>(), d_Z.Get<double>(), num_cols, stream)) {
                return false;
            }
            CUDA_CHECK(cudaMemcpyAsync(Bt_D_inv_B_cross_cov.data() + offset, d_Z.Get<double>(), sizeof(double) * block_size,
                cudaMemcpyDeviceToHost, stream));
            // the columns of the block of Sigma_nm^T (B^T D^-1 B Sigma_nm)
            CUBLAS_CHECK(cublasDgemm(context.Cublas(), CUBLAS_OP_T, CUBLAS_OP_N, k, num_cols, n, &one, d_cross_cov, n, d_Z.Get<double>(), n,
                &zero, d_gram.Get<double>() + (size_t)k * first_col, k));
            ScaleRowsColumnMajor<<<(unsigned int)((block_size + threads - 1) / threads), threads, 0, stream>>>(n, block_size,
                d_D_inv.Get<double>(), d_X.Get<double>(), d_X.Get<double>());
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpyAsync(D_inv_B_cross_cov.data() + offset, d_X.Get<double>(), sizeof(double) * block_size,
                cudaMemcpyDeviceToHost, stream));
        }
        gram.resize(k, k);
        CUDA_CHECK(cudaMemcpyAsync(gram.data(), d_gram.Get<double>(), sizeof(double) * (size_t)k * k, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // symmetric up to rounding; the Cholesky factorization reads the lower triangle, which is copied to the upper one as on the CPU
        gram.triangularView<Eigen::StrictlyUpper>() = gram.transpose();
        return true;
    }

    bool try_spmatmul_gpu(const sp_mat_rm_t& A, const sp_mat_rm_t& B, sp_mat_rm_t& C) {
        GPUContext& context = GPUContext::Get();
        // cuSPARSE reads the arrays of compressed matrices
        if (!context.Available() || A.cols() != B.rows() || !A.isCompressed() || !B.isCompressed()) {
            return false;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        cusparseHandle_t handle = context.Cusparse();
        const int m = (int)A.rows();
        const int k = (int)A.cols();
        const int n = (int)B.cols();
        const int A_nnz = (int)A.nonZeros();
        const int B_nnz = (int)B.nonZeros();
        DeviceBuffer d_A_rowPtr(stream), d_A_colInd(stream), d_A_values(stream);
        DeviceBuffer d_B_rowPtr(stream), d_B_colInd(stream), d_B_values(stream);
        DeviceBuffer d_C_rowPtr(stream), d_C_colInd(stream), d_C_values(stream);
        DeviceBuffer d_buffer1(stream), d_buffer2(stream);
        if (!d_A_rowPtr.Allocate((m + 1) * sizeof(int)) || !d_A_colInd.Allocate(A_nnz * sizeof(int)) ||
            !d_A_values.Allocate(A_nnz * sizeof(double)) || !d_B_rowPtr.Allocate((k + 1) * sizeof(int)) ||
            !d_B_colInd.Allocate(B_nnz * sizeof(int)) || !d_B_values.Allocate(B_nnz * sizeof(double)) ||
            !d_C_rowPtr.Allocate((m + 1) * sizeof(int))) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_A_rowPtr.Get<int>(), A.outerIndexPtr(), (m + 1) * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_A_colInd.Get<int>(), A.innerIndexPtr(), A_nnz * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_A_values.Get<double>(), A.valuePtr(), A_nnz * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_B_rowPtr.Get<int>(), B.outerIndexPtr(), (k + 1) * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_B_colInd.Get<int>(), B.innerIndexPtr(), B_nnz * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_B_values.Get<double>(), B.valuePtr(), B_nnz * sizeof(double), cudaMemcpyHostToDevice, stream));
        SpGEMMDescriptors descriptors;
        CUSPARSE_CHECK(cusparseSpGEMM_createDescr(&descriptors.spgemm));
        CUSPARSE_CHECK(cusparseCreateCsr(&descriptors.A, m, k, A_nnz, d_A_rowPtr.Get<int>(), d_A_colInd.Get<int>(), d_A_values.Get<double>(),
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
        CUSPARSE_CHECK(cusparseCreateCsr(&descriptors.B, k, n, B_nnz, d_B_rowPtr.Get<int>(), d_B_colInd.Get<int>(), d_B_values.Get<double>(),
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
        CUSPARSE_CHECK(cusparseCreateCsr(&descriptors.C, m, n, 0, nullptr, nullptr, nullptr,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
        const double alpha = 1.0;
        const double beta = 0.0;
        const cusparseOperation_t op = CUSPARSE_OPERATION_NON_TRANSPOSE;
        size_t buffer_size1 = 0;
        size_t buffer_size2 = 0;
        CUSPARSE_CHECK(cusparseSpGEMM_workEstimation(handle, op, op, &alpha, descriptors.A, descriptors.B, &beta, descriptors.C,
            CUDA_R_64F, CUSPARSE_SPGEMM_DEFAULT, descriptors.spgemm, &buffer_size1, nullptr));
        if (!d_buffer1.Allocate(buffer_size1)) {
            return false;
        }
        CUSPARSE_CHECK(cusparseSpGEMM_workEstimation(handle, op, op, &alpha, descriptors.A, descriptors.B, &beta, descriptors.C,
            CUDA_R_64F, CUSPARSE_SPGEMM_DEFAULT, descriptors.spgemm, &buffer_size1, d_buffer1.Get<void>()));
        CUSPARSE_CHECK(cusparseSpGEMM_compute(handle, op, op, &alpha, descriptors.A, descriptors.B, &beta, descriptors.C,
            CUDA_R_64F, CUSPARSE_SPGEMM_DEFAULT, descriptors.spgemm, &buffer_size2, nullptr));
        if (!d_buffer2.Allocate(buffer_size2)) {
            return false;
        }
        CUSPARSE_CHECK(cusparseSpGEMM_compute(handle, op, op, &alpha, descriptors.A, descriptors.B, &beta, descriptors.C,
            CUDA_R_64F, CUSPARSE_SPGEMM_DEFAULT, descriptors.spgemm, &buffer_size2, d_buffer2.Get<void>()));
        int64_t C_num_rows, C_num_cols, C_nnz;
        CUSPARSE_CHECK(cusparseSpMatGetSize(descriptors.C, &C_num_rows, &C_num_cols, &C_nnz));
        if (C_nnz > INT_MAX || !d_C_colInd.Allocate(C_nnz * sizeof(int)) || !d_C_values.Allocate(C_nnz * sizeof(double))) {
            return false;
        }
        CUSPARSE_CHECK(cusparseCsrSetPointers(descriptors.C, d_C_rowPtr.Get<int>(), d_C_colInd.Get<int>(), d_C_values.Get<double>()));
        CUSPARSE_CHECK(cusparseSpGEMM_copy(handle, op, op, &alpha, descriptors.A, descriptors.B, &beta, descriptors.C,
            CUDA_R_64F, CUSPARSE_SPGEMM_DEFAULT, descriptors.spgemm));
        C.resize(m, n);
        C.resizeNonZeros((Eigen::Index)C_nnz);
        CUDA_CHECK(cudaMemcpyAsync(C.outerIndexPtr(), d_C_rowPtr.Get<int>(), (m + 1) * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(C.innerIndexPtr(), d_C_colInd.Get<int>(), C_nnz * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(C.valuePtr(), d_C_values.Get<double>(), C_nnz * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    /*!
    * \brief X = L^-1 R for the Cholesky factor L of 'chol', and X = (L L^T)^-1 R if 'solve_transposed' is true
    */
    bool try_triangular_solves_gpu(const chol_den_mat_t& chol, const den_mat_t& R_host, den_mat_t& X_host, bool solve_transposed) {
        GPUContext& context = GPUContext::Get();
        const den_mat_t L_host = chol.matrixL();
        const int n = (int)L_host.rows();
        const int m = (int)R_host.cols();
        if (!context.Available() || R_host.rows() != n) {
            return false;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        const size_t size_L = (size_t)n * n * sizeof(double);
        const size_t size_X = (size_t)n * m * sizeof(double);
        DeviceBuffer d_L(stream), d_X(stream);
        if (!d_L.Allocate(size_L) || !d_X.Allocate(size_X)) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_L.Get<double>(), L_host.data(), size_L, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_X.Get<double>(), R_host.data(), size_X, cudaMemcpyHostToDevice, stream));
        const double alpha = 1.0;
        CUBLAS_CHECK(cublasDtrsm(context.Cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
            n, m, &alpha, d_L.Get<double>(), n, d_X.Get<double>(), n));
        if (solve_transposed) {
            CUBLAS_CHECK(cublasDtrsm(context.Cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                n, m, &alpha, d_L.Get<double>(), n, d_X.Get<double>(), n));
        }
        // R_host and X_host can be the same matrix; it is only written after R_host has been copied
        X_host.resize(n, m);
        CUDA_CHECK(cudaMemcpyAsync(X_host.data(), d_X.Get<double>(), size_X, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    bool try_solve_lower_triangular_gpu(const chol_den_mat_t& chol, const den_mat_t& R_host, den_mat_t& X_host) {
        return try_triangular_solves_gpu(chol, R_host, X_host, false);
    }

    bool try_solve_cholesky_gpu(const chol_den_mat_t& chol, const den_mat_t& R_host, den_mat_t& X_host) {
        return try_triangular_solves_gpu(chol, R_host, X_host, true);
    }

}  // namespace GPBoost

#endif  // USE_CUDA_GP
