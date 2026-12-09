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
#include <GPBoost/cov_fcts_scalar.h>
#include <GPBoost/kd_tree.h>
#include <GPBoost/cuda_context.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <device_launch_parameters.h>
#include <LightGBM/utils/log.h>
using LightGBM::Log;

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


    /*!
    * \brief 'space_time_gneiting' covariance with nu = 0.5, 1.5, or 2.5 with the same operations as
    *		'SpaceTimeGneitingCovariance_vec' in cov_fcts.h. Eigen sums the squares of the spatial differences in another order
    *		for more than two spatial coordinates
    * \param coords_candidate Time (first coordinate) and spatial coordinates of the candidate neighbor
    * \param coords_query Time and spatial coordinates of the point whose neighbors are searched
    */
    __device__ double SpaceTimeGneitingCovarianceDevice(const double* coords_candidate,
        const double* coords_query,
        int dim,
        const double* pars,
        int half_integer_order) {
        const int dim_space = dim - 1;
        const double dist_time = fabs(coords_candidate[0] - coords_query[0]);
        const double dist_space = sqrt(SquaredDistance(coords_candidate + 1, coords_query + 1, dim_space));
        double psi, scaled_dist, scaled_var;
        SpaceTimeGneitingTerms(dist_time, dist_space, dim_space, pars, psi, scaled_dist, scaled_var);
        return MaternCovariance(scaled_dist, scaled_var, half_integer_order);
    }

    /*!
    * \brief Covariance of a candidate neighbor and a point for 'score_type' 1 (Matern), 2 ('space_time_gneiting'), 3 (Gaussian),
    *		or 4 (powered exponential), see 'find_nearest_neighbors_bruteforce_GPU'
    */
    __device__ double CovarianceDevice(int score_type,
        const double* coords_candidate,
        const double* coords_query,
        int dim,
        const double* cov_pars,
        int half_integer_order) {
        if (score_type == 2) {
            return SpaceTimeGneitingCovarianceDevice(coords_candidate, coords_query, dim, cov_pars, half_integer_order);
        }
        const double dist = sqrt(SquaredDistance(coords_candidate, coords_query, dim));
        if (score_type == 1) {
            return MaternCovariance(cov_pars[1] * dist, cov_pars[0], half_integer_order);
        }
        if (score_type == 3) {
            return GaussianCovariance(dist, cov_pars[0], cov_pars[1]);
        }
        return PoweredExponentialCovariance(dist, cov_pars[0], cov_pars[1], cov_pars[2]);
    }

    /*!
    * \brief Brute-force search with one block per point, see 'find_nearest_neighbors_bruteforce_GPU'. Every thread keeps a sorted
    *		list of the neighbors among its candidates in shared memory, and the first thread merges these lists
    */
    __global__ void knn_bruteforce_kernel(int first_i,
        int num_candidates,
        int dim,
        int num_neighbors,
        int score_type,
        const double* coords,// num_data x dim, row-major
        const double* cov_pars,
        int half_integer_order,
        const double* corr_diag,
        const double* chol_ip_cross_cov,// num_ip x num_data, column-major
        int num_ip,
        int* neighbors_out) {// (num_data - first_i) x num_neighbors, row-major
        const int i = first_i + blockIdx.x;
        extern __shared__ double shared_mem[];
        double* scores_all = shared_mem;
        int* neighbors_all = (int*)&scores_all[(size_t)blockDim.x * num_neighbors];
        double* scores = &scores_all[(size_t)threadIdx.x * num_neighbors];
        int* neighbors = &neighbors_all[(size_t)threadIdx.x * num_neighbors];
        for (int k = 0; k < num_neighbors; ++k) {
            scores[k] = INFINITY;
            neighbors[k] = INT_MAX;
        }
        const double* coords_i = &coords[(size_t)i * dim];
        const double* col_i = &chol_ip_cross_cov[(size_t)i * num_ip];
        const int end_j = min(i, num_candidates);
        for (int j = threadIdx.x; j < end_j; j += blockDim.x) {
            const double* coords_j = &coords[(size_t)j * dim];
            double score;
            if (score_type == 0) {
                score = SquaredDistance(coords_j, coords_i, dim);
            }
            else {
                const double cov = CovarianceDevice(score_type, coords_j, coords_i, dim, cov_pars, half_integer_order);
                // the CPU calculates these inner products in a matrix product, which sums in another order
                const double* col_j = &chol_ip_cross_cov[(size_t)j * num_ip];
                double inner_product = 0.;
                for (int k = 0; k < num_ip; ++k) {
                    inner_product += col_j[k] * col_i[k];
                }
                score = CorrelationDistance(cov - inner_product, corr_diag[i], corr_diag[j]);
            }
            InsertNeighbor(score, j, num_neighbors, neighbors, scores);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int t = 1; t < (int)blockDim.x; ++t) {
                for (int k = 0; k < num_neighbors && neighbors_all[(size_t)t * num_neighbors + k] != INT_MAX; ++k) {
                    InsertNeighbor(scores_all[(size_t)t * num_neighbors + k], neighbors_all[(size_t)t * num_neighbors + k],
                        num_neighbors, neighbors, scores);
                }
            }
            for (int k = 0; k < num_neighbors; ++k) {
                neighbors_out[(size_t)blockIdx.x * num_neighbors + k] = neighbors[k];
            }
        }
    }

    // Tiles of 'correlation_neighbors_tiled_kernel': points per block, candidates per tile, rows of 'chol_ip_cross_cov' in
    //	shared memory at a time, and threads per block (16 x 16 threads with 2 points and 4 candidates each)
    constexpr int kTilePoints = 32;
    constexpr int kTileCandidates = 64;
    constexpr int kTileRows = 16;
    constexpr int kTileThreads = 256;

    /*! \brief Shared memory of a block of 'correlation_neighbors_tiled_kernel' */
    size_t TiledKernelSharedMemory(int num_neighbors) {
        return (size_t)(kTileRows * kTilePoints + kTileRows * kTileCandidates + kTilePoints * kTileCandidates) * sizeof(double) +
            (size_t)kTilePoints * num_neighbors * (sizeof(double) + sizeof(int));
    }

    /*!
    * \brief Brute-force search for the correlation-based neighbors ('score_type' 1 to 4) of 'kTilePoints' points per block,
    *		see 'find_nearest_neighbors_bruteforce_GPU'. The candidates are processed in tiles of 'kTileCandidates' points. The
    *		inner products of the columns of 'chol_ip_cross_cov' are calculated from blocks of rows in shared memory, which
    *		every thread uses for 2 points and 4 candidates, and every thread of the first warp then inserts the candidates of
    *		one point into its list. The inner products are summed in the same order as in 'knn_bruteforce_kernel', so that
    *		both kernels find the same neighbors. The blocks with the most candidates start first
    */
    __global__ void correlation_neighbors_tiled_kernel(int first_i,
        int num_data,
        int num_candidates,
        int dim,
        int num_neighbors,
        int score_type,
        const double* coords,// num_data x dim, row-major
        const double* cov_pars,
        int half_integer_order,
        const double* corr_diag,
        const double* chol_ip_cross_cov,// num_ip x num_data, column-major
        int num_ip,
        int* neighbors_out) {// (num_data - first_i) x num_neighbors, row-major
        extern __shared__ double shared_mem[];
        double* rows_points = shared_mem;// kTileRows x kTilePoints
        double* rows_candidates = &rows_points[kTileRows * kTilePoints];// kTileRows x kTileCandidates
        double* tile_scores = &rows_candidates[kTileRows * kTileCandidates];// kTilePoints x kTileCandidates
        double* list_scores = &tile_scores[kTilePoints * kTileCandidates];// kTilePoints x num_neighbors
        int* list_neighbors = (int*)&list_scores[(size_t)kTilePoints * num_neighbors];
        const int first_point = first_i + (gridDim.x - 1 - blockIdx.x) * kTilePoints;
        const int num_block_points = min(kTilePoints, num_data - first_point);
        // the point at a position of the block, and the last point for the positions after it
        auto point_at = [&](int position) {
            return first_point + min(position, num_block_points - 1);
        };
        // thread (tx, ty) calculates the points ty and ty + 16 and the candidates tx, tx + 16, tx + 32, and tx + 48 of a tile
        const int tx = threadIdx.x % 16;
        const int ty = threadIdx.x / 16;
        for (int e = threadIdx.x; e < kTilePoints * num_neighbors; e += blockDim.x) {
            list_scores[e] = INFINITY;
            list_neighbors[e] = INT_MAX;
        }
        const int end_candidates = min(point_at(kTilePoints - 1), num_candidates);
        for (int first_candidate = 0; first_candidate < end_candidates; first_candidate += kTileCandidates) {
            double inner_products[2][4] = {};
            for (int first_row = 0; first_row < num_ip; first_row += kTileRows) {
                const int num_rows = min(kTileRows, num_ip - first_row);
                __syncthreads();
                for (int e = threadIdx.x; e < kTileRows * kTilePoints; e += blockDim.x) {
                    const int row = e % kTileRows;
                    const int i = point_at(e / kTileRows);
                    double value = 0.;
                    if (row < num_rows) {
                        value = chol_ip_cross_cov[(size_t)i * num_ip + first_row + row];
                    }
                    rows_points[row * kTilePoints + e / kTileRows] = value;
                }
                for (int e = threadIdx.x; e < kTileRows * kTileCandidates; e += blockDim.x) {
                    const int row = e % kTileRows;
                    const int j = min(first_candidate + e / kTileRows, end_candidates - 1);
                    double value = 0.;
                    if (row < num_rows) {
                        value = chol_ip_cross_cov[(size_t)j * num_ip + first_row + row];
                    }
                    rows_candidates[row * kTileCandidates + e / kTileRows] = value;
                }
                __syncthreads();
                for (int row = 0; row < num_rows; ++row) {
                    for (int p = 0; p < 2; ++p) {
                        const double value_point = rows_points[row * kTilePoints + ty + 16 * p];
                        for (int c = 0; c < 4; ++c) {
                            inner_products[p][c] = fma(rows_candidates[row * kTileCandidates + tx + 16 * c], value_point,
                                inner_products[p][c]);
                        }
                    }
                }
            }
            for (int p = 0; p < 2; ++p) {
                const int position = ty + 16 * p;
                const int i = point_at(position);
                for (int c = 0; c < 4; ++c) {
                    const int j = first_candidate + tx + 16 * c;
                    double score = INFINITY;
                    if (position < num_block_points && j < min(i, num_candidates)) {
                        const double cov = CovarianceDevice(score_type, &coords[(size_t)j * dim], &coords[(size_t)i * dim], dim,
                            cov_pars, half_integer_order);
                        score = CorrelationDistance(cov - inner_products[p][c], corr_diag[i], corr_diag[j]);
                    }
                    tile_scores[position * kTileCandidates + tx + 16 * c] = score;
                }
            }
            __syncthreads();
            if ((int)threadIdx.x < num_block_points) {
                const int point = threadIdx.x;
                const int end_c = min(kTileCandidates, min(point_at(point), num_candidates) - first_candidate);
                for (int c = 0; c < end_c; ++c) {
                    InsertNeighbor(tile_scores[point * kTileCandidates + c], first_candidate + c, num_neighbors,
                        &list_neighbors[point * num_neighbors], &list_scores[point * num_neighbors]);
                }
            }
            __syncthreads();
        }
        // also needed if the block has no candidates, since other threads initialized the lists
        __syncthreads();
        for (int e = threadIdx.x; e < kTilePoints * num_neighbors; e += blockDim.x) {
            if (e / num_neighbors < num_block_points) {
                neighbors_out[(size_t)(first_point - first_i) * num_neighbors + e] = list_neighbors[e];
            }
        }
    }

    bool find_nearest_neighbors_bruteforce_GPU(const den_mat_t& coords,
        int num_data,
        int first_i,
        int num_candidates,
        int num_neighbors,
        int score_type,
        const vec_t& cov_pars,
        int half_integer_order,
        const vec_t& corr_diag,
        const den_mat_t& chol_ip_cross_cov,
        int start_at,
        std::vector<std::vector<int>>& neighbors) {
        GPUContext& context = GPUContext::Get();
        // the sorted lists of 32 threads, one warp, need to fit into the shared memory of a block
        const size_t shared_mem_per_thread = (size_t)num_neighbors * (sizeof(double) + sizeof(int));
        if (!context.Available() || 32 * shared_mem_per_thread > context.SharedMemPerBlock()) {
            return false;
        }
        const int num_queries = num_data - first_i;
        if (num_queries <= 0) {
            return true;
        }
        std::lock_guard<std::mutex> lock(context.Mutex());
        cudaStream_t stream = context.Stream();
        const size_t num_neighbor_entries = (size_t)num_queries * num_neighbors;
        const int num_ip = (int)chol_ip_cross_cov.rows();
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> coords_row = coords;
        DeviceBuffer d_coords(stream), d_cov_pars(stream), d_corr_diag(stream), d_chol_ip_cross_cov(stream), d_neighbors(stream);
        if (!d_coords.Allocate(coords_row.size() * sizeof(double)) || !d_neighbors.Allocate(num_neighbor_entries * sizeof(int))) {
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_coords.Get<double>(), coords_row.data(), coords_row.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
        if (score_type != 0) {
            if (!d_cov_pars.Allocate(cov_pars.size() * sizeof(double)) || !d_corr_diag.Allocate(corr_diag.size() * sizeof(double))) {
                return false;
            }
            CUDA_CHECK(cudaMemcpyAsync(d_cov_pars.Get<double>(), cov_pars.data(), cov_pars.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_corr_diag.Get<double>(), corr_diag.data(), corr_diag.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
            if (num_ip > 0) {
                if (!d_chol_ip_cross_cov.Allocate(chol_ip_cross_cov.size() * sizeof(double))) {
                    return false;
                }
                CUDA_CHECK(cudaMemcpyAsync(d_chol_ip_cross_cov.Get<double>(), chol_ip_cross_cov.data(), chol_ip_cross_cov.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
            }
        }
        if (score_type != 0 && TiledKernelSharedMemory(num_neighbors) <= context.SharedMemPerBlock()) {
            const int blocks = (num_queries + kTilePoints - 1) / kTilePoints;
            Log::REDebug("Tiled brute-force neighbor search on the GPU: %d blocks of %d threads, %d bytes of shared memory per block",
                blocks, kTileThreads, (int)TiledKernelSharedMemory(num_neighbors));
            correlation_neighbors_tiled_kernel << <blocks, kTileThreads, TiledKernelSharedMemory(num_neighbors), stream >> > (first_i,
                num_data, num_candidates, (int)coords.cols(), num_neighbors, score_type, d_coords.Get<double>(), d_cov_pars.Get<double>(),
                half_integer_order, d_corr_diag.Get<double>(), d_chol_ip_cross_cov.Get<double>(), num_ip, d_neighbors.Get<int>());
        }
        else {
            // largest multiple of the warp size for which the lists of the threads fit into shared memory
            int threads = (context.MaxThreadsPerBlock() / 32) * 32;
            while (threads > 32 && threads * shared_mem_per_thread > context.SharedMemPerBlock()) {
                threads /= 2;
            }
            const size_t shared_mem_size = threads * shared_mem_per_thread;
            Log::REDebug("Brute-force neighbor search on the GPU: %d blocks of %d threads, %d bytes of shared memory per block",
                num_queries, threads, (int)shared_mem_size);
            knn_bruteforce_kernel << <num_queries, threads, shared_mem_size, stream >> > (first_i, num_candidates, (int)coords.cols(),
                num_neighbors, score_type, d_coords.Get<double>(), d_cov_pars.Get<double>(), half_integer_order, d_corr_diag.Get<double>(),
                d_chol_ip_cross_cov.Get<double>(), num_ip, d_neighbors.Get<int>());
        }
        CUDA_CHECK(cudaGetLastError());
        std::vector<int> h_neighbors(num_neighbor_entries);
        CUDA_CHECK(cudaMemcpyAsync(h_neighbors.data(), d_neighbors.Get<int>(), num_neighbor_entries * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
#pragma omp parallel for schedule(static)
        for (int i = first_i; i < num_data; ++i) {
            std::copy(&h_neighbors[(size_t)(i - first_i) * num_neighbors], &h_neighbors[(size_t)(i - first_i + 1) * num_neighbors],
                neighbors[i - start_at].begin());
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
