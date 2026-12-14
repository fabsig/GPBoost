/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 - 2024 Fabio Sigrist and Tim Gyger. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#include <GPBoost/GP_utils.h>
#include <GPBoost/blas_backend.h>
#include <GPBoost/utils.h>
#include <GPBoost/phase_timer.h>
#include <GPBoost/sparse_matrix_utils.h>
#include <GPBoost/gpu_operation_counts.h>
#include <cmath>
#include <algorithm> // std::set_difference, std::lower_bound
#include <iterator> // std::inserter, std::begin, std::end
#include <numeric> // std::iota
#include <limits> // std::numeric_limits
#include <atomic>

namespace GPBoost {

	// C = A * B, or C = A^T * B without forming A^T if 'transpose_A' is true, with the registered BLAS library if there is one
	static void MatmulDenseCPU(const den_mat_t& A, bool transpose_A, const den_mat_t& B, den_mat_t& C) {
		// op(A) is m x k
		int m = (int)A.rows();
		int k = (int)A.cols();
		if (transpose_A) {
			std::swap(m, k);
		}
		CHECK(k == B.rows());
		if (k > m) {
			// sums of the products of chunks of the long inner dimension, whose number does not depend on the number of threads
			if (transpose_A) {
				CalcAtDB(A, nullptr, B, C);
			}
			else {
				CalcAB(A, B, C);
			}
			return;
		}
		const int n = (int)B.cols();
		C.resize(m, n);
		// the leading dimensions of BLAS are at least 1, also for empty matrices
		const int lda = std::max(1, (int)A.rows());
		const int ldb = std::max(1, k);
		const int ldc = std::max(1, m);
		if (UseBLAS()) {
			const double one = 1.;
			const double zero = 0.;
			DgemmBLAS(transpose_A ? "T" : "N", "N", &m, &n, &k, &one, A.data(), &lda, B.data(), &ldb, &zero, C.data(), &ldc);
		}
		else {
			// tiles of C in parallel, see GemmBuiltin(); Eigen's own product uses its threads less well
			GemmBuiltin(transpose_A, false, m, n, k, 1., A.data(), lda, B.data(), ldb, 0., C.data(), ldc);
		}
	}

	// C = A^T diag(d) B (d = nullptr for the identity, B = nullptr for B = A) on the CPU
	static void MatmulAtDBCPU(const den_mat_t& A, const vec_t* d, const den_mat_t* B, den_mat_t& C) {
		if (B == nullptr) {
			CalcAtDA(A, d, C);
		}
		else {
			CalcAtDB(A, d, *B, C);
		}
	}

	int64_t NewMatrixVersion() {
		static std::atomic<int64_t> last_version(0);
		return ++last_version;
	}

#ifndef USE_CUDA_GP
	static void MatmulDense(const den_mat_t& A, bool transpose_A, const den_mat_t& B, den_mat_t& C, bool GPU_use) {
		GPB_PHASE_TIMER("dense_matmul");
		if (GPU_use) {
			Log::REInfo("[Fallback] Not able to compile CUDA Code. Continuing with CPU support.");
		}
		MatmulDenseCPU(A, transpose_A, B, C);
	}

	static void MatmulAtDB(const den_mat_t& A, int64_t, const vec_t* d, const den_mat_t* B, den_mat_t& C) {
		GPB_PHASE_TIMER("dense_matmul");
		Log::REInfo("[Fallback] Not able to compile CUDA Code. Continuing with CPU support.");
		MatmulAtDBCPU(A, d, B, C);
	}

	void ReleaseMatrixOnGPU(int64_t) {
	}

	void ReleaseUnusedGPUMemory() {
	}

	void spmatmul(const sp_mat_rm_t& A, const sp_mat_rm_t& B, sp_mat_rm_t& C, bool GPU_use) {
		GPB_PHASE_TIMER("sparse_matmul");
		if (GPU_use) {
			Log::REInfo("[Fallback] Not able to compile CUDA Code. Continuing with CPU support.");
			GPU_use = false;
		}
		C = A * B;
	}

	void solve_lower_triangular(const chol_den_mat_t& chol, const den_mat_t& R_host, den_mat_t& X_host, bool GPU_use) {
		GPB_PHASE_TIMER("dense_solve");
		if (GPU_use) {
			Log::REInfo("[Fallback] Not able to compile CUDA Code. Continuing with CPU support.");
			GPU_use = false;
		}
		TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol,
			R_host, X_host, false);
	}

	void solve_linear_sys(const chol_den_mat_t& chol, const den_mat_t& R_host, den_mat_t& X_host, bool GPU_use) {
		GPB_PHASE_TIMER("dense_solve");
		if (GPU_use) {
			Log::REInfo("[Fallback] Not able to compile CUDA Code. Continuing with CPU support.");
			GPU_use = false;
		}
		X_host = chol.solve(R_host);
	}
#else
	bool gpu_context_available();

	bool try_matmul_gpu(const den_mat_t& A, bool transpose_A, const den_mat_t& B, den_mat_t& C);

	static void MatmulDense(const den_mat_t& A, bool transpose_A, const den_mat_t& B, den_mat_t& C, bool GPU_use) {
		GPB_PHASE_TIMER("dense_matmul");
		if (!GPU_use) {
			MatmulDenseCPU(A, transpose_A, B, C);
			return;
		}
		if (!gpu_context_available()) {
			Log::REInfo("[Fallback] No CUDA devices found. Using Eigen for matrix-multiplication.");
			MatmulDenseCPU(A, transpose_A, B, C);
			return;
		}

		GPUOperationAttempt attempt(GPUOperation::kMatrixProducts);
		if (try_matmul_gpu(A, transpose_A, B, C)) {
			attempt.Completed();
		}
		else {
			Log::REInfo("[Fallback] Error in computation on GPU. Using Eigen for matrix-multiplication.");
			MatmulDenseCPU(A, transpose_A, B, C);
		}
	}

	bool try_matmul_AtDB_gpu(const den_mat_t& A, int64_t A_version, const vec_t* d, const den_mat_t* B, den_mat_t& C);

	// C = A^T diag(d) B (d = nullptr for the identity, B = nullptr for B = A) on the GPU, with the copy of A kept there if
	//	A_version >= 0
	static void MatmulAtDB(const den_mat_t& A, int64_t A_version, const vec_t* d, const den_mat_t* B, den_mat_t& C) {
		GPB_PHASE_TIMER("dense_matmul");
		if (!gpu_context_available()) {
			Log::REInfo("[Fallback] No CUDA devices found. Using Eigen for matrix-multiplication.");
			MatmulAtDBCPU(A, d, B, C);
			return;
		}
		GPUOperationAttempt attempt(GPUOperation::kMatrixProducts);
		if (try_matmul_AtDB_gpu(A, A_version, d, B, C)) {
			attempt.Completed();
		}
		else {
			Log::REInfo("[Fallback] Error in computation on GPU. Using Eigen for matrix-multiplication.");
			MatmulAtDBCPU(A, d, B, C);
		}
	}

	bool try_spmatmul_gpu(const sp_mat_rm_t& A, const sp_mat_rm_t& B, sp_mat_rm_t& C);

	void spmatmul(const sp_mat_rm_t& A, const sp_mat_rm_t& B, sp_mat_rm_t& C, bool GPU_use) {
		GPB_PHASE_TIMER("sparse_matmul");
		if (!GPU_use) {
			//Log::REInfo("[Fallback] Forced Eigen matrix-multiplication.");
			C = A * B;
			return;
		}
		if (!gpu_context_available()) {
			Log::REInfo("[Fallback] No CUDA devices found. Using Eigen for matrix-multiplication.");
			C = A * B;
			return;
		}

		GPUOperationAttempt attempt(GPUOperation::kMatrixProducts);
		if (try_spmatmul_gpu(A, B, C)) {
			attempt.Completed();
		}
		else {
			Log::REInfo("[Fallback] Error in computation on GPU. Using Eigen for matrix-multiplication.");
			C = A * B;
		}
	}

	bool try_solve_lower_triangular_gpu(const chol_den_mat_t& chol, const den_mat_t& R_host, den_mat_t& X_host);

	void solve_lower_triangular(const chol_den_mat_t& chol, const den_mat_t& R_host, den_mat_t& X_host, bool GPU_use) {
		GPB_PHASE_TIMER("dense_solve");
		if (!GPU_use) {
			//Log::REInfo("[Fallback] Forced Eigen triangular solve.");
			TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol,
				R_host, X_host, false);
			return;
		}
		if (!gpu_context_available()) {
			Log::REInfo("[Fallback] No CUDA devices found. Using Eigen for triangular solve.");
			TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol,
				R_host, X_host, false);
			return;
		}

		GPUOperationAttempt attempt(GPUOperation::kTriangularSolves);
		if (try_solve_lower_triangular_gpu(chol, R_host, X_host)) {
			attempt.Completed();
		}
		else {
			Log::REInfo("[Fallback] Error in computation on GPU. Using Eigen for triangular solve.");
			TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol,
				R_host, X_host, false);
		}
	}

	bool try_solve_cholesky_gpu(const chol_den_mat_t& chol, const den_mat_t& R_host, den_mat_t& X_host);

	void solve_linear_sys(const chol_den_mat_t& chol, const den_mat_t& R_host, den_mat_t& X_host, bool GPU_use) {
		GPB_PHASE_TIMER("dense_solve");
		if (!GPU_use) {
			//Log::REInfo("[Fallback] Forced Eigen linear solve.");
			X_host = chol.solve(R_host);
			return;
		}
		if (!gpu_context_available()) {
			Log::REInfo("[Fallback] No CUDA devices found. Using Eigen for linear solve.");
			X_host = chol.solve(R_host);
			return;
		}

		GPUOperationAttempt attempt(GPUOperation::kTriangularSolves);
		if (try_solve_cholesky_gpu(chol, R_host, X_host)) {
			attempt.Completed();
		}
		else {
			Log::REInfo("[Fallback] Error in computation on GPU. Using Eigen for linear solve.");
			X_host = chol.solve(R_host);
		}
	}

#endif

	bool CUDAAvailable() {
#ifdef USE_CUDA_GP
		return gpu_context_available();
#else
		return false;
#endif
	}

	void matmul(const den_mat_t& A, const den_mat_t& B, den_mat_t& C, bool GPU_use) {
		MatmulDense(A, false, B, C, GPU_use);
	}

	void matmul(const Eigen::Transpose<den_mat_t>& A_transposed, const den_mat_t& B, den_mat_t& C, bool GPU_use) {
		MatmulDense(A_transposed.nestedExpression(), true, B, C, GPU_use);
	}

	void matmul(const Eigen::Transpose<const den_mat_t>& A_transposed, const den_mat_t& B, den_mat_t& C, bool GPU_use) {
		MatmulDense(A_transposed.nestedExpression(), true, B, C, GPU_use);
	}

	void matmul_AtDB(const den_mat_t& A, const vec_t& d, const den_mat_t& B, den_mat_t& C, bool GPU_use, int64_t A_version) {
		if (GPU_use) {
			MatmulAtDB(A, A_version, &d, &B, C);
		}
		else {
			CalcAtDB(A, &d, B, C);
		}
	}

	void matmul_AtDA(const den_mat_t& A, const vec_t* d, den_mat_t& C, bool GPU_use, int64_t A_version) {
		if (GPU_use) {
			MatmulAtDB(A, A_version, d, nullptr, C);
		}
		else {
			CalcAtDA(A, d, C);
		}
	}

#ifdef USE_CUDA_GP
	bool try_vecchia_cross_cov_products_gpu(const sp_mat_rm_t& B, const vec_t& D_inv_diag, const sp_mat_rm_t& Bt_D_inv,
		const den_mat_t& cross_cov, int64_t cross_cov_version, den_mat_t& D_inv_B_cross_cov, den_mat_t& Bt_D_inv_B_cross_cov,
		den_mat_t& gram);

	bool VecchiaCrossCovProductsGPU(const sp_mat_rm_t& B,
		const vec_t& D_inv_diag,
		const sp_mat_rm_t& Bt_D_inv,
		const den_mat_t& cross_cov,
		int64_t cross_cov_version,
		den_mat_t& D_inv_B_cross_cov,
		den_mat_t& Bt_D_inv_B_cross_cov,
		den_mat_t& gram) {
		GPB_PHASE_TIMER("gpu_vecchia_cross_cov_products");
		if (!gpu_context_available()) {
			return false;
		}
		GPUOperationAttempt attempt(GPUOperation::kMatrixProducts);
		return try_vecchia_cross_cov_products_gpu(B, D_inv_diag, Bt_D_inv, cross_cov, cross_cov_version, D_inv_B_cross_cov,
			Bt_D_inv_B_cross_cov, gram) && attempt.Completed();
	}

	bool try_predictive_process_variance_gpu(const chol_den_mat_t& chol, const den_mat_t& cross_cov, int64_t cross_cov_version,
		vec_t& variance);

	bool PredictiveProcessVarianceGPU(const chol_den_mat_t& chol,
		const den_mat_t& cross_cov,
		int64_t cross_cov_version,
		vec_t& variance) {
		GPB_PHASE_TIMER("gpu_predictive_process_variance");
		if (!gpu_context_available()) {
			return false;
		}
		GPUOperationAttempt attempt(GPUOperation::kMatrixProducts);
		return try_predictive_process_variance_gpu(chol, cross_cov, cross_cov_version, variance) && attempt.Completed();
	}

	bool try_fitc_grad_terms_gpu(const chol_den_mat_t& chol, const den_mat_t& cross_cov, int64_t cross_cov_version,
		int64_t cross_cov_sigma_ip_inv_version, const den_mat_t& sigma_ip_grad, const den_mat_t& cross_cov_grad, const vec_t& d,
		vec_t& diag_terms, den_mat_t& cross_cov_d_cross_cov_grad);

	bool FITCGradTermsGPU(const chol_den_mat_t& chol,
		const den_mat_t& cross_cov,
		int64_t cross_cov_version,
		int64_t cross_cov_sigma_ip_inv_version,
		const den_mat_t& sigma_ip_grad,
		const den_mat_t& cross_cov_grad,
		const vec_t& d,
		vec_t& diag_terms,
		den_mat_t& cross_cov_d_cross_cov_grad) {
		GPB_PHASE_TIMER("gpu_fitc_grad_terms");
		if (!gpu_context_available()) {
			return false;
		}
		GPUOperationAttempt attempt(GPUOperation::kMatrixProducts);
		return try_fitc_grad_terms_gpu(chol, cross_cov, cross_cov_version, cross_cov_sigma_ip_inv_version, sigma_ip_grad,
			cross_cov_grad, d, diag_terms, cross_cov_d_cross_cov_grad) && attempt.Completed();
	}
#else
	bool VecchiaCrossCovProductsGPU(const sp_mat_rm_t&, const vec_t&, const sp_mat_rm_t&, const den_mat_t&, int64_t, den_mat_t&,
		den_mat_t&, den_mat_t&) {
		return false;
	}

	bool PredictiveProcessVarianceGPU(const chol_den_mat_t&, const den_mat_t&, int64_t, vec_t&) {
		return false;
	}

	bool FITCGradTermsGPU(const chol_den_mat_t&, const den_mat_t&, int64_t, int64_t, const den_mat_t&, const den_mat_t&, const vec_t&,
		vec_t&, den_mat_t&) {
		return false;
	}
#endif

	void closest_distance(const den_mat_t& means,
		const den_mat_t& data,
		vec_t& distances) {
#pragma omp parallel for schedule(static)
		for (int i = 0; i < data.rows(); ++i) {
			//Note: the plain (non-squared) distance is used deliberately. Textbook k-means++ samples proportionally
			//to D^2, but for selecting inducing points of a GP the gentler D weighting gives a better spread
			//(D^2 puts a lot of mass on outlying points), and it is what the stored test values are based on
			double distance = (data(i, Eigen::all) - means(0, Eigen::all)).lpNorm<2>();
			if (distances[i] > distance || distances[i] < 0) {
				distances[i] = distance;
			}
		}
	}// end closest_distance

	void random_plusplus(const den_mat_t& data,
		int k,
		RNG_t& gen,
		den_mat_t& means) {

		vec_t distances(data.rows());
		distances.setOnes();
		int v;
		for (int i = 0; i < k; ++i) {
			// Calculate the distance to the closest mean for each data point
			if (i == 1) {
				distances.array() *= -1;
			}
			if (i > 0) {
				closest_distance(means.block(i - 1, 0, 1, means.cols()), data, distances);
			}
			// Pick a random point weighted by the distance from the existing means.
			// If every point coincides with an already chosen mean, all weights are zero and
			// 'std::discrete_distribution' is undefined -> fall back to a uniform draw
			if (distances.sum() > 0.) {
				v = std::discrete_distribution<>(distances.data(), distances.data() + distances.size())(gen);
			}
			else {
				v = std::uniform_int_distribution<>(0, (int)data.rows() - 1)(gen);
			}
			means(i, Eigen::all) = data(v, Eigen::all);
		}
	}// end random_plusplus

	void calculate_means(const den_mat_t& data,
		vec_t& clusters,
		den_mat_t& means) {
		const int num_data = (int)data.rows();
		const int num_means = (int)means.rows();
		const int dim = (int)data.cols();
		// the means one after another, so that the distances of a data point to them are calculated in contiguous memory
		std::vector<double> means_by_row((size_t)num_means * dim);
		for (int j = 0; j < num_means; ++j) {
			for (int c = 0; c < dim; ++c) {
				means_by_row[(size_t)j * dim + c] = means(j, c);
			}
		}
#pragma omp parallel
		{
			std::vector<double> point(dim);
#pragma omp for schedule(static)
			for (int i = 0; i < num_data; ++i) {
				for (int c = 0; c < dim; ++c) {
					point[c] = data(i, c);
				}
				int closest = 0;
				double smallest_squared_distance = 0.;
				double smallest_distance = 0.;
				for (int j = 0; j < num_means; ++j) {
					const double* mean = means_by_row.data() + (size_t)j * dim;
					// the squares are summed in the order of the coordinates, as in Eigen's norm() of a row
					double squared_distance = 0.;
					for (int c = 0; c < dim; ++c) {
						const double difference = point[c] - mean[c];
						const double square = difference * difference;
						squared_distance += square;
					}
					// The closest mean is the first one with the smallest distance, i.e., square root of the squared distance. A
					//	smaller distance has a smaller squared distance, so the square root is only needed for those
					if (j == 0) {
						smallest_squared_distance = squared_distance;
						smallest_distance = std::sqrt(squared_distance);
					}
					else if (squared_distance < smallest_squared_distance) {
						const double distance = std::sqrt(squared_distance);
						if (distance < smallest_distance) {
							smallest_squared_distance = squared_distance;
							smallest_distance = distance;
							closest = j;
						}
					}
				}
				clusters[i] = closest;
			}
		}
		// the sums of the clusters, with the data points added in their order
		den_mat_t sums = den_mat_t::Zero(num_means, dim);
		std::vector<int> counts(num_means, 0);
		for (int i = 0; i < num_data; ++i) {
			const int j = (int)clusters[i];
			sums.row(j) += data.row(i);
			counts[j] += 1;
		}
		for (int j = 0; j < num_means; ++j) {
			if (counts[j] > 0) {
				means.row(j) = sums.row(j) / counts[j];
			}
		}
	}//end calculate_means

	void kmeans_plusplus(const den_mat_t& data,
		int k,
		RNG_t& gen,
		den_mat_t& means,
		int max_it,
		bool initial_means_provided) {
		CHECK(k <= (int)data.rows());
		// Initialization
		if (!initial_means_provided) {
		random_plusplus(data, k, gen, means);
		}
		den_mat_t old_means(k, data.cols());
		old_means.setZero();
		den_mat_t old_old_means = old_means;
		vec_t clusters(data.rows());
		// Calculate new means until convergence is reached or we hit the maximum iteration count
		int count = 0;
		do {
			old_old_means = old_means;
			old_means = means;
			calculate_means(data, clusters, means);
			count += 1;
		} while ((means != old_means && means != old_old_means)
			&& !(max_it == count));
	}//end kmeans_plusplus

	void data_in_ball(const den_mat_t& data,
		const std::vector<int>& indices_start,
		double radius,
		const vec_t& mid,
		std::vector<int>& indices) {
		for (int i = 0; i < (int)indices_start.size(); ++i) {
			double distance = (data(indices_start[i], Eigen::all) - (den_mat_t)mid.transpose()).lpNorm<2>();
			if (distance <= radius) {
				indices.push_back(indices_start[i]);
			}
		}
	}//end data_in_ball

	void CoverTree(const den_mat_t& data,
		double eps,
		RNG_t& gen,
		den_mat_t& means) {

		//max distance
		den_mat_t z_0 = data.colwise().mean();
		double max_dist_d = (data(0, Eigen::all) - z_0).lpNorm<2>();
		for (int i = 1; i < data.rows(); ++i) {
			double distance_new = (data(i, Eigen::all) - z_0).lpNorm<2>();
			if (distance_new > max_dist_d) {
				max_dist_d = distance_new;
			}
		}
		//Tree depth
		// the quotient is not finite when all points coincide, and converting such a value to
		// an int is undefined behaviour, so the depth is determined before the conversion
		double tree_depth = std::ceil(std::log2(max_dist_d / eps));
		int L = 1;
		if (tree_depth > 1. && tree_depth < (double)std::numeric_limits<int>::max()) {
			L = (int)tree_depth;
		}
		//number of nodes
		int M_l_minus = 1;
		//radius
		double R_max = pow(2, L) * eps;
		//Initialization
		int M_l, c;
		double R_l;
		std::vector<int> all_indices(data.rows());
		std::iota(std::begin(all_indices), std::end(all_indices), 0);
		// Covert points
		std::map<int, std::vector<int>> covert_points_old;
		covert_points_old[0] = all_indices;
		std::map<int, std::vector<int>> covert_points;
		covert_points[0] = all_indices;
		std::map<int, std::vector<int>> children;
		std::map<int, std::vector<int>> R_neighbors;
		R_neighbors[0].push_back(0);
		means.resize(data.rows(), data.cols());
		int count_ip = 0;
		for (int l = 0; l < L; ++l) {
			count_ip = 0;
			means.setZero();
			//number of nodes
			M_l = 0;
			//child node index
			c = 0;
			//new radius
			R_l = R_max / pow(2, l + 1);
			children.clear();
			covert_points_old.clear();
			covert_points_old = covert_points;
			covert_points.clear();

			for (int p = 0; p < M_l_minus; ++p) {
				children[p].clear();


				do {
					if ((int)covert_points_old[p].size() == 0) {
						break;
					}
					CHECK(c < (int)means.rows());
					int v = std::uniform_int_distribution<>(0, (int)(covert_points_old[p].size()) - 1)(gen);
					int index_center_point = covert_points_old[p][v];
					means(c, Eigen::all) = data(index_center_point, Eigen::all);
					std::vector<int> indices_ball;
					data_in_ball(data, covert_points_old[p], R_l, means(c, Eigen::all), indices_ball);

					std::vector<int> intersection_vect = indices_ball;
					den_mat_t zeta_opt = data(intersection_vect, Eigen::all).colwise().mean();
					vec_t distance_to_others(children[p].size());
#pragma omp parallel for schedule(static)
					for (int i = 0; i < (int)children[p].size(); ++i) {
						distance_to_others[i] = (means(children[p][i], Eigen::all) - zeta_opt).lpNorm<2>();

					}
					if (distance_to_others.size() > 0) {
						if (distance_to_others.minCoeff() > R_l) {
							means(c, Eigen::all) = zeta_opt;
						}
					}
					else {
						means(c, Eigen::all) = zeta_opt;
					}

					// Remove Covert indices
					for (int ii = 0; ii < (int)R_neighbors[p].size(); ++ii) {
						int index_R_neighbors = R_neighbors[p][ii];
						std::vector<int> indices_ball_c;
						data_in_ball(data, covert_points_old[index_R_neighbors], R_l, means(c, Eigen::all), indices_ball_c);
						std::vector<int> diff_vect;
						std::set_difference(covert_points_old[index_R_neighbors].begin(), covert_points_old[index_R_neighbors].end(),
							indices_ball_c.begin(), indices_ball_c.end(),
							std::inserter(diff_vect, diff_vect.begin()));
						covert_points_old[index_R_neighbors] = diff_vect;
					}
					//The node is moved to the centroid of its ball above, which can lie further than 'R_l' away from
					//the point from which the node has been created. That point is covered by the node in any case,
					//and removing it explicitly makes every node remove at least one point. The number of nodes of a
					//level can thus not exceed the number of data points, which is the number of rows of 'means'
					auto center_point = std::lower_bound(covert_points_old[p].begin(), covert_points_old[p].end(), index_center_point);
					if (center_point != covert_points_old[p].end() && *center_point == index_center_point) {
						covert_points_old[p].erase(center_point);
					}


					if (children.find(p) == children.end()) {
						std::vector<int> id_c{ c };
						children.insert({ p, id_c });
					}
					else {
						children[p].push_back(c);
					}

					c += 1;
					count_ip += 1;
					M_l += 1;
				} while (covert_points_old[p].size() != 0);

			}
			// Voroni
			//'c' counts the nodes created at this level, so the valid rows of 'means' are 0,...,c-1
			den_mat_t means_c = means.topRows(c);
			CHECK(means_c.rows() > 0);
			//Assign every data point to the closest node (Voronoi cell), which is refined at the next level.
			//Parallelize over the data points (the large dimension) rather than opening a parallel region per point
			std::vector<int> closest_node(data.rows());
#pragma omp parallel for schedule(static)
			for (int ii = 0; ii < (int)data.rows(); ++ii) {
				double smallest_distance = (means_c(0, Eigen::all) - data(ii, Eigen::all)).lpNorm<2>();
				int ind_min_c = 0;
				for (int jj = 1; jj < (int)means_c.rows(); ++jj) {
					double distance = (means_c(jj, Eigen::all) - data(ii, Eigen::all)).lpNorm<2>();
					if (distance < smallest_distance) {
						smallest_distance = distance;
						ind_min_c = jj;
					}
				}
				closest_node[ii] = ind_min_c;
			}
			//Insert serially with increasing 'ii' so that every 'covert_points' entry stays sorted
			//('std::set_difference' above requires sorted input ranges)
			for (int ii = 0; ii < (int)data.rows(); ++ii) {
				covert_points[closest_node[ii]].push_back(ii);
			}
			R_neighbors.clear();
			// R_neighbors
			for (int jj = 0; jj < means_c.rows(); ++jj) {
				for (int ii = 0; ii < means_c.rows(); ++ii) {
					double distance_btw_childs = (means_c(jj, Eigen::all) - means_c(ii, Eigen::all)).lpNorm<2>();
					if (distance_btw_childs <= 4 * (1 - 1 / pow(2, L - l)) * R_l) {
						R_neighbors[jj].push_back(ii);
					}
				}
			}
			M_l_minus = M_l;
		}
		means.conservativeResize(count_ip, means.cols());
	}//end CoverTree

	void DetermineUniqueDuplicateCoordsFast(const den_mat_t& coords,
		data_size_t num_data,
		std::vector<int>& uniques,
		std::vector<int>& unique_idx) {
		CHECK((data_size_t)coords.rows() == num_data);
		unique_idx = std::vector<int>(num_data);
		double EPSILON_NUMBERS_SQUARE = EPSILON_NUMBERS * EPSILON_NUMBERS;
		// The points are sorted by a weighted sum of their coordinates, and duplicates are searched among the points whose weighted
		//	sums are close. The weights differ among the coordinates, since distinct points often have the same unweighted sum (e.g.,
		//	on a grid or on a line with x_1 + x_2 = const), and every point would then be compared with all of them. Two points at a
		//	distance below EPSILON_NUMBERS have weighted sums that differ by less than 2 * sqrt(d) * EPSILON_NUMBERS (weights in [1, 2))
		const int dim_coords = (int)coords.cols();
		std::vector<double> weights(dim_coords);
		for (int ic = 0; ic < dim_coords; ++ic) {
			weights[ic] = 1. + std::fmod((ic + 1) * 0.6180339887498949, 1.);
		}
		const double window_distance = 2. * std::sqrt((double)dim_coords) * EPSILON_NUMBERS;
		// The sums are calculated from the differences to the smallest coordinates: the window below grows with the sums, and it would
		//	contain many distinct points for coordinates with a large offset
		const vec_t min_coords = coords.colwise().minCoeff().transpose();
		std::vector<double> coords_sum(num_data);
		std::vector<int> sort_sum(num_data);
		std::vector<int> uniques_sorted;//index of unique points on sorted mean scale
#pragma omp parallel for schedule(static)
		for (int i = 0; i < num_data; ++i) {
			double weighted_sum = 0.;
			for (int ic = 0; ic < dim_coords; ++ic) {
				weighted_sum += weights[ic] * (coords.coeff(i, ic) - min_coords[ic]);
			}
			coords_sum[i] = weighted_sum;
		}
		SortIndeces<double>(coords_sum, sort_sum);
		for (int i_sort = 0; i_sort < num_data; ++i_sort) {
			//find potential duplicates in coordinates for point i (= points with same mean)
			int i_actual = sort_sum[i_sort];
			uniques_sorted.push_back(i_actual);//assume that 'i_sort' / 'i_actual' is a new unique point -> add it to 'uniques_sorted' (might be changed below)
			unique_idx[i_actual] = (int)uniques_sorted.size() - 1;//'i_sort' / 'i_actual' is a new unique point -> its index stored in 'unique_idx' is its position in 'uniques_sorted', i.e., the last position of 'uniques_sorted' 
			int j_sort;
			//check for potential duplicates: find all points whose 'coords_sum' value is within the window of the one of 'i_actual'
			//	(the window also covers the rounding errors of the weighted sums)
			const double window_i = window_distance + EPSILON_NUMBERS * std::max(1., std::abs(coords_sum[i_actual]));
			for (j_sort = i_sort + 1; j_sort < num_data; ++j_sort) {
				if (coords_sum[sort_sum[j_sort]] - coords_sum[i_actual] > window_i) {
					break;//the loop end when 'j_sort' > 'i_sort' is for sure not a duplicate
				}
			}
			j_sort--;//'j_sort' = index of last potential duplicate with i_sort
			//identify true duplicates among potential duplicates
			if (j_sort > i_sort) {//more than one potential duplicates
				std::vector<int> uniques_i = std::vector<int>();//index of "local" unique points among the potential duplicates (i_sort,...,j_sort) - i_sort = (0,...,j_sort - i_sort) , length(uniques_i) = number of unique "local" points among (i_sort,...,j_sort) - i_sort
				uniques_i.push_back(0);//'i_sort' / '0' is the first "local" unique point
				std::vector<int> index_data_uniques(j_sort - i_sort + 1);//index that linkes every "local" unique point in 'uniques_i' to a "global" unique point in 'uniques_sorted'
				index_data_uniques[0] = (int)uniques_sorted.size() - 1; // the first "local" unique point is the last one added to 'uniques_sorted'
				for (int jj = 1; jj < (j_sort - i_sort + 1); ++jj) {//loop over all potential duplicates and check whether they are true duplicates
					int jj_actual = sort_sum[i_sort + jj];
					bool is_duplicate = false;
					//check whether 'jj' / 'jj_actual' is a duplicate by comparing it to all true unique points in 'uniques_i'
					for (int ind_uniques_i = 0; ind_uniques_i < (int)uniques_i.size(); ++ind_uniques_i) {
						int ii_actual = sort_sum[i_sort + uniques_i[ind_uniques_i]];
						if ((coords.row(ii_actual) - coords.row(jj_actual)).squaredNorm() < EPSILON_NUMBERS_SQUARE) {
							//make sure that the first appearance of a coordinate is chosen: -> if jj_actual < ii_actual switch them
							if (jj_actual < ii_actual) {
								uniques_sorted[index_data_uniques[uniques_i[ind_uniques_i]]] = jj_actual;
								index_data_uniques[jj] = index_data_uniques[uniques_i[ind_uniques_i]];//the new "local" unique point 'jj' obtains the same index as the one that is replaces ('uniques_i[ind_uniques_i]')
								uniques_i[ind_uniques_i] = jj;//'ind_uniques_i' now longer a unique point but rather 'jj'
							}
							unique_idx[jj_actual] = index_data_uniques[uniques_i[ind_uniques_i]];
							is_duplicate = true;
							break;
						}
					}
					if (!is_duplicate) {
						uniques_i.push_back(jj);
						uniques_sorted.push_back(jj_actual);
						unique_idx[jj_actual] = (int)uniques_sorted.size() - 1;
						index_data_uniques[jj] = (int)uniques_sorted.size() -1 ;
					}
				}
				i_sort = j_sort;
			}//end j_sort > i_sort)
		}
		// sort indices again
		std::vector<int> order_uniques(uniques_sorted.size());
		SortIndeces<int>(uniques_sorted, order_uniques);
		std::vector<int> inv_order_uniques(uniques_sorted.size());
		uniques = std::vector<int>(uniques_sorted.size());
#pragma omp parallel for schedule(static)
		for (int i = 0; i < (int)uniques_sorted.size(); ++i) {
			inv_order_uniques[order_uniques[i]] = i;
			uniques[i] = uniques_sorted[order_uniques[i]];
		}
#pragma omp parallel for schedule(static)
		for (int i = 0; i < num_data; ++i) {
			unique_idx[i] = inv_order_uniques[unique_idx[i]];
		}
	}//end DetermineUniqueDuplicateCoordsFast

	double ProjectCoordinatesNeighborSearch(const den_mat_t& coords,
		bool allow_principal_direction,
		std::vector<double>& projections) {
		const int num_data = (int)coords.rows();
		const int dim_coords = (int)coords.cols();
		projections.resize(num_data);
#pragma omp parallel for schedule(static)
		for (int i = 0; i < num_data; ++i) {
			projections[i] = coords(i, Eigen::all).sum();
		}
		// Above this dimension, the eigendecomposition of the covariance matrix of the points is not calculated
		const int max_dim_principal_direction = 1000;
		if (!allow_principal_direction || dim_coords < 2 || dim_coords > max_dim_principal_direction || num_data < 3) {
			return (double)dim_coords;
		}
		// The variance of the projections on the unit vector (1, ..., 1) / sqrt(d) is compared with the one on the first principal
		//	direction, i.e., the largest eigenvalue of the covariance matrix C of the points, which is at most trace(C). The
		//	eigendecomposition is thus only needed if the former is small compared with trace(C). The calculations are sequential such
		//	that the decision does not depend on the number of threads
		vec_t mean = vec_t::Zero(dim_coords);
		double mean_sum = 0.;
		for (int i = 0; i < num_data; ++i) {
			mean += coords.row(i).transpose();
			mean_sum += projections[i];
		}
		mean /= num_data;
		mean_sum /= num_data;
		double var_sum = 0., trace_cov = 0.;
		for (int i = 0; i < num_data; ++i) {
			var_sum += (projections[i] - mean_sum) * (projections[i] - mean_sum);
			trace_cov += (coords.row(i).transpose() - mean).squaredNorm();
		}
		var_sum /= ((double)num_data * dim_coords);
		trace_cov /= num_data;
		const double min_rel_var_sum = 0.1;
		if (!(trace_cov > 0.) || var_sum >= min_rel_var_sum * trace_cov) {
			return (double)dim_coords;
		}
		den_mat_t cov = den_mat_t::Zero(dim_coords, dim_coords);
		vec_t centered(dim_coords);
		for (int i = 0; i < num_data; ++i) {
			centered = coords.row(i).transpose() - mean;
			for (int c2 = 0; c2 < dim_coords; ++c2) {
				for (int c1 = c2; c1 < dim_coords; ++c1) {
					cov(c1, c2) += centered[c1] * centered[c2];
				}
			}
		}
		cov /= num_data;
		Eigen::SelfAdjointEigenSolver<den_mat_t> eigen_solver(cov);//only the lower triangle is used
		if (eigen_solver.info() != Eigen::Success) {
			return (double)dim_coords;
		}
		const double var_largest = eigen_solver.eigenvalues()[dim_coords - 1];
		if (var_sum >= min_rel_var_sum * var_largest) {
			return (double)dim_coords;
		}
		vec_t direction = eigen_solver.eigenvectors().col(dim_coords - 1);
		int ind_max;
		direction.cwiseAbs().maxCoeff(&ind_max);
		if (direction[ind_max] < 0.) {
			direction = -direction;
		}
#pragma omp parallel for schedule(static)
		for (int i = 0; i < num_data; ++i) {
			double projection = 0.;
			for (int c = 0; c < dim_coords; ++c) {
				projection += coords.coeff(i, c) * direction[c];
			}
			projections[i] = projection;
		}
		return 1.;
	}//end ProjectCoordinatesNeighborSearch

}  // namespace GPBoost
