/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#include <GPBoost/Vecchia_utils.h>
#include <GPBoost/utils.h>
#include <GPBoost/phase_timer.h>
#include <GPBoost/operator_export.h>
#include <GPBoost/GP_utils.h>
#include <GPBoost/CG_utils.h>
#include <GPBoost/kd_tree.h>
#include <GPBoost/gpu_operation_counts.h>
#include <cmath>
#include <algorithm> // copy
#include <numeric> // std::iota
#include <limits> // std::numeric_limits
#include <atomic> // std::atomic
#include <memory> // std::unique_ptr
#include <LightGBM/utils/log.h>
using LightGBM::Log;

#ifdef USE_CUDA_GP
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <cusolverDn.h>
#endif

namespace GPBoost {

	void distances_funct(const int& coord_ind_i,
		const std::vector<int>& coords_ind_j,
		const den_mat_t& coords,
		const vec_t& corr_diag,
		const ColumnBlocksView& chol_ip_cross_cov,
		std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_vecchia_cluster_i,
		vec_t& distances,
		string_t dist_function,
		bool distances_saved) {

		if (dist_function == "residual_correlation_FSA") {
			vec_t pp_node(coords_ind_j.size());
			vec_t chol_ip_cross_cov_sample = chol_ip_cross_cov.col(coord_ind_i);
#pragma omp parallel for schedule(static)
			for (int j = 0; j < pp_node.size(); j++) {
				pp_node[j] = chol_ip_cross_cov.col(coords_ind_j[j]).dot(chol_ip_cross_cov_sample);
			}
			den_mat_t corr_mat, coords_i, coords_j;
			std::vector<den_mat_t> dummy_mat_grad;
			coords_i = coords(coord_ind_i, Eigen::all);
			coords_j = coords(coords_ind_j, Eigen::all);
			den_mat_t dist_ij;
			if (distances_saved) {
				dist_ij.resize(coords_ind_j.size(), 1);
#pragma omp parallel for schedule(static)
				for (int j = 0; j < (int)coords_ind_j.size(); j++) {
					dist_ij.coeffRef(j, 0) = (coords_j(j, Eigen::all) - coords_i).lpNorm<2>();
				}
			}
			std::vector<int> calc_grad_index_dummy;
			re_comps_vecchia_cluster_i[0]->CalcSigmaAndSigmaGradVecchia(dist_ij, coords_i, coords_j,
				corr_mat, dummy_mat_grad.data(), false, true, 1., false, calc_grad_index_dummy);
			double corr_diag_sample = corr_diag(coord_ind_i);
#pragma omp parallel for schedule(static)
			for (int j = 0; j < (int)coords_ind_j.size(); j++) {
				distances[j] = CorrelationDistance(corr_mat.data()[j] - pp_node[j], corr_diag_sample, corr_diag[coords_ind_j[j]]);
			}
		}
		else if (dist_function == "correlation_Vecchia") {
			den_mat_t corr_mat, coords_i, coords_j;
			std::vector<den_mat_t> dummy_mat_grad;
			coords_i = coords(coord_ind_i, Eigen::all);
			coords_j = coords(coords_ind_j, Eigen::all);
			den_mat_t dist_ij;
			if (distances_saved) {
				dist_ij.resize(coords_ind_j.size(), 1);
#pragma omp parallel for schedule(static)
				for (int j = 0; j < (int)coords_ind_j.size(); j++) {
					dist_ij.coeffRef(j, 0) = (coords_j(j, Eigen::all) - coords_i).lpNorm<2>();
				}
			}
			std::vector<int> calc_grad_index_dummy;
			re_comps_vecchia_cluster_i[0]->CalcSigmaAndSigmaGradVecchia(dist_ij, coords_i, coords_j,
				corr_mat, dummy_mat_grad.data(), false, true, 1., false, calc_grad_index_dummy);
			double corr_diag_sample = corr_diag(coord_ind_i);
#pragma omp parallel for schedule(static)
			for (int j = 0; j < (int)coords_ind_j.size(); j++) {
				distances[j] = CorrelationDistance(corr_mat.data()[j], corr_diag_sample, corr_diag[coords_ind_j[j]]);
			}
		}
		else {
			Log::REFatal("distances_funct: dist_function = '%s' is not supported ", dist_function.c_str());
		}
	}

	/*!
	* \brief Chunk size of a dynamic schedule over the neighbor searches of 'num_points' points: at most 'max_chunk_size' to keep
	*		the scheduling overhead small, and at least 16 chunks per thread, such that the threads finish at about the same
	*		time also for a few points with expensive searches (e.g., predictions for a few points with many training points)
	*/
	static int NeighborSearchChunkSize(int num_points,
		int max_chunk_size) {
		int num_threads = 1;
#ifdef _OPENMP
		num_threads = omp_get_max_threads();
#endif
		return std::max(1, std::min(max_chunk_size, num_points / (16 * num_threads)));
	}

	/*!
	* \brief Saves the distances of point i to its neighbors if 'save_distances' and checks them for duplicate coordinates if
	*		'check_has_duplicates'
	*/
	static void SaveDistancesToNeighbors(const den_mat_t& coords,
		int i,
		int start_at,
		const std::vector<std::vector<int>>& neighbors,
		int num_neighbors,
		bool save_distances,
		std::vector<den_mat_t>& dist_obs_neighbors,
		bool check_has_duplicates,
		std::atomic<bool>& has_duplicates) {
		if (save_distances) {
			dist_obs_neighbors[i - start_at].resize(num_neighbors, 1);
		}
		for (int j = 0; j < num_neighbors; ++j) {
			const double dij = (coords(i, Eigen::all) - coords(neighbors[i - start_at][j], Eigen::all)).lpNorm<2>();
			if (save_distances) {
				dist_obs_neighbors[i - start_at](j, 0) = dij;
			}
			if (check_has_duplicates && !has_duplicates && dij < EPSILON_NUMBERS) {
				has_duplicates = true;
			}
		}
	}//end SaveDistancesToNeighbors

	/*!
	* \brief Neighbors with the largest correlations of the points first_i, ..., num_data - 1 among the points j < min(i, num_candidates),
	*		searched with k-d trees. For a covariance function with 'HasCovarianceRangeBox', one tree over the coordinates (with the
	*		split coordinates of 'NeighborSearchCoordinateScales') is searched with an upper bound of the correlations of the points
	*		in a box. For an 'ar1_mf_' covariance function whose absolute correlation decreases with the spatial distance for every
	*		pair of fidelity levels, the neighbors are among the 'num_neighbors' nearest points in space of every fidelity level.
	*		The neighbors are sorted by increasing correlation distance (see 'CorrelationDistance') and, for equal distances, by
	*		increasing index
	*/
	static void FindCorrelationNeighborsKdTree(const den_mat_t& coords,
		int num_data,
		int num_neighbors,
		int first_i,
		int num_candidates,
		const vec_t& corr_diag,
		const ColumnBlocksView& chol_ip_cross_cov,
		std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_vecchia_cluster_i,
		int start_at,
		bool save_distances,
		std::vector<std::vector<int>>& neighbors,
		std::vector<den_mat_t>& dist_obs_neighbors,
		bool check_has_duplicates,
		std::atomic<bool>& has_duplicates) {
		const std::shared_ptr<RECompGP<den_mat_t>>& re_comp = re_comps_vecchia_cluster_i[0];
		const int dim_coords = (int)coords.cols();
		const int chunk_size = NeighborSearchChunkSize(num_data - first_i, 64);
		if (re_comp->HasCovarianceRangeBox()) {
			// the coordinates in which the covariance function calculates distances
			const den_mat_t* coords_cov = &coords;
			den_mat_t coords_scaled;
			if (re_comp->UseScaledCoordinates()) {
				re_comp->ScaleCoordinates(re_comp->CovPars(), coords, coords_scaled);
				coords_cov = &coords_scaled;
			}
			const int dim_cov = (int)coords_cov->cols();
			std::vector<double> coords_row_major((size_t)num_candidates * dim_cov);
#pragma omp parallel for schedule(static)
			for (int j = 0; j < num_candidates; ++j) {
				for (int k = 0; k < dim_cov; ++k) {
					coords_row_major[(size_t)j * dim_cov + k] = coords_cov->coeff(j, k);
				}
			}
			const std::vector<double> split_scales = re_comp->NeighborSearchCoordinateScales(dim_cov);
			const KdTree tree(coords_row_major.data(), num_candidates, dim_cov, nullptr, split_scales.empty() ? nullptr : split_scales.data());
			// smallest positive variance of a candidate, for the upper bounds of the correlations
			double var_min = std::numeric_limits<double>::infinity();
			for (int j = 0; j < num_candidates; ++j) {
				if (corr_diag[j] > 0.) {
					var_min = std::min(var_min, corr_diag[j]);
				}
			}
			// The upper bound of the covariance and the covariance of a point are calculated with different operations of pow and exp,
			//	whose results can differ in the last digits
			const double relative_slack = 1e-10;
#pragma omp parallel
			{
				vec_t coords_i(dim_cov);
				vec_t coords_j(dim_cov);
				std::vector<double> scores(num_neighbors);
#pragma omp for schedule(dynamic, chunk_size)
				for (int i = first_i; i < num_data; ++i) {
					coords_i = coords_cov->row(i).transpose();
					auto point_score = [&](const double* point, int j) {
						for (int k = 0; k < dim_cov; ++k) {
							coords_j[k] = point[k];
						}
						return CorrelationDistance(re_comp->CovarianceOfCoordinates(coords_i, coords_j), corr_diag[i], corr_diag[j]);
					};
					auto box_bound = [&](const double* lower, const double* upper) {
						const double corr_upper = re_comp->AbsoluteCovarianceUpperBoundBox(coords_i.data(), lower, upper, dim_cov) /
							std::sqrt(corr_diag[i] * var_min) * (1. + relative_slack);
						return std::sqrt(std::max(0., 1. - corr_upper));
					};
					tree.FindSmallestScores(std::min(i, num_candidates), num_neighbors, point_score, box_bound,
						neighbors[i - start_at].data(), scores.data());
					SaveDistancesToNeighbors(coords, i, start_at, neighbors, num_neighbors, save_distances, dist_obs_neighbors,
						check_has_duplicates, has_duplicates);
				}
			}
		}
		else {
			// One tree over the spatial coordinates for every fidelity level, which is the last coordinate (0 or 1)
			const int dim_space = dim_coords - 1;
			std::vector<int> point_indices[2];
			std::vector<double> coords_level[2];
			for (int j = 0; j < num_candidates; ++j) {
				int level = 0;
				if (coords(j, dim_space) > 0.5) {
					level = 1;
				}
				point_indices[level].push_back(j);
				for (int k = 0; k < dim_space; ++k) {
					coords_level[level].push_back(coords(j, k));
				}
			}
			std::vector<std::unique_ptr<KdTree>> trees;
			for (int level = 0; level < 2; ++level) {
				if (!point_indices[level].empty()) {
					trees.emplace_back(new KdTree(coords_level[level].data(), (int)point_indices[level].size(), dim_space,
						point_indices[level].data()));
				}
			}
#pragma omp parallel
			{
				std::vector<double> query(dim_space);
				std::vector<int> nearest(num_neighbors);
				std::vector<double> squared_distances(num_neighbors);
				std::vector<double> scores(num_neighbors);
				std::vector<int> candidates;
				vec_t dist_candidates;
#pragma omp for schedule(dynamic, chunk_size)
				for (int i = first_i; i < num_data; ++i) {
					for (int k = 0; k < dim_space; ++k) {
						query[k] = coords(i, k);
					}
					candidates.clear();
					for (const std::unique_ptr<KdTree>& tree : trees) {
						tree->FindNearestNeighbors(query.data(), std::min(i, num_candidates), num_neighbors, nearest.data(), squared_distances.data());
						for (const int j : nearest) {
							if (j != std::numeric_limits<int>::max()) {
								candidates.push_back(j);
							}
						}
					}
					dist_candidates.resize(candidates.size());
					distances_funct(i, candidates, coords, corr_diag, chol_ip_cross_cov, re_comps_vecchia_cluster_i, dist_candidates,
						"correlation_Vecchia", save_distances);
					int* neighbors_i = neighbors[i - start_at].data();
					for (int t = 0; t < num_neighbors; ++t) {
						neighbors_i[t] = std::numeric_limits<int>::max();
						scores[t] = std::numeric_limits<double>::infinity();
					}
					for (int c = 0; c < (int)candidates.size(); ++c) {
						InsertNeighbor(dist_candidates[c], candidates[c], num_neighbors, neighbors_i, scores.data());
					}
					SaveDistancesToNeighbors(coords, i, start_at, neighbors, num_neighbors, save_distances, dist_obs_neighbors,
						check_has_duplicates, has_duplicates);
				}
			}
		}
	}//end FindCorrelationNeighborsKdTree

	// Cover trees for the correlation-based neighbor search, not used: their searches compare about half of all pairs of points
	//	for all data sizes and numbers of threads that were measured, and 'FindCorrelationNeighborsBruteForce' is faster
//	/*!
//	* \brief Construct Cover Tree
//	* \param coords_mat Coordinates
//	* \param chol_ip_cross_cov inverse of Cholesky factor of inducing point matrix times cross covariance: Sigma_ip^-1/2 Sigma_cross_cov
//	* \param corr_diag The diagonal of Sigma - Sigma_nm Sigma_m^(-1) Sigma_mn
//	* \param start Start index
//	* \param re_comps_vecchia_cluster_i Container that collects the individual component models
//	* \param[out] cover_tree
//	* \param[out] level depth of tree
//	* \param distances_saved
//	* \param dist_function distance function
//	*/
//	void CoverTree_kNN(const den_mat_t& coords_mat,
//		const ColumnBlocksView& chol_ip_cross_cov,
//		const vec_t& corr_diag,
//		const int start,
//		std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_vecchia_cluster_i,
//		std::map<int, std::vector<int>>& cover_tree,
//		int& level,
//		bool distances_saved,
//		string_t dist_function) {
//		const den_mat_t& coords = coords_mat;
//		// Distances already computed
//		std::shared_ptr<RECompGP<den_mat_t>> re_comp = std::dynamic_pointer_cast<RECompGP<den_mat_t>>(re_comps_vecchia_cluster_i[0]);
//		//Select data point with index 0 as root
//		int root = start;
//		cover_tree.insert({ -1, { root } });
//		//max_dist of root
//		double R_max = 1.;
//		double R_l;
//		// Initialize
//		std::vector<int> all_indices(coords.rows() - 1);
//		std::iota(std::begin(all_indices), std::end(all_indices), 1);
//		std::map<int, std::vector<int>> covert_points_old;
//		covert_points_old[0] = all_indices;
//		level = 0;
//		double base = 2.;
//		while ((int)(cover_tree.size() - 1) != (int)(coords.rows())) {
//			level += 1;
//			R_l = R_max / std::pow(base, level);
//			std::map<int, std::vector<int>> covert_points;
//			for (const auto& key_covert_points_old_i : covert_points_old) {
//				int key = key_covert_points_old_i.first;
//				std::vector<int> covert_points_old_i = key_covert_points_old_i.second;
//				// sample new node
//				bool not_all_covered = covert_points_old_i.size() > 0;
//				cover_tree.insert({ key + start, { key + start } });
//				while (not_all_covered) {
//					int sample_ind = covert_points_old_i[0];
//					cover_tree[key + start].push_back(sample_ind + start);
//					// new covered points per node
//					std::vector<int> covert_points_old_i_up;
//					for (int j : covert_points_old_i) {
//						if (j > sample_ind) {
//							covert_points_old_i_up.push_back(j);
//						}
//					}
//					vec_t dist_vect((int)covert_points_old_i_up.size());
//					if ((int)covert_points_old_i_up.size() > 0) {
//						distances_funct(sample_ind, covert_points_old_i_up, coords, corr_diag, chol_ip_cross_cov,
//							re_comps_vecchia_cluster_i, dist_vect, dist_function, distances_saved);
//					}
//					for (int j = 0; j < (int)dist_vect.size(); j++) {
//						if (dist_vect[j] <= R_l) {
//							if (covert_points.find(sample_ind) == covert_points.end()) {
//								covert_points.insert({ sample_ind, { covert_points_old_i_up[j] } });
//							}
//							else {
//								covert_points[sample_ind].push_back(covert_points_old_i_up[j]);
//							}
//						}
//					}
//					std::vector<int> covert_points_vect = covert_points[sample_ind];
//					covert_points_old_i.erase(covert_points_old_i.begin());
//					std::vector<int> diff_vect;
//					std::set_difference(covert_points_old_i.begin(), covert_points_old_i.end(),
//						covert_points_vect.begin(), covert_points_vect.end(),
//						std::inserter(diff_vect, diff_vect.begin()));
//					covert_points_old_i = diff_vect;
//					not_all_covered = covert_points_old_i.size() > 0;
//				}
//			}
//			covert_points_old.clear();
//			covert_points_old = covert_points;
//		}
//	}//end CoverTree_kNN
//
//	/*!
//	* \brief Find kNN
//	* \param i Index
//	* \param k number of neighbors
//	* \param levels depth of tree
//	* \param distances_saved
//	* \param coord Coordinates
//	* \param chol_ip_cross_cov inverse of Cholesky factor of inducing point matrix times cross covariance: Sigma_ip^-1/2 Sigma_cross_cov
//	* \param corr_diag The diagonal of Sigma - Sigma_nm Sigma_m^(-1) Sigma_mn
//	* \param re_comps_vecchia_cluster_i Container that collects the individual component models
//	* \param[out] neighbors_i
//	* \param[out] dist_of_neighbors_i
//	* \param cover_tree
//	* \param dist_function distance function
//	* \param first_candidate First index of the points in the tree
//	* \param end_candidates One past the last index of the points in the tree. The neighbors are searched among the points
//	*		of the tree with indices smaller than 'i', also if the search in the tree is replaced by a brute-force search
//	*/
//	void find_kNN_CoverTree(const int i,
//		const int k,
//		const int levels,
//		const bool distances_saved,
//		const den_mat_t& coords,
//		const ColumnBlocksView& chol_ip_cross_cov,
//		const vec_t& corr_diag,
//		std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_vecchia_cluster_i,
//		std::vector<int>& neighbors_i,
//		std::vector<double>& dist_of_neighbors_i,
//		const std::map<int, std::vector<int>>& cover_tree,
//		string_t dist_function,
//		int first_candidate,
//		int end_candidates) {
//		// Initialize distance and help matrices
//		// query point
//		den_mat_t coords_i = coords(i, Eigen::all);
//		// Initialize vectors
//		int root = cover_tree.at(-1)[0];
//		std::vector<int> Q;
//		std::vector<double> Q_dist;
//		std::vector<int> diff_rev = { root };
//		// threshold distance
//		double max_dist = 1.;
//		double dist_k_Q_cor = max_dist;
//		bool early_stop = false;
//		int k_scaled = k;
//		int Q_before_size = 1;
//		double base = 2.;
//		for (int ii = 1; ii < levels; ii++) {
//			// build set of children
//			std::vector<int> diff_rev_interim;
//			if (ii == 1) {
//				Q.push_back(root);
//				diff_rev_interim.push_back(root);
//			}
//			for (int j : diff_rev) {
//				for (int jj : cover_tree.at(j)) {
//					if (jj < i) {
//						if (jj != j) {
//							Q.push_back(jj);
//							diff_rev_interim.push_back(jj);
//						}
//					}
//					else {
//						break;
//					}
//				}
//			}
//			diff_rev.clear();
//			early_stop = diff_rev_interim.size() == 0 || ii == (levels - 1);
//			if ((int)diff_rev_interim.size() > 0) {
//				vec_t dist_vect_interim(diff_rev_interim.size());
//				distances_funct(i, diff_rev_interim, coords, corr_diag, chol_ip_cross_cov,
//					re_comps_vecchia_cluster_i, dist_vect_interim, dist_function, distances_saved);
//				int dist_vect_interim_size = (int)(dist_vect_interim.size());
//				for (int j = 0; j < dist_vect_interim_size; j++) {
//					Q_dist.push_back(dist_vect_interim[j]);
//				}
//			}
//			// Find k-th smallest element
//			if (ii > 1) {
//				if ((int)Q_dist.size() < k_scaled) {
//					dist_k_Q_cor = *std::max_element(Q_dist.begin(), Q_dist.end());
//				}
//				else {
//					std::vector<double> Q_dist_interim(Q_dist.begin(), Q_dist.end());
//					std::nth_element(Q_dist_interim.begin(), Q_dist_interim.begin() + k_scaled - 1, Q_dist_interim.end());
//					dist_k_Q_cor = Q_dist_interim[k_scaled - 1];
//				}
//				dist_k_Q_cor += 1 / std::pow(base, ii - 1);
//			}
//			int count = 0;
//			if (dist_k_Q_cor >= max_dist) {
//				if (!early_stop) {
//					diff_rev = diff_rev_interim;
//					if (ii == 1) {
//						diff_rev.erase(diff_rev.begin());
//					}
//				}
//			}
//			else {
//				std::vector<double> Q_dist_interim;
//				std::vector<int> Q_interim;
//				auto xi = Q_dist.begin();
//				auto yi = Q.begin();
//				while (xi != Q_dist.end() && yi != Q.end()) {
//					if ((double)*xi <= dist_k_Q_cor) {
//						Q_dist_interim.push_back((double)*xi);
//						Q_interim.push_back((int)*yi);
//						if (count >= Q_before_size) {
//							diff_rev.push_back(*yi);
//						}
//					}
//					count += 1;
//					++xi;
//					++yi;
//				}
//				Q.clear();
//				Q_dist.clear();
//				Q = Q_interim;
//				Q_dist = Q_dist_interim;
//			}
//			Q_before_size = (int)Q.size();
//			if (early_stop) {
//				break;
//			}
//		}
//		std::vector<double> nn_dist(k);
//		if (Q_before_size >= k) {
//#pragma omp parallel for schedule(static)
//			for (int j = 0; j < k; ++j) {
//				nn_dist[j] = std::numeric_limits<double>::infinity();
//			}
//			for (int jj = 0; jj < Q_before_size; ++jj) {
//				if (Q_dist[jj] < nn_dist[k - 1]) {
//					nn_dist[k - 1] = Q_dist[jj];
//					neighbors_i[k - 1] = Q[jj];
//					SortVectorsIncreasing<double>(nn_dist.data(), neighbors_i.data(), k);
//				}
//			}
//		}
//		else {
//			// brute-force search among the points of the tree that precede 'i'
//			std::vector<int> candidates(std::max(0, std::min(i, end_candidates) - first_candidate));
//			std::iota(candidates.begin(), candidates.end(), first_candidate);
//			vec_t dist_vect(candidates.size());
//			if (!candidates.empty()) {
//				distances_funct(i, candidates, coords, corr_diag, chol_ip_cross_cov,
//					re_comps_vecchia_cluster_i, dist_vect, dist_function, distances_saved);
//			}
//			for (int j = 0; j < k; ++j) {
//				nn_dist[j] = std::numeric_limits<double>::infinity();
//			}
//			for (int jj = 0; jj < (int)candidates.size(); ++jj) {
//				if (dist_vect[jj] < nn_dist[k - 1]) {
//					nn_dist[k - 1] = dist_vect[jj];
//					neighbors_i[k - 1] = candidates[jj];
//					SortVectorsIncreasing<double>(nn_dist.data(), neighbors_i.data(), k);
//				}
//			}
//		}
//		dist_of_neighbors_i = nn_dist;
//	}//end find_kNN_CoverTree
//
//	// Search with the cover trees in 'find_nearest_neighbors_Vecchia_FSA_fast' for the points from 'brute_force_threshold' on
//				if (brute_force_threshold < num_data) {
//					// Build cover trees: the candidate neighbors are split into segments of at least 'min_segment_size'
//					//	points with one tree per segment, which are built in parallel
//					std::vector<double> dist_dummy;
//					const int num_candidates = (prediction && !cond_on_all) ? num_data_obs : num_data;
//					const int min_segment_size = std::max(1000, num_neighbors);
//					int num_threads;
//#ifdef _OPENMP
//					num_threads = omp_get_max_threads();
//#else
//					num_threads = 1;
//#endif
//					const int num_trees = std::max(1, std::min(num_threads, num_candidates / min_segment_size));
//					std::vector<std::map<int, std::vector<int>>> cover_trees(num_trees);
//					std::vector<int> levels_trees(num_trees);
//					std::vector<int> segment_start(num_trees + 1);
//					for (int t = 0; t <= num_trees; ++t) {
//						segment_start[t] = (int)(((int64_t)t * num_candidates) / num_trees);
//					}
//#pragma omp parallel for schedule(dynamic)
//					for (int t = 0; t < num_trees; ++t) {
//						const int segment_length = segment_start[t + 1] - segment_start[t];
//						const ColumnBlocksView chol_ip_cross_cov_sub = (dist_function == "residual_correlation_FSA") ?
//							chol_ip_cross_cov.MiddleCols(segment_start[t], segment_length) : chol_ip_cross_cov.MiddleCols(0, 0);
//						CoverTree_kNN(coords.middleRows(segment_start[t], segment_length), chol_ip_cross_cov_sub,
//							corr_diag.segment(segment_start[t], segment_length), segment_start[t], re_comps_vecchia_cluster_i, cover_trees[t],
//							levels_trees[t], save_distances, dist_function);
//					}
//#pragma omp parallel for schedule(dynamic)
//					for (int i = brute_force_threshold; i < num_data; ++i) {
//						if (num_trees > 1) {
//							std::map<int, std::vector<int>> neighbors_per_tree;
//							std::map<int, std::vector<double>> dist_of_neighbors_per_tree;
//							for (int ii = 0; ii < num_trees; ++ii) {
//								if (segment_start[ii] >= i) {
//									break;
//								}
//								neighbors_per_tree[ii] = neighbors[i - start_at];
//								dist_of_neighbors_per_tree[ii] = dist_dummy;
//							}
//							for (int ii = 0; ii < (int)neighbors_per_tree.size(); ++ii) {
//								if ((segment_start[ii] + num_neighbors) < i) {
//									find_kNN_CoverTree(i, num_neighbors, levels_trees[ii], save_distances, coords, chol_ip_cross_cov,
//										corr_diag, re_comps_vecchia_cluster_i, neighbors_per_tree[ii], dist_of_neighbors_per_tree[ii], cover_trees[ii], dist_function,
//										segment_start[ii], segment_start[ii + 1]);
//								}
//								else if (segment_start[ii] < i) {
//									vec_t dist_vect(1);
//									int size_smaller_k = std::min(i - segment_start[ii], num_neighbors);
//									dist_of_neighbors_per_tree[ii].resize(size_smaller_k);
//									neighbors_per_tree[ii].resize(size_smaller_k);
//									for (int j = 0; j < size_smaller_k; ++j) {
//										dist_of_neighbors_per_tree[ii][j] = std::numeric_limits<double>::infinity();
//									}
//									for (int jj = segment_start[ii]; jj < i; ++jj) {
//										std::vector<int> indj{ jj };
//										distances_funct(i, indj, coords, corr_diag, chol_ip_cross_cov,
//											re_comps_vecchia_cluster_i, dist_vect, dist_function, save_distances);
//										if (dist_vect[0] < dist_of_neighbors_per_tree[ii][size_smaller_k - 1]) {
//											dist_of_neighbors_per_tree[ii][size_smaller_k - 1] = dist_vect[0];
//											neighbors_per_tree[ii][size_smaller_k - 1] = jj;
//											SortVectorsIncreasing<double>(dist_of_neighbors_per_tree[ii].data(), neighbors_per_tree[ii].data(), size_smaller_k);
//										}
//									}
//								}
//							}
//							if ((int)neighbors_per_tree.size() == 1) {
//								neighbors[i - start_at] = neighbors_per_tree[0];
//							}
//							else {
//								std::set<std::tuple<double, int, int, int>> set_tuples;
//								for (int ii = 0; ii < (int)neighbors_per_tree.size(); ii++) {
//									set_tuples.insert({ dist_of_neighbors_per_tree[ii][0], ii, 0, neighbors_per_tree[ii][0] });
//								}
//								int index_of_vector;
//								int index_in_vector;
//								for (int ii = 0; ii < num_neighbors; ii++) {
//									auto it = set_tuples.begin();
//									neighbors[i - start_at][ii] = std::get<3>(*it);
//									index_of_vector = std::get<1>(*it);
//									index_in_vector = std::get<2>(*it);
//									set_tuples.erase(it);
//									if (index_in_vector < (int)dist_of_neighbors_per_tree[index_of_vector].size() - 1) {
//										set_tuples.insert({ dist_of_neighbors_per_tree[index_of_vector][index_in_vector + 1], index_of_vector, index_in_vector + 1, neighbors_per_tree[index_of_vector][index_in_vector + 1] });
//									}
//								}
//							}
//						}
//						else {
//							std::vector<double> dist_of_neighbors_i;
//							find_kNN_CoverTree(i, num_neighbors, levels_trees[0], save_distances,
//								coords, chol_ip_cross_cov, corr_diag, re_comps_vecchia_cluster_i,
//								neighbors[i - start_at], dist_of_neighbors_i, cover_trees[0], dist_function,
//								segment_start[0], segment_start[1]);
//						}
//						SaveDistancesToNeighbors(coords, i, start_at, neighbors, num_nearest_neighbors, save_distances, dist_obs_neighbors,
//							check_has_duplicates, has_duplicates);
//					}
//				}

	/*!
	* \brief Neighbors with the largest correlations, or residual correlations if 'residual_correlation', of the points
	*		i = first_i, ..., end_i - 1 among the points j < min(i, num_candidates), found by comparing every point with all its
	*		candidates (see 'CorrelationDistance'). The covariances are calculated for blocks of points, and the products of the
	*		columns of 'chol_ip_cross_cov' that are subtracted for the residual correlations as matrix products. The neighbors are
	*		sorted by increasing correlation distance and, for equal distances, by increasing index
	*/
	static void FindCorrelationNeighborsBruteForce(const den_mat_t& coords,
		int first_i,
		int end_i,
		int num_neighbors,
		int num_candidates,
		const vec_t& corr_diag,
		const ColumnBlocksView& chol_ip_cross_cov,
		bool residual_correlation,
		std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_vecchia_cluster_i,
		int start_at,
		bool save_distances,
		std::vector<std::vector<int>>& neighbors,
		std::vector<den_mat_t>& dist_obs_neighbors,
		bool check_has_duplicates,
		std::atomic<bool>& has_duplicates) {
		if (first_i >= end_i) {
			return;
		}
		const std::shared_ptr<RECompGP<den_mat_t>>& re_comp = re_comps_vecchia_cluster_i[0];
		const int num_queries = end_i - first_i;
		const int query_block_size = NeighborSearchChunkSize(num_queries, 64);
		const int num_query_blocks = (num_queries + query_block_size - 1) / query_block_size;
		const int candidate_block_size = 512;
		std::vector<den_mat_t> dummy_mat_grad;
		std::vector<int> calc_grad_index_dummy;
#pragma omp parallel
		{
			den_mat_t coords_queries;
			den_mat_t coords_candidates;
			den_mat_t dist;
			den_mat_t cov;
			den_mat_t ip_cross_cov_queries;
			den_mat_t ip_cross_cov_candidates;
			std::vector<double> scores((size_t)query_block_size * num_neighbors);
			// the later blocks have more candidates
#pragma omp for schedule(dynamic, 1)
			for (int block = 0; block < num_query_blocks; ++block) {
				const int first_query = first_i + block * query_block_size;
				const int num_block_queries = std::min(end_i - first_query, query_block_size);
				for (int t = 0; t < num_block_queries; ++t) {
					for (int k = 0; k < num_neighbors; ++k) {
						neighbors[first_query + t - start_at][k] = std::numeric_limits<int>::max();
						scores[(size_t)t * num_neighbors + k] = std::numeric_limits<double>::infinity();
					}
				}
				coords_queries = coords.middleRows(first_query, num_block_queries);
				if (residual_correlation) {
					ip_cross_cov_queries.resize(chol_ip_cross_cov.rows(), num_block_queries);
					for (int t = 0; t < num_block_queries; ++t) {
						ip_cross_cov_queries.col(t) = chol_ip_cross_cov.col(first_query + t);
					}
				}
				// the last query point of the block has the most candidates
				const int end_candidates = std::min(first_query + num_block_queries - 1, num_candidates);
				for (int first_candidate = 0; first_candidate < end_candidates; first_candidate += candidate_block_size) {
					const int num_block_candidates = std::min(end_candidates - first_candidate, candidate_block_size);
					coords_candidates = coords.middleRows(first_candidate, num_block_candidates);
					// the same distances and covariances as in 'distances_funct'
					if (save_distances) {
						dist.resize(num_block_candidates, num_block_queries);
						for (int t = 0; t < num_block_queries; ++t) {
							for (int r = 0; r < num_block_candidates; ++r) {
								dist(r, t) = (coords_candidates.row(r) - coords_queries.row(t)).lpNorm<2>();
							}
						}
					}
					re_comp->CalcSigmaAndSigmaGradVecchia(dist, coords_queries, coords_candidates, cov, dummy_mat_grad.data(),
						false, true, 1., false, calc_grad_index_dummy);
					if (residual_correlation) {
						ip_cross_cov_candidates.resize(chol_ip_cross_cov.rows(), num_block_candidates);
						for (int r = 0; r < num_block_candidates; ++r) {
							ip_cross_cov_candidates.col(r) = chol_ip_cross_cov.col(first_candidate + r);
						}
						cov.noalias() -= ip_cross_cov_candidates.transpose() * ip_cross_cov_queries;
					}
					for (int t = 0; t < num_block_queries; ++t) {
						const int i = first_query + t;
						const int end_j = std::min(first_candidate + num_block_candidates, std::min(i, num_candidates));
						for (int j = first_candidate; j < end_j; ++j) {
							const double distance = CorrelationDistance(cov(j - first_candidate, t), corr_diag[i], corr_diag[j]);
							InsertNeighbor(distance, j, num_neighbors, neighbors[i - start_at].data(), &scores[(size_t)t * num_neighbors]);
						}
					}
				}
				for (int i = first_query; i < first_query + num_block_queries; ++i) {
					SaveDistancesToNeighbors(coords, i, start_at, neighbors, num_neighbors, save_distances, dist_obs_neighbors,
						check_has_duplicates, has_duplicates);
				}
			}
		}
	}//end FindCorrelationNeighborsBruteForce

	/*!
	* \brief k-d tree over the coordinates of the candidate neighbors for the search of the neighbors with the largest residual
	*		correlations of a VIF approximation. The residual covariance of two points x and y is r(x, y) = c(x, y) - a(x)^T a(y)
	*		with the columns a(x) = L^-1 k(Z, x) of 'chol_ip_cross_cov', where L L^T is the covariance matrix of the inducing
	*		points Z (with its jitter). With the kriging weights w(x) = L^-T a(x), a(x)^T a(y) = w(x)^T k(Z, y), and every
	*		k_l(y) = c(z_l, y) lies between its smallest and largest value over the points y of a node. Together with the range
	*		of c(x, y) over the bounding box of the node, this gives an interval for the residual covariances of x and the points
	*		of the node and a lower bound of their correlation distances (see 'CorrelationDistance'). The covariance function
	*		provides the range of c(x, y) over a box, see 'CovFunction::HasCovarianceRangeBox'.
	*		The neighbors of a block of nearby points are searched together: the data of a node and of its points are loaded
	*		from memory once for all points of the block for which the node is searched. Before the search, the correlation
	*		distances of the nearest candidates in the coordinates give every point an upper bound of the distance of its last
	*		neighbor, see 'InitialThreshold'
	*/
	class ResidualCorrelationKdTree {
	public:
		/*! \brief Buffers of a thread for 'FindNeighbors' */
		struct Workspace {
			/*! \brief Kriging weights of the points of a block (columns) and their positive and negative parts */
			den_mat_t weights;
			den_mat_t weights_positive;
			den_mat_t weights_negative;
			/*! \brief Columns of 'chol_ip_cross_cov' and coordinates of the points of a block */
			den_mat_t ip_cross_cov;
			std::vector<vec_t> coords;
			vec_t coords_j;
			/*! \brief Per point of a block: residual variance, slack of the bounds, number of candidates, neighbors, scores, and
			*		initial upper bound of the score of the last neighbor */
			std::vector<double> var;
			std::vector<double> slack;
			std::vector<int> num_candidates;
			std::vector<int*> neighbors;
			std::vector<double> scores;
			std::vector<double> threshold;
			/*! \brief Nearest candidates of a point in the coordinates, their squared distances and then their scores, and the
			*		coordinates of one of them */
			std::vector<int> nearest;
			std::vector<double> nearest_scores;
			vec_t coords_nearest;
			/*! \brief Points of a block for which the root is searched and their bounds of the root */
			std::vector<int> root_points;
			std::vector<double> root_bounds;
			/*! \brief Per depth of a node: points of a block for which the node is searched and their bounds of its children */
			std::vector<std::vector<int>> active;
			std::vector<std::vector<double>> child_bounds;
			/*! \brief Numbers of evaluated candidates and of evaluated bounds of nodes, summed over the points */
			long long num_points_evaluated;
			long long num_bounds_evaluated;
		};

		/*!
		* \param coords Coordinates of all points
		* \param num_candidates The points 0, ..., num_candidates - 1 are the candidate neighbors
		* \param corr_diag Residual variances of all points
		* \param chol_ip_cross_cov L^-1 k(Z, x) for all points x
		* \param chol_fact_sigma_ip Cholesky factor L of the covariance matrix of the inducing points
		* \param re_comp Covariance function, for which 'HasCovarianceRangeBox' holds
		*/
		ResidualCorrelationKdTree(const den_mat_t& coords,
			int num_candidates,
			const vec_t& corr_diag,
			const ColumnBlocksView& chol_ip_cross_cov,
			const chol_den_mat_t& chol_fact_sigma_ip,
			const RECompGP<den_mat_t>& re_comp) : corr_diag_(corr_diag), chol_ip_cross_cov_(chol_ip_cross_cov),
			chol_ip_(chol_fact_sigma_ip.matrixLLT()), re_comp_(re_comp), num_ind_points_((int)chol_ip_cross_cov.rows()) {
			coords_ = &coords;
			if (re_comp.UseScaledCoordinates()) {
				re_comp.ScaleCoordinates(re_comp.CovPars(), coords, coords_scaled_);
				coords_ = &coords_scaled_;
			}
			dim_ = (int)coords_->cols();
			split_scales_ = re_comp.NeighborSearchCoordinateScales(dim_);
			tree_ = BuildTree(0, num_candidates);
			// Smallest positive residual variance, largest variance c(y, y) = v(y) + |a(y)|^2, and range of k(Z, y) = L a(y) over the
			//	points y of every node, for the leaves and then for the parents, which come before their children
			const int num_nodes = tree_->NumNodes();
			var_min_.resize(num_nodes);
			std::vector<double> var_max_node(num_nodes, 0.);
			cov_ip_lower_.resize(num_ind_points_, num_nodes);
			cov_ip_upper_.resize(num_ind_points_, num_nodes);
#pragma omp parallel
			{
				den_mat_t ip_cross_cov_leaf;
				den_mat_t cov_ip_leaf;
#pragma omp for schedule(dynamic)
				for (int node = 0; node < num_nodes; ++node) {
					if (!tree_->IsLeaf(node)) {
						continue;
					}
					const int* points = tree_->NodePoints(node);
					const int size = tree_->NodeSize(node);
					ip_cross_cov_leaf.resize(num_ind_points_, size);
					var_min_[node] = std::numeric_limits<double>::infinity();
					for (int t = 0; t < size; ++t) {
						ip_cross_cov_leaf.col(t) = chol_ip_cross_cov_.col(points[t]);
						if (corr_diag_[points[t]] > 0.) {
							var_min_[node] = std::min(var_min_[node], corr_diag_[points[t]]);
						}
						var_max_node[node] = std::max(var_max_node[node], corr_diag_[points[t]] + ip_cross_cov_leaf.col(t).squaredNorm());
					}
					cov_ip_leaf.noalias() = chol_ip_.triangularView<Eigen::Lower>() * ip_cross_cov_leaf;
					cov_ip_lower_.col(node) = cov_ip_leaf.rowwise().minCoeff();
					cov_ip_upper_.col(node) = cov_ip_leaf.rowwise().maxCoeff();
				}
			}
			for (int node = num_nodes - 1; node >= 0; --node) {
				if (!tree_->IsLeaf(node)) {
					const int left = tree_->LeftChild(node);
					const int right = tree_->RightChild(node);
					var_min_[node] = std::min(var_min_[left], var_min_[right]);
					var_max_node[node] = std::max(var_max_node[left], var_max_node[right]);
					cov_ip_lower_.col(node) = cov_ip_lower_.col(left).cwiseMin(cov_ip_lower_.col(right));
					cov_ip_upper_.col(node) = cov_ip_upper_.col(left).cwiseMax(cov_ip_upper_.col(right));
				}
			}
			// Largest variance of a candidate and of an inducing point (with its jitter)
			var_max_ = var_max_node[0];
			for (int l = 0; l < num_ind_points_; ++l) {
				var_max_ = std::max(var_max_, chol_ip_.row(l).head(l + 1).squaredNorm());
			}
		}//end ResidualCorrelationKdTree

		void InitWorkspace(int num_neighbors,
			int max_block_size,
			Workspace& workspace) const {
			workspace.coords.assign(max_block_size, vec_t(dim_));
			workspace.coords_j.resize(dim_);
			workspace.var.resize(max_block_size);
			workspace.slack.resize(max_block_size);
			workspace.num_candidates.resize(max_block_size);
			workspace.neighbors.resize(max_block_size);
			workspace.scores.resize((size_t)max_block_size * num_neighbors);
			workspace.threshold.resize(max_block_size);
			workspace.nearest.resize(NUM_NEAREST_PER_NEIGHBOR_ * num_neighbors);
			workspace.nearest_scores.resize(NUM_NEAREST_PER_NEIGHBOR_ * num_neighbors);
			workspace.coords_nearest.resize(dim_);
			// more levels than any tree with at most 2^31 points has
			workspace.active.resize(64);
			workspace.child_bounds.resize(64);
			workspace.num_points_evaluated = 0;
			workspace.num_bounds_evaluated = 0;
		}

		/*!
		* \brief The points first, ..., end - 1 in the order of the leaves of a k-d tree, in which consecutive points are close
		*		to each other
		*/
		std::vector<int> SpatialOrder(int first,
			int end) const {
			const std::unique_ptr<KdTree> tree = BuildTree(first, end);
			return std::vector<int>(tree->NodePoints(0), tree->NodePoints(0) + tree->NodeSize(0));
		}

		/*!
		* \brief Finds the neighbors of the points i = 'points[0]', ..., 'points[num_points - 1]' among the points
		*		j < min(i, num_candidates), sorted by increasing correlation distance and, for equal distances, by increasing index.
		*		The points are a block of nearby points (see 'SpatialOrder') or a single point. The numbers of evaluations are added
		*		to the counters of 'workspace'
		*/
		void FindNeighbors(const int* points,
			int num_points,
			int num_candidates,
			int num_neighbors,
			int start_at,
			std::vector<std::vector<int>>& neighbors,
			Workspace& workspace) const {
			workspace.ip_cross_cov.resize(num_ind_points_, num_points);
			for (int q = 0; q < num_points; ++q) {
				workspace.ip_cross_cov.col(q) = chol_ip_cross_cov_.col(points[q]);
			}
			workspace.weights = workspace.ip_cross_cov;
			chol_ip_.triangularView<Eigen::Lower>().transpose().solveInPlace(workspace.weights);
			workspace.weights_positive = workspace.weights.cwiseMax(0.);
			workspace.weights_negative = workspace.weights.cwiseMin(0.);
			workspace.root_points.clear();
			workspace.root_bounds.clear();
			for (int q = 0; q < num_points; ++q) {
				const int i = points[q];
				workspace.coords[q] = coords_->row(i).transpose();
				workspace.var[q] = corr_diag_[i];
				workspace.num_candidates[q] = std::min(i, num_candidates);
				// The covariances of the bounds are calculated with other operations than the ones of the points, and the low-rank
				//	part with w(x) and L a(y) instead of a(x) and a(y). The differences are of the order of the machine epsilon
				//	times (|w(x)|_1 + 1) times the largest variance of x, the candidates, and the inducing points times the number of
				//	inducing points
				const double var_max = std::max(var_max_, workspace.var[q] + workspace.ip_cross_cov.col(q).squaredNorm());
				workspace.slack[q] = 1e-9 * (workspace.weights.col(q).lpNorm<1>() + 1.) * var_max;
				workspace.neighbors[q] = neighbors[i - start_at].data();
				for (int t = 0; t < num_neighbors; ++t) {
					workspace.neighbors[q][t] = std::numeric_limits<int>::max();
					workspace.scores[(size_t)q * num_neighbors + t] = std::numeric_limits<double>::infinity();
				}
				if (workspace.var[q] <= 0.) {
					// all correlation distances are one
					for (int t = 0; t < num_neighbors; ++t) {
						workspace.neighbors[q][t] = t;
					}
				}
				else {
					workspace.threshold[q] = InitialThreshold(q, num_neighbors, workspace);
					workspace.root_points.push_back(q);
					workspace.root_bounds.push_back(NodeBound(q, 0, workspace));
				}
			}
			SearchNode(0, 0, workspace.root_points.data(), workspace.root_bounds.data(), (int)workspace.root_points.size(),
				num_neighbors, workspace);
		}//end FindNeighbors

	private:
		/*! \brief Leaf size of the trees. Larger leaves need less memory for 'cov_ip_lower_' and 'cov_ip_upper_' but more evaluations of candidates */
		static constexpr int LEAF_SIZE_ = 32;
		/*! \brief Number of nearest candidates per neighbor for 'InitialThreshold' */
		static constexpr int NUM_NEAREST_PER_NEIGHBOR_ = 2;

		/*! \brief Correlation distance of the point q of a block and the candidate j with the coordinates 'coords_j' */
		double Score(int q,
			int j,
			const double* coords_j,
			Workspace& workspace) const {
			for (int k = 0; k < dim_; ++k) {
				workspace.coords_j[k] = coords_j[k];
			}
			const double cov = re_comp_.CovarianceOfCoordinates(workspace.coords[q], workspace.coords_j);
			const double resid_cov = cov - chol_ip_cross_cov_.col(j).dot(workspace.ip_cross_cov.col(q));
			return CorrelationDistance(resid_cov, workspace.var[q], corr_diag_[j]);
		}

		/*!
		* \brief Upper bound of the score of the last neighbor of the point q of a block: the num_neighbors-th smallest score of
		*		its nearest candidates in the coordinates (divided by 'split_scales_'). With it, the search skips nodes also before
		*		it has found good candidates itself, which reduces the number of evaluations several times in some settings
		*/
		double InitialThreshold(int q,
			int num_neighbors,
			Workspace& workspace) const {
			const int num_nearest = (int)workspace.nearest.size();
			if (workspace.num_candidates[q] <= num_nearest) {
				// the search evaluates all candidates anyway
				return std::numeric_limits<double>::infinity();
			}
			const double* query = workspace.coords[q].data();
			if (split_scales_.empty()) {
				tree_->FindNearestNeighbors(query, workspace.num_candidates[q], num_nearest, workspace.nearest.data(),
					workspace.nearest_scores.data());
			}
			else {
				const std::vector<double>& scales = split_scales_;
				const int dim = dim_;
				tree_->FindSmallestScores(workspace.num_candidates[q], num_nearest,
					[query, &scales, dim](const double* point, int) {
						double squared_distance = 0.;
						for (int k = 0; k < dim; ++k) {
							const double diff = (point[k] - query[k]) * scales[k];
							squared_distance += diff * diff;
						}
						return squared_distance;
					},
					[query, &scales, dim](const double* lower, const double* upper) {
						double squared_distance = 0.;
						for (int k = 0; k < dim; ++k) {
							double gap = 0.;
							if (query[k] < lower[k]) {
								gap = (lower[k] - query[k]) * scales[k];
							}
							else if (query[k] > upper[k]) {
								gap = (query[k] - upper[k]) * scales[k];
							}
							squared_distance += gap * gap;
						}
						return squared_distance;
					},
					workspace.nearest.data(), workspace.nearest_scores.data());
			}
			for (int t = 0; t < num_nearest; ++t) {
				const int j = workspace.nearest[t];
				for (int k = 0; k < dim_; ++k) {
					workspace.coords_nearest[k] = (*coords_)(j, k);
				}
				workspace.nearest_scores[t] = Score(q, j, workspace.coords_nearest.data(), workspace);
			}
			workspace.num_points_evaluated += num_nearest;
			std::nth_element(workspace.nearest_scores.begin(), workspace.nearest_scores.begin() + num_neighbors - 1,
				workspace.nearest_scores.end());
			return workspace.nearest_scores[num_neighbors - 1];
		}//end InitialThreshold

		/*! \brief k-d tree over the points first, ..., end - 1 */
		std::unique_ptr<KdTree> BuildTree(int first,
			int end) const {
			const int num_points = end - first;
			std::vector<double> coords_row_major((size_t)num_points * dim_);
			std::vector<int> points(num_points);
#pragma omp parallel for schedule(static)
			for (int j = 0; j < num_points; ++j) {
				points[j] = first + j;
				for (int k = 0; k < dim_; ++k) {
					coords_row_major[(size_t)j * dim_ + k] = (*coords_)(first + j, k);
				}
			}
			return std::unique_ptr<KdTree>(new KdTree(coords_row_major.data(), num_points, dim_, points.data(),
				split_scales_.empty() ? nullptr : split_scales_.data(), LEAF_SIZE_));
		}

		/*! \brief Lower bound of the correlation distances of the point q of a block to the points of a node */
		double NodeBound(int q,
			int node,
			Workspace& workspace) const {
			++workspace.num_bounds_evaluated;
			if (var_min_[node] == std::numeric_limits<double>::infinity()) {
				// no point with a positive residual variance
				return 1.;
			}
			double cov_min;
			double cov_max;
			re_comp_.CovarianceRangeBox(workspace.coords[q].data(), tree_->BoxLower(node), tree_->BoxUpper(node), dim_, cov_min, cov_max);
			// range of w(x)^T k(Z, y) over the points y of the node
			const double low_rank_min = workspace.weights_positive.col(q).dot(cov_ip_lower_.col(node)) +
				workspace.weights_negative.col(q).dot(cov_ip_upper_.col(node));
			const double low_rank_max = workspace.weights_positive.col(q).dot(cov_ip_upper_.col(node)) +
				workspace.weights_negative.col(q).dot(cov_ip_lower_.col(node));
			const double resid_cov_abs_max = std::max(std::abs(cov_max - low_rank_min), std::abs(cov_min - low_rank_max)) +
				workspace.slack[q];
			// the same operations as in 'CorrelationDistance', which are monotone also in floating point arithmetic
			const double corr_max = resid_cov_abs_max / std::sqrt(workspace.var[q] * var_min_[node]);
			return std::sqrt(1. - std::min(1., corr_max));
		}//end NodeBound

		/*!
		* \brief Searches a node for the points 'points[0]', ..., 'points[num_points - 1]' of a block, whose bounds of the node
		*		are 'bounds[0]', ..., 'bounds[num_points - 1]'
		*/
		void SearchNode(int node,
			int depth,
			const int* points,
			const double* bounds,
			int num_points,
			int num_neighbors,
			Workspace& workspace) const {
			std::vector<int>& active = workspace.active[depth];
			active.clear();
			for (int t = 0; t < num_points; ++t) {
				const int q = points[t];
				const double threshold = std::min(workspace.threshold[q], workspace.scores[(size_t)q * num_neighbors + num_neighbors - 1]);
				// a node with the same bound as the last neighbor can contain a point with the same score and a smaller index
				if (tree_->NodeSmallestIndex(node) < workspace.num_candidates[q] && bounds[t] <= threshold) {
					active.push_back(q);
				}
			}
			const int num_active = (int)active.size();
			if (num_active == 0) {
				return;
			}
			if (tree_->IsLeaf(node)) {
				const int* node_points = tree_->NodePoints(node);
				const double* node_coords = tree_->NodeCoords(node);
				for (int p = 0; p < tree_->NodeSize(node); ++p) {
					const int j = node_points[p];
					const double* coords_j = &node_coords[(size_t)p * dim_];
					for (const int q : active) {
						if (j >= workspace.num_candidates[q]) {
							continue;
						}
						++workspace.num_points_evaluated;
						InsertNeighbor(Score(q, j, coords_j, workspace), j, num_neighbors, workspace.neighbors[q],
							&workspace.scores[(size_t)q * num_neighbors]);
					}
				}
				return;
			}
			// The child with the smaller sum of the bounds (each at most one) is searched first
			const int children[2] = { tree_->LeftChild(node), tree_->RightChild(node) };
			std::vector<double>& child_bounds = workspace.child_bounds[depth];
			child_bounds.resize(2 * (size_t)num_active);
			double sum_bounds[2] = { 0., 0. };
			for (int c = 0; c < 2; ++c) {
				for (int t = 0; t < num_active; ++t) {
					double bound = 1.;
					if (tree_->NodeSmallestIndex(children[c]) < workspace.num_candidates[active[t]]) {
						bound = NodeBound(active[t], children[c], workspace);
					}
					child_bounds[(size_t)c * num_active + t] = bound;
					sum_bounds[c] += std::min(1., bound);
				}
			}
			int first = 0;
			if (sum_bounds[1] < sum_bounds[0]) {
				first = 1;
			}
			SearchNode(children[first], depth + 1, active.data(), &child_bounds[(size_t)first * num_active], num_active,
				num_neighbors, workspace);
			SearchNode(children[1 - first], depth + 1, active.data(), &child_bounds[(size_t)(1 - first) * num_active], num_active,
				num_neighbors, workspace);
		}//end SearchNode

		const vec_t& corr_diag_;
		const ColumnBlocksView& chol_ip_cross_cov_;
		/*! \brief Matrix whose lower triangle is the Cholesky factor L of the covariance matrix of the inducing points */
		const den_mat_t& chol_ip_;
		const RECompGP<den_mat_t>& re_comp_;
		int num_ind_points_;
		/*! \brief Coordinates of the points, scaled if the covariance function scales them, and their number */
		const den_mat_t* coords_;
		den_mat_t coords_scaled_;
		int dim_;
		/*! \brief Factors of the coordinates for the choice of the split coordinates of the trees (see
		*		'NeighborSearchCoordinateScales'), empty for factors of one */
		std::vector<double> split_scales_;
		std::unique_ptr<KdTree> tree_;
		/*! \brief Smallest positive residual variance of the points of every node, infinity if there is none */
		std::vector<double> var_min_;
		/*! \brief Smallest and largest covariances k_l(y) of every inducing point l (rows) and the points y of every node (columns) */
		den_mat_t cov_ip_lower_;
		den_mat_t cov_ip_upper_;
		/*! \brief Largest variance of a point or an inducing point */
		double var_max_;
	};//end ResidualCorrelationKdTree

	/*!
	* \brief Neighbors with the largest residual correlations of the points i = first_i, ..., end_i - 1 among the points
	*		j < min(i, num_candidates), searched with a 'ResidualCorrelationKdTree' if this is clearly faster than
	*		'FindCorrelationNeighborsBruteForce'. How much the bounds prune depends strongly on the covariance parameters and
	*		the inducing points. The tree is therefore first used for a sample of the points at the quantiles of the number of
	*		candidates, and the numbers of evaluated candidates and bounds are compared with the number of candidates
	* \param max_relative_cost Largest ratio of the numbers of evaluations of the tree and of brute force for which the tree is
	*		used
	* \return False if the neighbors have to be found with 'FindCorrelationNeighborsBruteForce' or on the GPU, which then also
	*		replaces the neighbors of the sample
	*/
	static bool FindResidualCorrelationNeighborsKdTree(const den_mat_t& coords,
		int first_i,
		int end_i,
		int num_neighbors,
		int num_candidates,
		double max_relative_cost,
		const vec_t& corr_diag,
		const ColumnBlocksView& chol_ip_cross_cov,
		const chol_den_mat_t& chol_fact_sigma_ip,
		const RECompGP<den_mat_t>& re_comp,
		int start_at,
		bool save_distances,
		std::vector<std::vector<int>>& neighbors,
		std::vector<den_mat_t>& dist_obs_neighbors,
		bool check_has_duplicates,
		std::atomic<bool>& has_duplicates) {
		// Calculation time of a bound relative to the one of a candidate in the tree
		const double bound_cost = 2.;
		const int sample_size = 32;
		const int num_queries = end_i - first_i;
		const int num_ind_points = (int)chol_ip_cross_cov.rows();
		double num_pairs = 0.;
		for (int i = first_i; i < end_i; ++i) {
			num_pairs += std::min(i, num_candidates);
		}
		// The bounds need O(m^2) operations per point (m inducing points) and brute force O(m) per pair
		if (num_queries < 4 * sample_size || num_pairs < 10. * num_ind_points * ((double)num_candidates + num_queries)) {
			return false;
		}
		const ResidualCorrelationKdTree tree(coords, num_candidates, corr_diag, chol_ip_cross_cov, chol_fact_sigma_ip, re_comp);
		std::vector<int> sample;
		double cumulative_pairs = 0.;
		for (int i = first_i; i < end_i && (int)sample.size() < sample_size; ++i) {
			cumulative_pairs += std::min(i, num_candidates);
			if (cumulative_pairs >= (sample.size() + 0.5) * num_pairs / sample_size) {
				sample.push_back(i);
			}
		}
		std::vector<double> sample_relative_cost(sample.size());
#pragma omp parallel
		{
			ResidualCorrelationKdTree::Workspace workspace;
			tree.InitWorkspace(num_neighbors, 1, workspace);
#pragma omp for schedule(dynamic, 1)
			for (int s = 0; s < (int)sample.size(); ++s) {
				workspace.num_points_evaluated = 0;
				workspace.num_bounds_evaluated = 0;
				tree.FindNeighbors(&sample[s], 1, num_candidates, num_neighbors, start_at, neighbors, workspace);
				sample_relative_cost[s] = (workspace.num_points_evaluated + bound_cost * workspace.num_bounds_evaluated) /
					std::min(sample[s], num_candidates);
			}
		}
		double relative_cost = 0.;
		for (const double cost : sample_relative_cost) {
			relative_cost += cost / sample.size();
		}
		if (relative_cost > max_relative_cost) {
			Log::REDebug("Residual-correlation-based neighbors: brute force search (k-d tree estimated at %g of the evaluations) ", relative_cost);
			return false;
		}
		Log::REDebug("Residual-correlation-based neighbors: k-d tree search (estimated at %g of the evaluations of brute force) ", relative_cost);
		// Blocks of nearby points are searched together
		const std::vector<int> queries = tree.SpatialOrder(first_i, end_i);
		const int block_size = NeighborSearchChunkSize(num_queries, 64);
		const int num_blocks = (num_queries + block_size - 1) / block_size;
#pragma omp parallel
		{
			ResidualCorrelationKdTree::Workspace workspace;
			tree.InitWorkspace(num_neighbors, block_size, workspace);
#pragma omp for schedule(dynamic, 1)
			for (int block = 0; block < num_blocks; ++block) {
				const int* block_queries = &queries[(size_t)block * block_size];
				const int num_block_queries = std::min(block_size, num_queries - block * block_size);
				tree.FindNeighbors(block_queries, num_block_queries, num_candidates, num_neighbors, start_at, neighbors, workspace);
				for (int t = 0; t < num_block_queries; ++t) {
					SaveDistancesToNeighbors(coords, block_queries[t], start_at, neighbors, num_neighbors, save_distances,
						dist_obs_neighbors, check_has_duplicates, has_duplicates);
				}
			}
		}
		return true;
	}//end FindResidualCorrelationNeighborsKdTree

#ifdef USE_CUDA_GP
	/*!
	* \brief Score type of the brute-force search on the GPU for the correlations of the covariance function of 're_comp', see
	*		'find_nearest_neighbors_bruteforce_GPU', or 0 if the GPU does not implement this covariance function. It implements the
	*		Matern covariance functions with a fixed smoothness parameter of 0.5, 1.5, or 2.5, the 'space_time_gneiting'
	*		covariance function with nu = 0.5, 1.5, or 2.5, and the 'gaussian', 'gaussian_ard', and 'powered_exponential'
	*		covariance functions
	* \param coords Coordinates
	* \param[out] cov_pars Covariance parameters for the GPU
	* \param[out] half_integer_order Smoothness parameter minus 0.5
	* \param[out] coords_scaled Coordinates scaled by the range parameters if the covariance function is anisotropic
	*/
	static int CorrelationScoreTypeGPU(const RECompGP<den_mat_t>& re_comp,
		const den_mat_t& coords,
		vec_t& cov_pars,
		int& half_integer_order,
		den_mat_t& coords_scaled) {
		const string_t cov_fct = re_comp.CovFunctionName();
		const vec_t& pars = re_comp.CovPars();
		int score_type;
		double shape = 0.;
		if (cov_fct == "matern" || cov_fct == "matern_ard" || cov_fct == "matern_space_time") {
			score_type = 1;
			shape = re_comp.CovFunctionShape();
		}
		else if (cov_fct == "space_time_gneiting") {
			score_type = 2;
			shape = GneitingNuFromInternal(pars[4]);
		}
		else if (cov_fct == "gaussian" || cov_fct == "gaussian_ard") {
			score_type = 3;
		}
		else if (cov_fct == "powered_exponential") {
			score_type = 4;
		}
		else {
			return 0;
		}
		if (score_type <= 2) {
			if (TwoNumbersAreEqual<double>(shape, 0.5)) {
				half_integer_order = 0;
			}
			else if (TwoNumbersAreEqual<double>(shape, 1.5)) {
				half_integer_order = 1;
			}
			else if (TwoNumbersAreEqual<double>(shape, 2.5)) {
				half_integer_order = 2;
			}
			else {
				return 0;
			}
		}
		if (score_type == 4) {
			// variance, range, and the exponent of the distance
			cov_pars = vec_t(3);
			cov_pars << pars[0], pars[1], re_comp.CovFunctionShape();
		}
		else if (score_type == 2) {
			// the kernels use alpha, nu, and beta and not their internal parameters
			const std::array<double, 7> pars_alpha_nu_beta = GneitingParsWithAlphaNuBeta(pars.data());
			cov_pars = Eigen::Map<const vec_t>(pars_alpha_nu_beta.data(), 7);
		}
		else if (re_comp.UseScaledCoordinates()) {
			// the covariances of the scaled coordinates have the range parameter 1, see 'CalculateCovMat'
			re_comp.ScaleCoordinates(pars, coords, coords_scaled);
			cov_pars = vec_t(2);
			cov_pars << pars[0], 1.;
		}
		else {
			cov_pars = pars.head(2);
		}
		return score_type;
	}//end CorrelationScoreTypeGPU
#endif

	void find_nearest_neighbors_Vecchia_FSA_fast(const den_mat_t& coords,
		int num_data,
		int num_neighbors,
		const ColumnBlocksView& chol_ip_cross_cov,
		const chol_den_mat_t* chol_fact_sigma_ip,
		const string_t& vecchia_neighbor_selection,
		std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_vecchia_cluster_i,
		std::vector<std::vector<int>>& neighbors,
		std::vector<den_mat_t>& dist_obs_neighbors,
		std::vector<den_mat_t>& dist_between_neighbors,
		int start_at,
		int end_search_at,
		bool& check_has_duplicates,
		bool save_distances,
		bool cond_on_all,
		const int& num_data_obs,
		bool GPU_use) {
		GPB_PHASE_TIMER("neighbor_search_correlation");
		string_t dist_function = "residual_correlation_FSA";
		if (vecchia_neighbor_selection == "correlation") {
			dist_function = "correlation_Vecchia";
		}
		CHECK((int)neighbors.size() == (num_data - start_at));
		if (save_distances) {
			CHECK((int)dist_obs_neighbors.size() == (num_data - start_at));
			CHECK((int)dist_between_neighbors.size() == (num_data - start_at));
		}
		CHECK((int)coords.rows() == num_data);
		if (dist_function == "residual_correlation_FSA") {
			CHECK((int)chol_ip_cross_cov.cols() == num_data);
		}
		if (end_search_at < 0) {
			end_search_at = num_data - 2;
		}
		if (num_neighbors > end_search_at + 1) {
			Log::REInfo("The number of neighbors (%d) for the Vecchia approximation needs to be smaller than the number of data points (%d). It is set to %d.", num_neighbors, end_search_at + 2, end_search_at + 1);
			num_neighbors = end_search_at + 1;
		}
		//atomic: written and read concurrently in the parallel loops below
		std::atomic<bool> has_duplicates(false);
		// For correlation matrix
		std::shared_ptr<RECompGP<den_mat_t>> re_comp = std::dynamic_pointer_cast<RECompGP<den_mat_t>>(re_comps_vecchia_cluster_i[0]);
		std::vector<den_mat_t> dummy_mat_grad;//help matrix
		// Variance for residual process
		vec_t corr_diag(num_data);
		den_mat_t dist_ii(1, 1);
		dist_ii(0, 0) = 0.;
		std::vector<int> calc_grad_index_dummy;
		if (re_comps_vecchia_cluster_i[0]->VarianceOnDiagonal()) {
			std::vector<int> indii{ 0 };
			den_mat_t corr_mat_i;
			den_mat_t coords_ii = coords(indii, Eigen::all);
			re_comps_vecchia_cluster_i[0]->CalcSigmaAndSigmaGradVecchia(dist_ii, coords_ii, coords_ii,
				corr_mat_i, dummy_mat_grad.data(), false, true, 1., false, calc_grad_index_dummy);
			corr_diag.array() = (double)corr_mat_i.value();
		}
		else {
#pragma omp parallel for schedule(static)
			for (int i = 0; i < num_data; ++i) {
				std::vector<int> indii{ i };
				den_mat_t corr_mat_i;
				den_mat_t coords_ii = coords(indii, Eigen::all);
				re_comps_vecchia_cluster_i[0]->CalcSigmaAndSigmaGradVecchia(dist_ii, coords_ii, coords_ii,
					corr_mat_i, dummy_mat_grad.data(), false, true, 1., false, calc_grad_index_dummy);
				corr_diag[i] = (double)corr_mat_i.value();
			}
		}
		if (dist_function == "residual_correlation_FSA") {
#pragma omp parallel for schedule(static)
			for (int i = 0; i < (int)chol_ip_cross_cov.cols(); ++i) {
				corr_diag[i] -= (double)chol_ip_cross_cov.col(i).array().square().sum();
			}
		}
		//Intialize neighbor vectors
		for (int i = start_at; i < num_data; ++i) {
			if (i > 0 && i <= num_neighbors) {
				neighbors[i - start_at].resize(i);
				if (save_distances) {
					dist_obs_neighbors[i - start_at].resize(i, 1);
				}
				for (int j = 0; j < i; ++j) {
					neighbors[i - start_at][j] = j;
					den_mat_t dist_ij(1, 1);
					dist_ij(0, 0) = 0.;
					if (save_distances || (check_has_duplicates && !has_duplicates)) {
						dist_ij(0, 0) = (coords(j, Eigen::all) - coords(i, Eigen::all)).lpNorm<2>();
					}
					if (save_distances) {
						dist_obs_neighbors[i - start_at](j, 0) = dist_ij.value();
					}
					if (check_has_duplicates && !has_duplicates) {
						if (dist_ij.value() < EPSILON_NUMBERS) {
							has_duplicates = true;
						}
					}//end check_has_duplicates
				}
			}
			else if (i > num_neighbors) {
				neighbors[i - start_at].resize(num_neighbors);
			}
		}
		//Find neighbors for those points where the conditioning set (=candidate neighbors) is larger than 'num_neighbors'
		if (num_data > num_neighbors) {
			const int first_i = (start_at <= num_neighbors) ? (num_neighbors + 1) : start_at;
			int num_candidates = num_data_obs;
			if (cond_on_all) {
				num_candidates = num_data;
			}
			const bool residual_correlation = dist_function == "residual_correlation_FSA";
			// k-d trees are used for the correlations of covariance functions for which the correlations of the points in a box can
			//	be bounded
			const bool use_kd_tree = dist_function == "correlation_Vecchia" &&
				(re_comp->HasCovarianceRangeBox() || re_comp->AR1CorrelationDecreasesWithSpatialDistance());
			// The residual correlations are searched with a k-d tree if it needs clearly fewer evaluations than brute force. On the
			//	CPU, the ratio of the calculation times of the tree and of brute force was 1.1 to 2.1 times the ratio of the numbers
			//	of evaluations with 6 threads on a laptop and 1.9 to 4.3 times with 16 and 64 threads on servers, where the tree is
			//	limited by the memory bandwidth more than brute force. With 0.25, the tree was not slower than brute force in any of
			//	these measurements
			const bool residual_correlation_tree = residual_correlation && chol_fact_sigma_ip != nullptr &&
				re_comp->HasCovarianceRangeBox();
			const double max_relative_cost_tree_CPU = 0.25;
			bool found_with_tree = false;
			// The GPU compares all pairs of points for the other correlations and for the residual correlations if the tree is not
			//	faster (the k-d trees of the correlations are faster than the GPU). The GPU searches the neighbors of the points from
			//	'first_i_GPU' on, the CPU those of the points before
			int first_i_GPU = num_data;
			// the CPU searches the neighbors of the first 1000 points, which have few candidates, and the GPU is not used if there are
			//	no later points
			const int first_i_GPU_search = std::max(first_i, 1000);
			if (GPU_use && !use_kd_tree && first_i_GPU_search < num_data) {
#ifdef USE_CUDA_GP
				vec_t cov_pars_GPU;
				int half_integer_order = 0;
				den_mat_t coords_scaled;
				const int score_type = CorrelationScoreTypeGPU(*re_comp, coords, cov_pars_GPU, half_integer_order, coords_scaled);
				if (score_type > 0 && residual_correlation_tree) {
					// With a GPU, the tree is used only if it needs at most 0.005 of the evaluations of brute force. With an RTX 4090
					//	and 16 threads of an EPYC 7763, the tree was faster than the GPU below 0.006 to 0.011 at n = 10^6 and below 0.008
					//	to 0.024 at n = 10^5 (space-time data with 520 inducing points, Matern with range 0.1), with an RTX 2080 Ti and
					//	16 threads of a Xeon Gold 6252 below 0.022 to 0.036
					const double max_relative_cost_tree_GPU = 0.005;
					found_with_tree = FindResidualCorrelationNeighborsKdTree(coords, first_i, num_data, num_neighbors, num_candidates,
						max_relative_cost_tree_GPU, corr_diag, chol_ip_cross_cov, *chol_fact_sigma_ip, *re_comp, start_at, save_distances,
						neighbors, dist_obs_neighbors, check_has_duplicates, has_duplicates);
				}
				if (score_type > 0 && !found_with_tree) {
					first_i_GPU = first_i_GPU_search;
					const den_mat_t* coords_GPU = &coords;
					if (coords_scaled.size() > 0) {
						coords_GPU = &coords_scaled;
					}
					// the GPU needs the columns in one matrix, they are only copied if the view consists of two matrices
					const den_mat_t no_columns;
					den_mat_t chol_ip_cross_cov_copy;
					const den_mat_t* chol_ip_cross_cov_GPU = &no_columns;
					if (residual_correlation) {
						chol_ip_cross_cov_GPU = chol_ip_cross_cov.WholeMatrix();
						if (chol_ip_cross_cov_GPU == nullptr) {
							chol_ip_cross_cov_copy = chol_ip_cross_cov.ToMatrix();
							chol_ip_cross_cov_GPU = &chol_ip_cross_cov_copy;
						}
					}
					GPUOperationAttempt attempt(GPUOperation::kNeighborSearch);
					if (find_nearest_neighbors_bruteforce_GPU(*coords_GPU, num_data, first_i_GPU, num_candidates, num_neighbors, score_type,
						cov_pars_GPU, half_integer_order, corr_diag, *chol_ip_cross_cov_GPU, start_at, neighbors)) {
						attempt.Completed();
						if (save_distances || check_has_duplicates) {
#pragma omp parallel for schedule(static)
							for (int i = first_i_GPU; i < num_data; ++i) {
								SaveDistancesToNeighbors(coords, i, start_at, neighbors, num_neighbors, save_distances, dist_obs_neighbors,
									check_has_duplicates, has_duplicates);
							}
						}
					}
					else {
						Log::REDebug("The neighbor search on the GPU failed, the neighbors are searched on the CPU");
						first_i_GPU = num_data;
					}
				}
#endif
			}
			if (use_kd_tree) {
				FindCorrelationNeighborsKdTree(coords, num_data, num_neighbors, first_i, num_candidates, corr_diag, chol_ip_cross_cov,
					re_comps_vecchia_cluster_i, start_at, save_distances, neighbors, dist_obs_neighbors, check_has_duplicates, has_duplicates);
			}
			else if (!found_with_tree) {
				// the CPU searches the neighbors of the points before 'first_i_GPU'
				if (residual_correlation_tree) {
					found_with_tree = FindResidualCorrelationNeighborsKdTree(coords, first_i, first_i_GPU, num_neighbors, num_candidates,
						max_relative_cost_tree_CPU, corr_diag, chol_ip_cross_cov, *chol_fact_sigma_ip, *re_comp, start_at, save_distances,
						neighbors, dist_obs_neighbors, check_has_duplicates, has_duplicates);
				}
				if (!found_with_tree) {
					FindCorrelationNeighborsBruteForce(coords, first_i, first_i_GPU, num_neighbors, num_candidates, corr_diag, chol_ip_cross_cov,
						residual_correlation, re_comps_vecchia_cluster_i, start_at, save_distances, neighbors, dist_obs_neighbors,
						check_has_duplicates, has_duplicates);
				}
			}
		}
		// Calculate distances among neighbors
		int first_i = (start_at == 0) ? 1 : start_at;
#pragma omp parallel for schedule(static)
		for (int i = first_i; i < num_data; ++i) {
			int nn_i = (int)neighbors[i - start_at].size();
			if (save_distances) {
				dist_between_neighbors[i - start_at].resize(nn_i, nn_i);
			}
			for (int j = 0; j < nn_i; ++j) {
				if (save_distances) {
					dist_between_neighbors[i - start_at](j, j) = 0.;
				}
				den_mat_t coords_i;
				if (!save_distances) {
					std::vector<int> indi{ neighbors[i - start_at][j] };
					coords_i = coords(indi, Eigen::all);
				}
				for (int k = j + 1; k < nn_i; ++k) {
					den_mat_t dist_ij(1, 1);
					dist_ij(0, 0) = 0.;
					den_mat_t coords_j;
					den_mat_t corr_mat;
					if (save_distances || (check_has_duplicates && !has_duplicates)) {
						if (!save_distances) {
							std::vector<int> indj{ neighbors[i - start_at][k] };
							coords_j = coords(indj, Eigen::all);
						}
						dist_ij(0, 0) = (coords(neighbors[i - start_at][j], Eigen::all) - coords(neighbors[i - start_at][k], Eigen::all)).lpNorm<2>();
					}
					if (save_distances) {
						dist_between_neighbors[i - start_at](j, k) = dist_ij.value();
					}
					if (check_has_duplicates && !has_duplicates) {
						if (dist_ij.value() < EPSILON_NUMBERS) {
								has_duplicates = true;
						}
					}//end check_has_duplicates
				}
			}
			if (save_distances) {
				dist_between_neighbors[i - start_at].triangularView<Eigen::StrictlyLower>() = dist_between_neighbors[i - start_at].triangularView<Eigen::StrictlyUpper>().transpose();
			}
		}
		if (check_has_duplicates) {
			check_has_duplicates = has_duplicates;
		}
	}//end find_nearest_neighbors_Vecchia_FSA_fast

	// Neighbor search with a precomputed matrix of all distances, not used
//	/*!
//	* \brief Finds the nearest_neighbors among the previous observations
//	* \param dist Distance between all observations
//	* \param num_data Number of observations
//	* \param num_neighbors Maximal number of neighbors
//	* \param[out] nearest_neighbor Vector with indices of nearest neighbors for every observations
//	*/
//	void find_nearest_neighbors_Vecchia(den_mat_t& dist,
//		int num_data,
//		int num_neighbors,
//		std::vector<std::vector<int>>& neighbors) {
//		CHECK((int)neighbors.size() == num_data);
//		CHECK((int)dist.rows() == num_data && (int)dist.cols() == num_data);
//		for (int i = 0; i < num_data; ++i) {
//			if (i > 0 && i <= num_neighbors) {
//				neighbors[i].resize(i);
//				for (int j = 0; j < i; ++j) {
//					neighbors[i][j] = j;
//				}
//			}
//			else if (i > num_neighbors) {
//				neighbors[i].resize(num_neighbors);
//			}
//		}
//		if (num_data > num_neighbors) {
//#pragma omp parallel for schedule(static)
//			for (int i = (num_neighbors + 1); i < num_data; ++i) {
//				std::vector<double> nn_dist(num_neighbors);
//				for (int j = 0; j < num_neighbors; ++j) {
//					nn_dist[j] = std::numeric_limits<double>::infinity();
//				}
//				for (int j = 0; j < i; ++j) {
//					if (dist(i, j) < nn_dist[num_neighbors - 1]) {
//						nn_dist[num_neighbors - 1] = dist(i, j);
//						neighbors[i][num_neighbors - 1] = j;
//						SortVectorsIncreasing<double>(nn_dist.data(), neighbors[i].data(), num_neighbors);
//					}
//				}
//			}
//		}
//	}//end find_nearest_neighbors_Vecchia

	void find_nearest_neighbors_Vecchia_fast(const den_mat_t& coords,
		int num_data,
		int num_neighbors,
		std::vector<std::vector<int>>& neighbors,
		std::vector<den_mat_t>& dist_obs_neighbors,
		std::vector<den_mat_t>& dist_between_neighbors,
		int start_at,
		int end_search_at,
		bool& check_has_duplicates,
		const string_t& neighbor_selection,
		RNG_t& gen,
		bool save_distances,
		bool GPU_use) {
		GPB_PHASE_TIMER("neighbor_search");
		CHECK((int)neighbors.size() == (num_data - start_at));
		if (save_distances) {
			CHECK((int)dist_obs_neighbors.size() == (num_data - start_at));
			CHECK((int)dist_between_neighbors.size() == (num_data - start_at));
		}
		CHECK((int)coords.rows() == num_data);
		if (end_search_at < 0) {
			end_search_at = num_data - 2;
		}
		if (num_neighbors > end_search_at + 1) {
			Log::REInfo("The number of neighbors (%d) for the Vecchia approximation needs to be smaller than the number of data points (%d). It is set to %d.", num_neighbors, end_search_at + 2, end_search_at + 1);
			num_neighbors = end_search_at + 1;
		}
		int num_nearest_neighbors = num_neighbors;
		int num_non_nearest_neighbors = 0;
		int mult_const_half_random_close_neighbors = 10;//amount of neighbors that are considered as candidate non-nearest but still close neighbors
		int num_close_neighbors = mult_const_half_random_close_neighbors * num_neighbors;
		if (neighbor_selection == "half_random" || neighbor_selection == "half_random_close_neighbors") {
			num_non_nearest_neighbors = num_neighbors / 2;
			num_nearest_neighbors = num_neighbors - num_non_nearest_neighbors;
			CHECK(num_non_nearest_neighbors > 0);
		}
		else if (neighbor_selection != "nearest") {
			Log::REFatal("find_nearest_neighbors_Vecchia_fast: neighbor_selection = '%s' is not supported ", neighbor_selection.c_str());
		}
		//atomic: written and read concurrently in the parallel loops below
		std::atomic<bool> has_duplicates(false);
		const int dim_coords = (int)coords.cols();
		// On the CPU, the nearest neighbors are searched with a k-d tree up to this number of coordinates and otherwise with
		//	the algorithm of Ra and Kim (1993), which is faster for many coordinates
		const int max_dim_kd_tree = 20;
		const bool use_kd_tree = dim_coords <= max_dim_kd_tree;
		//For the algorithm of Ra and Kim: sort along the sum of the coordinates or, if the sums hardly vary, along another direction
		std::vector<double> coords_sum;
		std::vector<int> sort_sum;
		std::vector<int> sort_inv_sum;
		double bound_factor = 0.;
		double projection_error = 0.;
		if (!use_kd_tree) {
			bound_factor = ProjectCoordinatesNeighborSearch(coords, true, coords_sum);
			// The projections are sums of 'dim_coords' products of the coordinates with numbers of absolute value at most one
			projection_error = 2. * (dim_coords + 1) * std::numeric_limits<double>::epsilon() *
				coords.cwiseAbs().rowwise().sum().maxCoeff();
			SortIndeces<double>(coords_sum, sort_sum);
			sort_inv_sum.resize(num_data);
#pragma omp parallel for schedule(static)
			for (int i = 0; i < num_data; ++i) {
				sort_inv_sum[sort_sum[i]] = i;
			}
		}
		//Intialize neighbor vectors
		for (int i = start_at; i < num_data; ++i) {
			if (i > 0 && i <= num_neighbors) {
				neighbors[i - start_at].resize(i);
				if (save_distances) {
					dist_obs_neighbors[i - start_at].resize(i, 1);
				}
				for (int j = 0; j < i; ++j) {
					neighbors[i - start_at][j] = j;
					double dij = 0.;
					if (save_distances || (check_has_duplicates && !has_duplicates)) {
						dij = (coords(j, Eigen::all) - coords(i, Eigen::all)).lpNorm<2>();
					}
					if (save_distances) {
						dist_obs_neighbors[i - start_at](j, 0) = dij;
					}
					if (check_has_duplicates && !has_duplicates) {
						if (dij < EPSILON_NUMBERS) {
							has_duplicates = true;
						}
					}//end check_has_duplicates
				}
			}
			else if (i > num_neighbors) {
				neighbors[i - start_at].resize(num_neighbors);
			}
		}
		//Find neighbors for those points where the conditioning set (=candidate neighbors) is larger than 'num_neighbors'
		if (num_data > num_neighbors) {
			const int first_i = (start_at <= num_neighbors) ? (num_neighbors + 1) : start_at;//The first point (first_i) for which the search is done is the point with index (num_neighbors + 1) or start_at
			// The GPU searches the neighbors of the points from 'first_i_GPU' on, the CPU those of the points before
			int first_i_GPU = num_data;
			// the CPU searches the neighbors of the first 1000 points, which have few candidates, and the GPU is not used if there are
			//	no later points
			const int first_i_GPU_search = std::max(first_i, 1000);
			// The GPU compares all pairs of points, which is faster than the searches on the CPU from this number of coordinates
			//	on (n = 10^6, RTX 4090 against 16 threads of an EPYC 9554)
			const int min_dim_GPU_search = 12;
			if (GPU_use && neighbor_selection == "nearest" && dim_coords >= min_dim_GPU_search && first_i_GPU_search < num_data) {
#ifdef USE_CUDA_GP
				first_i_GPU = first_i_GPU_search;
				GPUOperationAttempt attempt(GPUOperation::kNeighborSearch);
				if (find_nearest_neighbors_bruteforce_GPU(coords, num_data, first_i_GPU, end_search_at + 1, num_neighbors, 0, vec_t(), 0,
					vec_t(), den_mat_t(), start_at, neighbors)) {
					attempt.Completed();
					if (save_distances || check_has_duplicates) {
#pragma omp parallel for schedule(static)
						for (int i = first_i_GPU; i < num_data; ++i) {
							SaveDistancesToNeighbors(coords, i, start_at, neighbors, num_neighbors, save_distances, dist_obs_neighbors,
								check_has_duplicates, has_duplicates);
						}
					}
				}
				else {
					Log::REDebug("The neighbor search on the GPU failed, the neighbors are searched on the CPU");
					first_i_GPU = num_data;
				}
#endif
			}
			if (first_i < first_i_GPU) {
				// The random neighbors of every point are drawn with a random number generator of their own, which is seeded
				//	from 'gen', such that they do not depend on the number of threads
				uint32_t seed_random_neighbors = 0;
				if (neighbor_selection == "half_random" || neighbor_selection == "half_random_close_neighbors") {
					seed_random_neighbors = std::uniform_int_distribution<uint32_t>()(gen);
				}
				// the coordinates of a point are contiguous for the calculation of the distances
				std::vector<double> coords_row_major((size_t)num_data * dim_coords);
#pragma omp parallel for schedule(static)
				for (int i = 0; i < num_data; ++i) {
					for (int k = 0; k < dim_coords; ++k) {
						coords_row_major[(size_t)i * dim_coords + k] = coords.coeff(i, k);
					}
				}
				std::unique_ptr<KdTree> kd_tree;
				if (use_kd_tree) {
					kd_tree.reset(new KdTree(coords_row_major.data(), end_search_at + 1, dim_coords));
				}
				// dynamic schedule: the search of Ra and Kim passes over more points for the first points, which have few candidates
				const int chunk_size = NeighborSearchChunkSize(first_i_GPU - first_i, 256);
#pragma omp parallel for schedule(dynamic, chunk_size)
				for (int i = first_i; i < first_i_GPU; ++i) {
					int num_cand_neighbors = std::min<int>({ i, end_search_at + 1 });
					// For "half_random_close_neighbors", the random neighbors are drawn among the 'num_close_neighbors' nearest ones
					const bool search_close_neighbors = neighbor_selection == "half_random_close_neighbors" && num_cand_neighbors > num_close_neighbors;
					int num_search = num_nearest_neighbors;
					std::vector<int> neighbors_i;
					int* neighbors_found = neighbors[i - start_at].data();
					if (search_close_neighbors) {
						num_search = num_close_neighbors;
						neighbors_i.resize(num_close_neighbors);
						neighbors_found = neighbors_i.data();
					}
					std::vector<double> nn_square_dist(num_search);
					if (use_kd_tree) {
						kd_tree->FindNearestNeighbors(&coords_row_major[(size_t)i * dim_coords], num_cand_neighbors, num_search,
							neighbors_found, nn_square_dist.data());
					}
					else {
						find_nearest_neighbors_fast_internal(i, num_data, num_search, end_search_at, bound_factor, projection_error,
							coords_row_major.data(), dim_coords, sort_sum, sort_inv_sum, coords_sum, neighbors_found, nn_square_dist.data());
					}
					if (search_close_neighbors) {
						std::copy(neighbors_i.begin(), neighbors_i.begin() + num_nearest_neighbors, neighbors[i - start_at].begin());
					}
					//Save distances between points and neighbors
					if (save_distances) {
						dist_obs_neighbors[i - start_at].resize(num_neighbors, 1);
					}
					for (int j = 0; j < num_nearest_neighbors; ++j) {
						double dij = std::sqrt(nn_square_dist[j]);
						if (save_distances) {
							dist_obs_neighbors[i - start_at](j, 0) = dij;
						}
						if (check_has_duplicates && !has_duplicates) {
							if (dij < EPSILON_NUMBERS) {
									has_duplicates = true;
							}
						}//end check_has_duplicates
					}
					//Find non-nearest neighbors
					if (neighbor_selection == "half_random" || neighbor_selection == "half_random_close_neighbors") {
						RNG_t gen_i(seed_random_neighbors + (uint32_t)i);
						if (neighbor_selection == "half_random" ||
							(neighbor_selection == "half_random_close_neighbors" && num_cand_neighbors <= num_close_neighbors)) {
							std::vector<int> nearest_neighbors(neighbors[i - start_at].begin(), neighbors[i - start_at].begin() + num_nearest_neighbors);
							std::vector<int> non_nearest_neighbors;
							SampleIntNoReplaceExcludeSomeIndices(num_cand_neighbors, num_non_nearest_neighbors, gen_i, non_nearest_neighbors, nearest_neighbors);
							std::copy(non_nearest_neighbors.begin(), non_nearest_neighbors.end(), neighbors[i - start_at].begin() + num_nearest_neighbors);
						}
						else if (neighbor_selection == "half_random_close_neighbors" && num_cand_neighbors > num_close_neighbors){
							std::vector<int> ind_non_nearest_neighbors;
							SampleIntNoReplace(num_close_neighbors - num_nearest_neighbors, num_non_nearest_neighbors, gen_i, ind_non_nearest_neighbors);
							for (int j = 0; j < num_non_nearest_neighbors; ++j) {
								neighbors[i - start_at][num_nearest_neighbors + j] = neighbors_i[ind_non_nearest_neighbors[j] + num_nearest_neighbors];
							}
						}
						//Calculate distances between points and neighbors
						for (int j = 0; j < num_non_nearest_neighbors; ++j) {
							double dij = 0.;
							if (save_distances || (check_has_duplicates && !has_duplicates)) {
								dij = (coords(neighbors[i - start_at][num_nearest_neighbors + j], Eigen::all) - coords(i, Eigen::all)).norm();
							}
							if (save_distances) {
								dist_obs_neighbors[i - start_at](num_nearest_neighbors + j, 0) = dij;
							}
							if (check_has_duplicates && !has_duplicates) {
								if (dij < EPSILON_NUMBERS) {
										has_duplicates = true;
								}
							}//end check_has_duplicates
						}
					}//end selection of non-nearest neighbors
				}//end parallel for loop for finding neighbors
			}
		}
		// Calculate distances among neighbors
		int first_i = (start_at == 0) ? 1 : start_at;
#pragma omp parallel for schedule(static)
		for (int i = first_i; i < num_data; ++i) {
			int nn_i = (int)neighbors[i - start_at].size();
			if (save_distances) {
				dist_between_neighbors[i - start_at].resize(nn_i, nn_i);
			}
			for (int j = 0; j < nn_i; ++j) {
				if (save_distances) {
					dist_between_neighbors[i - start_at](j, j) = 0.;
				}
				for (int k = j + 1; k < nn_i; ++k) {
					double dij = 0.;
					if (save_distances || (check_has_duplicates && !has_duplicates)) {
						dij = (coords(neighbors[i - start_at][j], Eigen::all) - coords(neighbors[i - start_at][k], Eigen::all)).lpNorm<2>();
					}
					if (save_distances) {
						dist_between_neighbors[i - start_at](j, k) = dij;
					}
					if (check_has_duplicates && !has_duplicates) {
						if (dij < EPSILON_NUMBERS) {
								has_duplicates = true;
						}
					}//end check_has_duplicates
				}
			}
			if (save_distances) {
				dist_between_neighbors[i - start_at].triangularView<Eigen::StrictlyLower>() = dist_between_neighbors[i - start_at].triangularView<Eigen::StrictlyUpper>().transpose();
			}
		}
		if (check_has_duplicates) {
			check_has_duplicates = has_duplicates;
		}
	}//end find_nearest_neighbors_Vecchia_fast

	void find_nearest_neighbors_Vecchia_fast_AR1Aware(const den_mat_t& coords,
		int num_data,
		int num_neighbors,
		std::vector<std::vector<int>>& neighbors,
		std::vector<den_mat_t>& dist_obs_neighbors,
		std::vector<den_mat_t>& dist_between_neighbors,
		int start_at,
		int end_search_at,
		bool& check_has_duplicates,
		const string_t& neighbor_selection,
		RNG_t& gen,
		bool save_distances,
		bool GPU_use,
		const std::shared_ptr<RECompGP<den_mat_t>>& re_comp) {
		const bool is_ar1_multifidelity = re_comp->CovFunctionName().rfind("ar1_mf_", 0) == 0;
		den_mat_t coords_neighbor_search;
		if (is_ar1_multifidelity) {
			CHECK(coords.cols() >= 2);
			coords_neighbor_search = coords.leftCols(coords.cols() - 1);
		}
		else {
			coords_neighbor_search = coords;
		}
		const bool duplicate_check_requested = check_has_duplicates;
		bool duplicate_check_result = duplicate_check_requested && !is_ar1_multifidelity;
		find_nearest_neighbors_Vecchia_fast(coords_neighbor_search, num_data, num_neighbors, neighbors,
			dist_obs_neighbors, dist_between_neighbors, start_at, end_search_at, duplicate_check_result,
			neighbor_selection, gen, save_distances, GPU_use);
		if (duplicate_check_requested && is_ar1_multifidelity) {
			duplicate_check_result = false;
			for (int i = start_at; i < num_data && !duplicate_check_result; ++i) {
				for (const int j : neighbors[i - start_at]) {
					if ((coords.row(i) - coords.row(j)).lpNorm<2>() < EPSILON_NUMBERS) {
						duplicate_check_result = true;
						break;
					}
				}
			}
		}
		check_has_duplicates = duplicate_check_result;
	}//end find_nearest_neighbors_Vecchia_fast_AR1Aware

	void find_nearest_neighbors_fast_internal(const int i,
		const int num_data,
		const int num_nearest_neighbors,
		const int end_search_at,
		const double bound_factor,
		const double projection_error,
		const double* coords,
		const int dim_coords,
		const std::vector<int>& sort_sum,
		const std::vector<int>& sort_inv_sum,
		const std::vector<double>& coords_sum,
		int* neighbors_i,
		double* nn_square_dist) {
		for (int j = 0; j < num_nearest_neighbors; ++j) {
			neighbors_i[j] = std::numeric_limits<int>::max();
			nn_square_dist[j] = std::numeric_limits<double>::infinity();
		}
		const double* coords_i = &coords[(size_t)i * dim_coords];
		// bound of the relative rounding errors of the squared distances and of the products in the comparison
		const double rel_error_bound = 1. + 4. * (dim_coords + 4) * std::numeric_limits<double>::epsilon();
		bool down = true;
		bool up = true;
		int up_i = sort_inv_sum[i];
		int down_i = sort_inv_sum[i];
		while (up || down) {
			if (down_i == 0) {
				down = false;
			}
			if (up_i == (num_data - 1)) {
				up = false;
			}
			if (down) {
				down_i--;
				//counting is done on the sorted scale, but the index on the orignal scale needs to be (i) smaller than 'i' in order to be a neighbor (ii) and also below or equal the largest potential neighbor 'end_search_at'
				const int candidate = sort_sum[down_i];
				if (candidate < i && candidate <= end_search_at) {
					const double min_diff_sum = std::abs(coords_sum[candidate] - coords_sum[i]) - projection_error;
					if (min_diff_sum > 0. && min_diff_sum * min_diff_sum > rel_error_bound * bound_factor * nn_square_dist[num_nearest_neighbors - 1]) {
						down = false;
					}
					else {
						InsertNeighbor(SquaredDistance(&coords[(size_t)candidate * dim_coords], coords_i, dim_coords),
							candidate, num_nearest_neighbors, neighbors_i, nn_square_dist);
					}
				}
			}//end down
			if (up) {
				up_i++;
				const int candidate = sort_sum[up_i];
				if (candidate < i && candidate <= end_search_at) {
					const double min_diff_sum = std::abs(coords_sum[candidate] - coords_sum[i]) - projection_error;
					if (min_diff_sum > 0. && min_diff_sum * min_diff_sum > rel_error_bound * bound_factor * nn_square_dist[num_nearest_neighbors - 1]) {
						up = false;
					}
					else {
						InsertNeighbor(SquaredDistance(&coords[(size_t)candidate * dim_coords], coords_i, dim_coords),
							candidate, num_nearest_neighbors, neighbors_i, nn_square_dist);
					}
				}
			}//end up
		}//end while (up || down)
	}//end find_nearest_neighbors_fast_internal

	void CalcZOuterZObsNeighbors(const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_vecchia_cluster_i,
		const std::vector<std::vector<int>>& nearest_neighbors_cluster_i,
		std::vector<std::vector<den_mat_t>>& z_outer_z_obs_neighbors_cluster_i) {
		const int num_gp_rand_coef = (int)re_comps_vecchia_cluster_i.size() - 1;
		CHECK(num_gp_rand_coef > 0);
		const int num_re = (int)nearest_neighbors_cluster_i.size();
		z_outer_z_obs_neighbors_cluster_i = std::vector<std::vector<den_mat_t>>(num_re);
#pragma omp parallel for schedule(static)
		for (int i = 0; i < num_re; ++i) {
			z_outer_z_obs_neighbors_cluster_i[i] = std::vector<den_mat_t>(num_gp_rand_coef);
			const int dim_z = (int)nearest_neighbors_cluster_i[i].size() + 1;
			for (int j = 0; j < num_gp_rand_coef; ++j) {
				const std::vector<double>& rand_coef_data = re_comps_vecchia_cluster_i[j + 1]->RandCoefData();
				vec_t coef_vec(dim_z);
				coef_vec(0) = rand_coef_data[i];
				for (int ii = 1; ii < dim_z; ++ii) {
					coef_vec(ii) = rand_coef_data[nearest_neighbors_cluster_i[i][ii - 1]];
				}
				z_outer_z_obs_neighbors_cluster_i[i][j] = coef_vec * coef_vec.transpose();
			}
		}
	}//end CalcZOuterZObsNeighbors

	void OrderDataVecchia(const string_t& vecchia_ordering,
		const double* gp_coords_data,
		RNG_t& rng,
		std::vector<int>& data_indices) {
		if (vecchia_ordering == "random" || vecchia_ordering == "time_random_space") {
			std::shuffle(data_indices.begin(), data_indices.end(), rng);
		}
		if (vecchia_ordering == "time" || vecchia_ordering == "time_random_space") {
			const int num_data_cluster = (int)data_indices.size();
			// Time is the first coordinate, i.e., the first column of the column-major 'gp_coords_data'
			std::vector<double> coord_time(num_data_cluster);
#pragma omp parallel for schedule(static)
			for (int i = 0; i < num_data_cluster; ++i) {
				coord_time[i] = gp_coords_data[data_indices[i]];
			}
			std::vector<int> sort_time;
			SortIndeces<double>(coord_time, sort_time);
			const std::vector<int> data_indices_unsorted = data_indices;
#pragma omp parallel for schedule(static)
			for (int i = 0; i < num_data_cluster; ++i) {
				data_indices[i] = data_indices_unsorted[sort_time[i]];
			}
		}
	}//end OrderDataVecchia

	void CreateREComponentsVecchia(data_size_t num_data,
		int dim_gp_coords,
		std::map<data_size_t, std::vector<int>>& data_indices_per_cluster,
		data_size_t cluster_i,
		std::map<data_size_t, int>& num_data_per_cluster,
		const double* gp_coords_data,
		const double* gp_rand_coef_data,
		std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_vecchia_cluster_i,
		std::vector<std::vector<int>>& nearest_neighbors_cluster_i,
		std::vector<den_mat_t>& dist_obs_neighbors_cluster_i,
		std::vector<den_mat_t>& dist_between_neighbors_cluster_i,
		std::vector<Triplet_t>& entries_init_B_cluster_i,
		std::vector<std::vector<den_mat_t>>& z_outer_z_obs_neighbors_cluster_i,
		bool& only_one_GP_calculations_on_RE_scale,
		bool& has_duplicates_coords,
		string_t vecchia_ordering,
		int num_neighbors,
		const string_t& vecchia_neighbor_selection,
		bool check_has_duplicates,
		RNG_t& rng,
		int num_gp_rand_coef,
		int num_gp_total,
		int num_comps_total,
		bool gauss_likelihood,
		string_t cov_fct,
		double cov_fct_shape,
		int cov_fct_order,
		double cov_fct_taper_range,
		double cov_fct_taper_shape,
		bool apply_tapering,
		bool save_distances_isotropic_cov_fct,
		bool& nearest_neighbors_determined,
		bool GPU_use,
		bool grouped_RE_and_vecchia_GP) {
		GPB_PHASE_TIMER("vecchia_setup");
		std::vector<double> gp_coords;
		for (int j = 0; j < dim_gp_coords; ++j) {
			for (const auto& id : data_indices_per_cluster[cluster_i]) {
				gp_coords.push_back(gp_coords_data[j * num_data + id]);
			}
		}
		den_mat_t gp_coords_mat = Eigen::Map<den_mat_t>(gp_coords.data(), num_data_per_cluster[cluster_i], dim_gp_coords);
		only_one_GP_calculations_on_RE_scale = num_gp_total == 1 && num_comps_total == 1 && !gauss_likelihood;
		bool use_Z_for_duplicates = num_gp_total == 1 && num_comps_total == 1 && !gauss_likelihood;
		bool save_random_effects_indices_of_data_and_no_Z = num_gp_total == 1 && num_comps_total == 1 && !gauss_likelihood;
		if (grouped_RE_and_vecchia_GP) {
			use_Z_for_duplicates = true;
			save_random_effects_indices_of_data_and_no_Z = true;
		}
		re_comps_vecchia_cluster_i.push_back(std::shared_ptr<RECompGP<den_mat_t>>(new RECompGP<den_mat_t>(
			gp_coords_mat, cov_fct, cov_fct_shape, cov_fct_order, cov_fct_taper_range, cov_fct_taper_shape, apply_tapering,
			false, false, use_Z_for_duplicates, save_random_effects_indices_of_data_and_no_Z, save_distances_isotropic_cov_fct)));
		if (gauss_likelihood) {
			std::vector<int> uniques, unique_idx_dummy;
			GPBoost::DetermineUniqueDuplicateCoordsFast(gp_coords_mat, num_data_per_cluster[cluster_i], uniques, unique_idx_dummy);
			if (uniques.size() <= num_data_per_cluster[cluster_i] / 5.) {
				Log::REInfo("There are many duplicate input coordinates (%d unique points among n = %d samples). Consider using gp_approx = 'vecchia_latent' as this might run faster in this case ", uniques.size(), num_data_per_cluster[cluster_i]);
			}
		}
		std::shared_ptr<RECompGP<den_mat_t>> re_comp = re_comps_vecchia_cluster_i[0];
		if ((vecchia_ordering == "time" || vecchia_ordering == "time_random_space") && !(re_comp->IsSpaceTimeModel())) {
			Log::REFatal("'vecchia_ordering' is '%s' but the 'cov_function' is not a space-time covariance function ", vecchia_ordering.c_str());
		}
		if (re_comp->GetNumUniqueREs() == num_data_per_cluster[cluster_i]) {
			only_one_GP_calculations_on_RE_scale = false;
		}
		bool has_duplicates = check_has_duplicates;
		nearest_neighbors_cluster_i = std::vector<std::vector<int>>(re_comp->GetNumUniqueREs());
		dist_obs_neighbors_cluster_i = std::vector<den_mat_t>(re_comp->GetNumUniqueREs());
		dist_between_neighbors_cluster_i = std::vector<den_mat_t>(re_comp->GetNumUniqueREs());
		// Correlation-based neighbors are determined later in 'UpdateNearestNeighbors'
		const bool find_neighbors_here = !(re_comp->RedetermineVecchiaNeighborsInTransformedSpace()) &&
			vecchia_neighbor_selection != "residual_correlation" && vecchia_neighbor_selection != "correlation";
		if (find_neighbors_here) {
			Log::REDebug("Starting nearest neighbor search for Vecchia approximation");
			den_mat_t coords_neighbor_search;
			re_comp->GetCoordsForEuclideanNeighborSearch(coords_neighbor_search);
			const bool is_ar1_multifidelity = re_comp->CovFunctionName().rfind("ar1_mf_", 0) == 0;
			bool duplicate_check_result = is_ar1_multifidelity ? false : has_duplicates;
			find_nearest_neighbors_Vecchia_fast(coords_neighbor_search, re_comp->GetNumUniqueREs(), num_neighbors,
				nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i, dist_between_neighbors_cluster_i, 0, -1, duplicate_check_result,
				vecchia_neighbor_selection, rng, save_distances_isotropic_cov_fct, GPU_use);
			if (is_ar1_multifidelity && check_has_duplicates) {
				has_duplicates = false;
				const den_mat_t& coords_full = re_comp->GetCoords();
				for (int i = 1; i < (int)nearest_neighbors_cluster_i.size() && !has_duplicates; ++i) {
					for (const int j : nearest_neighbors_cluster_i[i]) {
						if ((coords_full.row(i) - coords_full.row(j)).lpNorm<2>() < EPSILON_NUMBERS) {
							has_duplicates = true;
							break;
						}
					}
				}
			}
			else {
				has_duplicates = duplicate_check_result;
			}
			Log::REDebug("Nearest neighbors for Vecchia approximation found");
			if (check_has_duplicates) {
				has_duplicates_coords = has_duplicates_coords || has_duplicates;
				if (!gauss_likelihood && has_duplicates_coords) {
					Log::REFatal("Duplicates found in the coordinates for the Gaussian process. "
						"This is currently not supported for the Vecchia approximation for non-Gaussian likelihoods ");
				}
			}
			for (int i = 0; i < re_comp->GetNumUniqueREs(); ++i) {
				for (int j = 0; j < (int)nearest_neighbors_cluster_i[i].size(); ++j) {
					entries_init_B_cluster_i.push_back(Triplet_t(i, nearest_neighbors_cluster_i[i][j], 0.));
				}
				entries_init_B_cluster_i.push_back(Triplet_t(i, i, 1.));//Put 1's on the diagonal since B = I - A
			}
			nearest_neighbors_determined = true;
		}
		if (vecchia_neighbor_selection == "residual_correlation" || vecchia_neighbor_selection == "correlation" || GPU_use) {
			has_duplicates = false;
			den_mat_t coords = re_comp->GetCoords();
			//Intialize neighbor vectors (for the unique locations of this cluster)
			for (int i = 0; i < re_comp->GetNumUniqueREs(); ++i) {
				if (i > 0 && i <= num_neighbors) {
					nearest_neighbors_cluster_i[i].resize(i);
					if (save_distances_isotropic_cov_fct) {
						dist_obs_neighbors_cluster_i[i].resize(i, 1);
					}
					for (int j = 0; j < i; ++j) {
						nearest_neighbors_cluster_i[i][j] = j;
						den_mat_t dist_ij(1, 1);
						dist_ij(0, 0) = 0.;
						if (save_distances_isotropic_cov_fct || (check_has_duplicates && !has_duplicates)) {
							dist_ij(0, 0) = (coords(j, Eigen::all) - coords(i, Eigen::all)).lpNorm<2>();
						}
						if (save_distances_isotropic_cov_fct) {
							dist_obs_neighbors_cluster_i[i](j, 0) = dist_ij.value();
						}
						if (check_has_duplicates && !has_duplicates) {
							if (dist_ij.value() < EPSILON_NUMBERS) {
								has_duplicates = true;
							}
						}//end check_has_duplicates
					}
				}
				else if (i > num_neighbors) {
					nearest_neighbors_cluster_i[i].resize(num_neighbors);
				}
			}
		}
		//Random coefficients
		if (num_gp_rand_coef > 0) {
			if (re_comp->RedetermineVecchiaNeighborsInTransformedSpace()) {
				Log::REFatal("Random coefficient processes are not supported for covariance functions "
					"for which the neighbors are dynamically determined based on correlations ");
			}
			for (int j = 0; j < num_gp_rand_coef; ++j) {
				std::vector<double> rand_coef_data;
				for (const auto& id : data_indices_per_cluster[cluster_i]) {
					rand_coef_data.push_back(gp_rand_coef_data[j * num_data + id]);
				}
				re_comps_vecchia_cluster_i.push_back(std::shared_ptr<RECompGP<den_mat_t>>(new RECompGP<den_mat_t>(
					rand_coef_data, cov_fct, cov_fct_shape, cov_fct_order, cov_fct_taper_range, cov_fct_taper_shape, re_comp->GetTaperMu(),
					apply_tapering, false, dim_gp_coords, save_distances_isotropic_cov_fct)));
			}
			//save random coefficient data in the form ot outer product matrices (this depends on the neighbors)
			if (find_neighbors_here) {
				CalcZOuterZObsNeighbors(re_comps_vecchia_cluster_i, nearest_neighbors_cluster_i, z_outer_z_obs_neighbors_cluster_i);
			}
		}// end random coefficients
	}//end CreateREComponentsVecchia

	void UpdateNearestNeighbors(std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_vecchia_cluster_i,
		std::vector<std::vector<int>>& nearest_neighbors_cluster_i,
		std::vector<Triplet_t>& entries_init_B_cluster_i,
		int num_neighbors,
		const string_t& vecchia_neighbor_selection,
		RNG_t& rng,
		bool& has_duplicates_coords,
		bool check_has_duplicates,
		bool gauss_likelihood,
		string_t& gp_approx,
		const den_mat_t& chol_ip_cross_cov,
		const chol_den_mat_t* chol_fact_sigma_ip,
		std::vector<den_mat_t>& dist_obs_neighbors_cluster_i,
		std::vector<den_mat_t>& dist_between_neighbors_cluster_i,
		std::vector<std::vector<den_mat_t>>& z_outer_z_obs_neighbors_cluster_i,
		bool save_distances_isotropic_cov_fct,
		bool GPU_use) {
		std::shared_ptr<RECompGP<den_mat_t>> re_comp = re_comps_vecchia_cluster_i[0];
		CHECK(re_comp->RedetermineVecchiaNeighborsInTransformedSpace() || vecchia_neighbor_selection == "residual_correlation" || vecchia_neighbor_selection == "correlation");
		int num_re = re_comp->GetNumUniqueREs();
		CHECK((int)nearest_neighbors_cluster_i.size() == num_re);
		// find correlation-based nearest neighbors
		std::vector<den_mat_t> dist_dummy;
		bool has_duplicates = check_has_duplicates;
		if ((gp_approx == "full_scale_vecchia" && vecchia_neighbor_selection == "residual_correlation") || vecchia_neighbor_selection == "correlation") {
			find_nearest_neighbors_Vecchia_FSA_fast(re_comp->GetCoords(), num_re, num_neighbors, chol_ip_cross_cov, chol_fact_sigma_ip, vecchia_neighbor_selection,
				re_comps_vecchia_cluster_i, nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i, dist_between_neighbors_cluster_i, 0, -1, has_duplicates, save_distances_isotropic_cov_fct,
				false, num_re, GPU_use);
		}
		else {
			// Calculate scaled coordinates
			den_mat_t coords_scaled;
			re_comp->GetScaledCoordinates(coords_scaled);
			// find correlation-based nearest neighbors
			find_nearest_neighbors_Vecchia_fast(coords_scaled, num_re, num_neighbors,
				nearest_neighbors_cluster_i, dist_dummy, dist_dummy, 0, -1, has_duplicates,
				vecchia_neighbor_selection, rng, false, GPU_use);
		}
		if (check_has_duplicates) {
			has_duplicates_coords = has_duplicates_coords || has_duplicates;
			if (!gauss_likelihood && has_duplicates_coords) {
				Log::REFatal("Duplicates found in the coordinates for the Gaussian process. "
					"This is currently not supported for the Vecchia approximation for non-Gaussian likelihoods ");
			}
		}
		if (entries_init_B_cluster_i.size() == 0) {
			for (int i = 0; i < re_comp->GetNumUniqueREs(); ++i) {
				for (int j = 0; j < (int)nearest_neighbors_cluster_i[i].size(); ++j) {
					entries_init_B_cluster_i.push_back(Triplet_t(i, nearest_neighbors_cluster_i[i][j], 0.));
				}
				entries_init_B_cluster_i.push_back(Triplet_t(i, i, 1.));//Put 1's on the diagonal since B = I - A
			}
		}
		else {
			int ctr = 0;
			[[maybe_unused]] int ctr_grad = 0;
			for (int i = 0; i < std::min(num_re, num_neighbors); ++i) {
				for (int j = 0; j < (int)nearest_neighbors_cluster_i[i].size(); ++j) {
					entries_init_B_cluster_i[ctr] = Triplet_t(i, nearest_neighbors_cluster_i[i][j], 0.);
					ctr++;
					ctr_grad++;
				}
				entries_init_B_cluster_i[ctr] = Triplet_t(i, i, 1.);//Put 1's on the diagonal since B = I - A
				ctr++;
			}
			if (num_neighbors < num_re) {
				for (int i = num_neighbors; i < num_re; ++i) {
					CHECK((int)nearest_neighbors_cluster_i[i].size() == num_neighbors);
				}
#pragma omp parallel for schedule(static)
				for (int i = num_neighbors; i < num_re; ++i) {
					for (int j = 0; j < num_neighbors; ++j) {
						entries_init_B_cluster_i[ctr + (i - num_neighbors) * (num_neighbors + 1) + j] = Triplet_t(i, nearest_neighbors_cluster_i[i][j], 0.);
					}
					entries_init_B_cluster_i[ctr + (i - num_neighbors) * (num_neighbors + 1) + num_neighbors] = Triplet_t(i, i, 1.);//Put 1's on the diagonal since B = I - A
				}
			}
		}
		if (re_comps_vecchia_cluster_i.size() > 1) {//random coefficients
			CalcZOuterZObsNeighbors(re_comps_vecchia_cluster_i, nearest_neighbors_cluster_i, z_outer_z_obs_neighbors_cluster_i);
		}
	}//end UpdateNearestNeighbors

	/*!
	* \brief Breadth-first order of the undirected graph in which every point is connected to its neighbors: consecutive
	*		points in this order are close to each other and have many neighbors in common
	* \param nearest_neighbors Neighbors of every point
	* \param num_points Number of points
	* \return Order of the points
	*/
	static std::vector<int> NeighborGraphBreadthFirstOrder(const std::vector<std::vector<int>>& nearest_neighbors,
		int num_points) {
		// size_t offsets: the graph has twice as many edge entries as there are neighbor pairs, which can exceed the range of int
		std::vector<size_t> adjacency_start(num_points + 1, 0);
		for (int i = 0; i < num_points; ++i) {
			for (const int nn : nearest_neighbors[i]) {
				adjacency_start[i + 1]++;
				adjacency_start[nn + 1]++;
			}
		}
		for (int i = 0; i < num_points; ++i) {
			adjacency_start[i + 1] += adjacency_start[i];
		}
		std::vector<int> adjacent(adjacency_start[num_points]);
		std::vector<size_t> next_adjacent(adjacency_start.begin(), adjacency_start.end() - 1);
		for (int i = 0; i < num_points; ++i) {
			for (const int nn : nearest_neighbors[i]) {
				adjacent[next_adjacent[i]++] = nn;
				adjacent[next_adjacent[nn]++] = i;
			}
		}
		// the order is also the queue of the breadth-first search, which restarts for every connected component
		std::vector<int> order;
		order.reserve(num_points);
		std::vector<char> visited(num_points, 0);
		for (int root = 0; root < num_points; ++root) {
			if (visited[root]) {
				continue;
			}
			visited[root] = 1;
			size_t head = order.size();
			order.push_back(root);
			while (head < order.size()) {
				const int point = order[head++];
				for (size_t k = adjacency_start[point]; k < adjacency_start[point + 1]; ++k) {
					if (!visited[adjacent[k]]) {
						visited[adjacent[k]] = 1;
						order.push_back(adjacent[k]);
					}
				}
			}
		}
		return order;
	}//end NeighborGraphBreadthFirstOrder

	void CalcCovFactorGradientVecchia(data_size_t num_re_cluster_i,
		bool calc_cov_factor,
		bool calc_gradient,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_vecchia_cluster_i,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_ip_cluster_i,
		const chol_den_mat_t& chol_fact_sigma_ip_cluster_i,
		const den_mat_t& chol_ip_cross_cov_cluster_i,
		const std::vector<std::vector<int>>& nearest_neighbors_cluster_i,
		const std::vector<den_mat_t>& dist_obs_neighbors_cluster_i,
		const std::vector<den_mat_t>& dist_between_neighbors_cluster_i,
		const std::vector<Triplet_t>& entries_init_B_cluster_i,
		const std::vector<std::vector<den_mat_t>>& z_outer_z_obs_neighbors_cluster_i,
		sp_mat_t& B_cluster_i,
		sp_mat_t& D_inv_cluster_i,
		std::vector<sp_mat_t>& B_grad_cluster_i,
		std::vector<sp_mat_t>& D_grad_cluster_i,
		den_mat_t& sigma_ip_inv_cross_cov_T_cluster_i,
		std::vector<den_mat_t>& sigma_ip_grad_sigma_ip_inv_cross_cov_T_cluster_i,
		bool transf_scale,
		double nugget_var,
		bool calc_gradient_nugget,
		int num_gp_total,
		bool gauss_likelihood,
		bool save_distances_isotropic_cov_fct,
		string_t& gp_approx,
		const double* add_diagonal,
		const std::vector<int>& estimate_cov_par_index,
		bool nearest_neighbors_determined,
		bool exclude_marg_var_grad) {
		GPB_PHASE_TIMER(calc_gradient ? "vecchia_B_D_grad" : "vecchia_B_D");
		if (!nearest_neighbors_determined) {
			Log::REFatal("CalcCovFactorGradientVecchia: Nearest neighbors for the Vecchia approximation have not been determined ");
		}
		if (!(re_comps_vecchia_cluster_i[0]->VarianceOnDiagonal()) && num_gp_total > 1) {
			Log::REFatal("The function 'CalcCovFactorGradientVecchia' is not implemeted for this covariance function with random coefficient GPs since 'GetZSigmaZtij' is called for 'd_comp_j' ");
		}
		int num_par_comp = re_comps_vecchia_cluster_i[0]->NumCovPar();
		int num_par_gp = num_par_comp * num_gp_total + calc_gradient_nugget;
		int nugget_offset_ind_est = (gauss_likelihood && !calc_gradient_nugget) ? 1 : 0;
		//Initialize matrices B = I - A and D^-1 as well as their derivatives (in order that the code below can be run in parallel)
		if (calc_cov_factor) {
			B_cluster_i = sp_mat_t(num_re_cluster_i, num_re_cluster_i);//B = I - A
			B_cluster_i.setFromTriplets(entries_init_B_cluster_i.begin(), entries_init_B_cluster_i.end());//Note: 1's are put on the diagonal
			D_inv_cluster_i = sp_mat_t(num_re_cluster_i, num_re_cluster_i);//D^-1. Note: we first calculate D, and then take the inverse below
			D_inv_cluster_i.setIdentity();//Put 1's on the diagonal for nugget effect (entries are not overriden but added below)
			if (!transf_scale && gauss_likelihood) {
				D_inv_cluster_i.diagonal().array() = nugget_var;//nugget effect is not 1 if not on transformed scale
			}
			if (!gauss_likelihood) {
				D_inv_cluster_i.diagonal().array() = 0.;
			}
			if (add_diagonal != nullptr) {
#pragma omp parallel for schedule(static)
				for (data_size_t i = 0; i < num_re_cluster_i; ++i) {
					D_inv_cluster_i.coeffRef(i, i) += add_diagonal[i];
				}
			}
		}		
		if (calc_gradient) {
			B_grad_cluster_i = std::vector<sp_mat_t>(num_par_gp);//derivative of B = derivative of (-A)
			D_grad_cluster_i = std::vector<sp_mat_t>(num_par_gp);//derivative of D
			for (int ipar = 0; ipar < num_par_gp; ++ipar) {
				if (!(exclude_marg_var_grad && ipar == 0) && estimate_cov_par_index[ipar + nugget_offset_ind_est] > 0) {
					B_grad_cluster_i[ipar] = sp_mat_t(num_re_cluster_i, num_re_cluster_i);
					B_grad_cluster_i[ipar].setFromTriplets(entries_init_B_cluster_i.begin(), entries_init_B_cluster_i.end());
					B_grad_cluster_i[ipar].diagonal().array() = 0.;
					D_grad_cluster_i[ipar] = sp_mat_t(num_re_cluster_i, num_re_cluster_i);
					D_grad_cluster_i[ipar].setIdentity();//Put 0 on the diagonal
					D_grad_cluster_i[ipar].diagonal().array() = 0.;
				}
			}
		}//end initialization
		std::shared_ptr<RECompGP<den_mat_t>> re_comp = re_comps_vecchia_cluster_i[0];
		bool distances_saved = re_comp->HasIsotropicCovFct() && save_distances_isotropic_cov_fct;
		// Components for full scale vecchia
		std::vector<den_mat_t> sigma_cross_cov_gradT((int)num_par_comp);
		std::vector<den_mat_t> sigma_ip_grad((int)num_par_comp);
		if (gp_approx == "full_scale_vecchia") {
			const den_mat_t* sigma_cross_cov = re_comps_cross_cov_cluster_i[0]->GetSigmaPtr();
			if (calc_gradient) {
				CHECK(num_gp_total == 1);
				sigma_ip_grad_sigma_ip_inv_cross_cov_T_cluster_i = std::vector<den_mat_t>(num_par_gp);
				CalcTranspose(*sigma_cross_cov, sigma_ip_inv_cross_cov_T_cluster_i);
				sigma_ip_inv_cross_cov_T_cluster_i = chol_fact_sigma_ip_cluster_i.solve(sigma_ip_inv_cross_cov_T_cluster_i);
				// not parallel over the few parameters: the derivatives of the cross-covariance matrix and the products use all threads
				for (int ipar = 0; ipar < (int)num_par_comp; ++ipar) {
					if (estimate_cov_par_index[ipar + nugget_offset_ind_est] > 0) {
						sigma_ip_grad[ipar] = *(re_comps_ip_cluster_i[0]->GetZSigmaZtGrad(ipar, true, nugget_var));
						// the factorization of the inducing point matrix has the jitter of 'JitterMultInducingPoints()'
						JitterInducingPointsGrad(*(re_comps_ip_cluster_i[0]->GetZSigmaZt()), gauss_likelihood, sigma_ip_grad[ipar]);
						CalcTranspose(*(re_comps_cross_cov_cluster_i[0]->GetZSigmaZtGrad(ipar, true, nugget_var)), sigma_cross_cov_gradT[ipar]);
						GPBoost::matmul(sigma_ip_grad[ipar], sigma_ip_inv_cross_cov_T_cluster_i, sigma_ip_grad_sigma_ip_inv_cross_cov_T_cluster_i[ipar], false);
					}
				}
			}
		}
		bool var_on_diag = re_comps_vecchia_cluster_i[0]->VarianceOnDiagonal();
		// For the full-scale Vecchia approximation, reading the columns of the inducing point quantities of the neighbors of a
		//	point limits the speed of the loop below. If the threads process the points in a breadth-first order of the neighbor
		//	graph, consecutive points share many neighbors, whose columns are then still in the cache. The results do not
		//	depend on the order, since every point only writes its own entries
		std::vector<int> point_order;
		if (gp_approx == "full_scale_vecchia") {
			point_order = NeighborGraphBreadthFirstOrder(nearest_neighbors_cluster_i, num_re_cluster_i);
		}
		else {
			point_order.resize(num_re_cluster_i);
			std::iota(point_order.begin(), point_order.end(), 0);
		}
		// indices of the parameters of every component for which the gradient is calculated
		std::vector<std::vector<int>> calc_grad_index(num_gp_total);
		for (int j = 0; j < num_gp_total; ++j) {
			const int ind_first_par = j * num_par_comp;
			calc_grad_index[j] = std::vector<int>(estimate_cov_par_index.begin() + ind_first_par + nugget_offset_ind_est, estimate_cov_par_index.begin() + ind_first_par + nugget_offset_ind_est + num_par_comp);
		}
#pragma omp parallel
		{
			// workspaces of a thread, which keep their memory from one point to the next, except for the covariance matrices,
			//	which 'CalculateCovMat()' allocates anew
			den_mat_t cov_mat_obs_neighbors, cov_mat_between_neighbors, cov_mat_obs_neighbors_j, cov_mat_between_neighbors_j;
			std::vector<den_mat_t> cov_grad_mats_obs_neighbors(num_par_gp);//derivatives wrt to every parameter
			std::vector<den_mat_t> cov_grad_mats_between_neighbors(num_par_gp);
			den_mat_t coords_i, coords_nn_i;
			std::vector<int> ind_i(1);
			vec_t sigma_ip_Ihalf_sigma_cross_covT_obs, sigma_ip_I_sigma_cross_covT_obs, sigma_cross_cov_gradT_obs, sigma_ip_grad_sigma_ip_inv_cross_cov_T_obs;
			Eigen::LLT<den_mat_t> chol_fact_between_neighbors;
			den_mat_t A_i, A_i_grad, A_i_grad_sigma2, dS_A_i_t, rhs_grad, solution, product, product_2;
#pragma omp for schedule(static)
			for (data_size_t ind_order = 0; ind_order < num_re_cluster_i; ++ind_order) {
				const data_size_t i = point_order[ind_order];
				if (gp_approx == "full_scale_vecchia" && calc_cov_factor) {
					D_inv_cluster_i.coeffRef(i, i) -= chol_ip_cross_cov_cluster_i.col(i).array().square().sum();
				}
				int num_nn = (int)nearest_neighbors_cluster_i[i].size();
				//calculate covariance matrices between observations and neighbors and among neighbors as well as their derivatives
				if (i > 0) {
					for (int j = 0; j < num_gp_total; ++j) {
						int ind_first_par = j * num_par_comp;//index of first parameter (variance) of component j in gradient vectors
						if (j == 0) {
							if (!distances_saved) {
								ind_i[0] = i;
								re_comp->GetSubSetCoords(ind_i, coords_i);
								re_comp->GetSubSetCoords(nearest_neighbors_cluster_i[i], coords_nn_i);
							}
							re_comps_vecchia_cluster_i[j]->CalcSigmaAndSigmaGradVecchia(dist_obs_neighbors_cluster_i[i], coords_i, coords_nn_i,
								cov_mat_obs_neighbors, cov_grad_mats_obs_neighbors.data() + ind_first_par,
								calc_gradient, transf_scale, nugget_var, false, calc_grad_index[j]);//write on matrices directly for first GP component
							re_comps_vecchia_cluster_i[j]->CalcSigmaAndSigmaGradVecchia(dist_between_neighbors_cluster_i[i], coords_nn_i, coords_nn_i,
								cov_mat_between_neighbors, cov_grad_mats_between_neighbors.data() + ind_first_par,
								calc_gradient, transf_scale, nugget_var, true, calc_grad_index[j]);
							if (gp_approx == "full_scale_vecchia") {
								sigma_ip_Ihalf_sigma_cross_covT_obs = chol_ip_cross_cov_cluster_i.col(i);
								for (int ii = 0; ii < num_nn; ++ii) {
									cov_mat_obs_neighbors.coeffRef(ii, 0) -= chol_ip_cross_cov_cluster_i.col(nearest_neighbors_cluster_i[i][ii]).dot(sigma_ip_Ihalf_sigma_cross_covT_obs);
									for (int jj = ii; jj < num_nn; ++jj) {
										if (ii == jj) {
											cov_mat_between_neighbors.coeffRef(ii, jj) -= chol_ip_cross_cov_cluster_i.col(nearest_neighbors_cluster_i[i][ii]).array().square().sum();
										}
										else {
											cov_mat_between_neighbors.coeffRef(ii, jj) -= chol_ip_cross_cov_cluster_i.col(nearest_neighbors_cluster_i[i][ii]).dot(chol_ip_cross_cov_cluster_i.col(nearest_neighbors_cluster_i[i][jj]));
											cov_mat_between_neighbors.coeffRef(jj, ii) = cov_mat_between_neighbors.coeffRef(ii, jj);
										}
									}
								}
								// Gradient
								if (calc_gradient) {
									sigma_ip_I_sigma_cross_covT_obs = sigma_ip_inv_cross_cov_T_cluster_i.col(i);
									for (int ipar = 0; ipar < (int)num_par_comp; ++ipar) {
										if (estimate_cov_par_index[ind_first_par + ipar + nugget_offset_ind_est] > 0) {
											sigma_cross_cov_gradT_obs = sigma_cross_cov_gradT[ipar].col(i);
											sigma_ip_grad_sigma_ip_inv_cross_cov_T_obs = sigma_ip_grad_sigma_ip_inv_cross_cov_T_cluster_i[ipar].col(i);
											for (int ii = 0; ii < num_nn; ++ii) {
												cov_grad_mats_obs_neighbors[ind_first_par + ipar].coeffRef(ii, 0) -= (sigma_cross_cov_gradT[ipar]).col(nearest_neighbors_cluster_i[i][ii]).dot(sigma_ip_I_sigma_cross_covT_obs) +
													sigma_ip_inv_cross_cov_T_cluster_i.col(nearest_neighbors_cluster_i[i][ii]).dot(sigma_cross_cov_gradT_obs - sigma_ip_grad_sigma_ip_inv_cross_cov_T_obs);
												for (int jj = ii; jj < num_nn; ++jj) {
													cov_grad_mats_between_neighbors[ind_first_par + ipar].coeffRef(ii, jj) -= (sigma_cross_cov_gradT[ipar]).col(nearest_neighbors_cluster_i[i][ii]).dot(sigma_ip_inv_cross_cov_T_cluster_i.col(nearest_neighbors_cluster_i[i][jj])) +
														sigma_ip_inv_cross_cov_T_cluster_i.col(nearest_neighbors_cluster_i[i][ii]).dot((sigma_cross_cov_gradT[ipar]).col(nearest_neighbors_cluster_i[i][jj]) -
															sigma_ip_grad_sigma_ip_inv_cross_cov_T_cluster_i[ipar].col(nearest_neighbors_cluster_i[i][jj]));
													if (ii != jj) {
														cov_grad_mats_between_neighbors[ind_first_par + ipar].coeffRef(jj, ii) = cov_grad_mats_between_neighbors[ind_first_par + ipar].coeffRef(ii, jj);
													}
												}
											}
										}
									}
								}
							}
						}
						else {//random coefficient GPs
							re_comps_vecchia_cluster_i[j]->CalcSigmaAndSigmaGradVecchia(dist_obs_neighbors_cluster_i[i], coords_i, coords_nn_i,
								cov_mat_obs_neighbors_j, cov_grad_mats_obs_neighbors.data() + ind_first_par,
								calc_gradient, transf_scale, nugget_var, false, calc_grad_index[j]);
							re_comps_vecchia_cluster_i[j]->CalcSigmaAndSigmaGradVecchia(dist_between_neighbors_cluster_i[i], coords_nn_i, coords_nn_i,
								cov_mat_between_neighbors_j, cov_grad_mats_between_neighbors.data() + ind_first_par,
								calc_gradient, transf_scale, nugget_var, true, calc_grad_index[j]);
							//multiply by coefficient matrix
							cov_mat_obs_neighbors_j.array() *= (z_outer_z_obs_neighbors_cluster_i[i][j - 1].block(1, 0, num_nn, 1)).array();//cov_mat_obs_neighbors_j.cwiseProduct()
							cov_mat_between_neighbors_j.array() *= (z_outer_z_obs_neighbors_cluster_i[i][j - 1].block(1, 1, num_nn, num_nn)).array();
							cov_mat_obs_neighbors += cov_mat_obs_neighbors_j;
							cov_mat_between_neighbors += cov_mat_between_neighbors_j;
							if (calc_gradient) {
								for (int ipar = 0; ipar < (int)num_par_comp; ++ipar) {
									if (estimate_cov_par_index[ind_first_par + ipar + nugget_offset_ind_est] > 0) {
										cov_grad_mats_obs_neighbors[ind_first_par + ipar].array() *= (z_outer_z_obs_neighbors_cluster_i[i][j - 1].block(1, 0, num_nn, 1)).array();
										cov_grad_mats_between_neighbors[ind_first_par + ipar].array() *= (z_outer_z_obs_neighbors_cluster_i[i][j - 1].block(1, 1, num_nn, num_nn)).array();
									}
								}
							}
						}
					}//end loop over components j
				}//end if(i>1)
				//Calculate matrices B and D as well as their derivatives
				//1. add first summand of matrix D (ZCZ^T_{ii}) and its derivatives
				for (int j = 0; j < num_gp_total; ++j) {
					double d_comp_j = var_on_diag ? re_comps_vecchia_cluster_i[j]->GetMarginalVariance() : re_comps_vecchia_cluster_i[j]->GetZSigmaZtij(i, i);
					if (!transf_scale && gauss_likelihood) {
						d_comp_j *= nugget_var;//back-transform
					}
					if (j > 0) {//random coefficient
						d_comp_j *= z_outer_z_obs_neighbors_cluster_i[i][j - 1](0, 0);
					}
					if (calc_cov_factor) {
						D_inv_cluster_i.coeffRef(i, i) += d_comp_j;
					}
					if (calc_gradient) {
						const int ind_first_par = j * num_par_comp;
						if (var_on_diag) {
							if (estimate_cov_par_index[ind_first_par + nugget_offset_ind_est] > 0 &&
								!(exclude_marg_var_grad && j == 0)) {
								if (transf_scale) {
									D_grad_cluster_i[ind_first_par].coeffRef(i, i) = d_comp_j;
								}
								else {
									D_grad_cluster_i[ind_first_par].coeffRef(i, i) =
										j == 0 ? 1. : z_outer_z_obs_neighbors_cluster_i[i][j - 1](0, 0);
								}
							}
						}
						else {
							for (int ipar = 0; ipar < num_par_comp; ++ipar) {
								if (estimate_cov_par_index[ind_first_par + ipar + nugget_offset_ind_est] > 0 &&
									!(exclude_marg_var_grad && j == 0 && ipar == 0)) {
									double grad_diag = re_comps_vecchia_cluster_i[j]->GetZSigmaZtGradDiagonal_ii(
										i, ipar, transf_scale, nugget_var);
									if (j > 0) {
										grad_diag *= z_outer_z_obs_neighbors_cluster_i[i][j - 1](0, 0);
									}
									D_grad_cluster_i[ind_first_par + ipar].coeffRef(i, i) = grad_diag;
								}
							}
						}
					}
				}
				if (calc_gradient && calc_gradient_nugget && estimate_cov_par_index[0] > 0) {
					D_grad_cluster_i[num_par_gp - 1].coeffRef(i, i) = add_diagonal == nullptr ? 1. : 1. + add_diagonal[i] / nugget_var;
				}
				//2. remaining terms
				if (i > 0) {
					if (gauss_likelihood) {
						if (transf_scale) {
							cov_mat_between_neighbors.diagonal().array() += 1.;//add nugget effect
						}
						else {
							cov_mat_between_neighbors.diagonal().array() += nugget_var;//back-transform
						}
					}
					else {
						cov_mat_between_neighbors.diagonal().array() *= JITTER_MULT_VECCHIA;//Avoid numerical problems when there is no nugget effect
					}
					if (add_diagonal != nullptr) {
						for (int ii = 0; ii < (int)cov_mat_between_neighbors.rows(); ++ii) {
							cov_mat_between_neighbors(ii, ii) += add_diagonal[nearest_neighbors_cluster_i[i][ii]];
						}
					}
					chol_fact_between_neighbors.compute(cov_mat_between_neighbors);
					solution = chol_fact_between_neighbors.solve(cov_mat_obs_neighbors);
					A_i = solution.transpose();
					if (calc_cov_factor) {
						for (int inn = 0; inn < num_nn; ++inn) {
							B_cluster_i.coeffRef(i, nearest_neighbors_cluster_i[i][inn]) = -A_i(0, inn);
						}
						product.noalias() = A_i * cov_mat_obs_neighbors;
						D_inv_cluster_i.coeffRef(i, i) -= product(0, 0);
					}
					if (calc_gradient) {
						// A_i = c^T S^-1 with c = cov_mat_obs_neighbors and S = cov_mat_between_neighbors, and thus
						//	dA_i = (dc - dS A_i^T)^T S^-1, which needs a solve with a vector and not with the matrix dS
						if (calc_gradient_nugget && estimate_cov_par_index[0] > 0) {
							// dS = I + diag(add_diagonal) / nugget_var and dc = 0
							dS_A_i_t = A_i.transpose();
							if (add_diagonal != nullptr) {
								for (int ii = 0; ii < num_nn; ++ii) {
									dS_A_i_t(ii, 0) *= 1. + add_diagonal[nearest_neighbors_cluster_i[i][ii]] / nugget_var;
								}
							}
							solution = chol_fact_between_neighbors.solve(dS_A_i_t);
							A_i_grad_sigma2 = -solution.transpose();
						}
						for (int j = 0; j < num_gp_total; ++j) {
							int ind_first_par = j * num_par_comp;
							for (int ipar = 0; ipar < num_par_comp; ++ipar) {
								if (!(exclude_marg_var_grad && ipar == 0) && estimate_cov_par_index[ind_first_par + ipar + nugget_offset_ind_est] > 0) {
									product.noalias() = cov_grad_mats_between_neighbors[ind_first_par + ipar] * A_i.transpose();
									rhs_grad = cov_grad_mats_obs_neighbors[ind_first_par + ipar] - product;
									solution = chol_fact_between_neighbors.solve(rhs_grad);
									A_i_grad = solution.transpose();
									for (int inn = 0; inn < num_nn; ++inn) {
										B_grad_cluster_i[ind_first_par + ipar].coeffRef(i, nearest_neighbors_cluster_i[i][inn]) = -A_i_grad(0, inn);
									}
									product.noalias() = A_i_grad * cov_mat_obs_neighbors;
									product_2.noalias() = A_i * cov_grad_mats_obs_neighbors[ind_first_par + ipar];
									if (ipar == 0 || !var_on_diag) {
										D_grad_cluster_i[ind_first_par + ipar].coeffRef(i, i) -= (product(0, 0) + product_2(0, 0));//add to derivative of diagonal elements for marginal variance
									}
									else {
										D_grad_cluster_i[ind_first_par + ipar].coeffRef(i, i) = -(product(0, 0) + product_2(0, 0));//don't add to existing values when derivative of diagonal is zero for other parameters such as range
									}
									if (gp_approx == "full_scale_vecchia") {
										D_grad_cluster_i[ind_first_par + ipar].coeffRef(i, i) -= sigma_ip_inv_cross_cov_T_cluster_i.col(i).dot(2 * sigma_cross_cov_gradT[ipar].col(i) -
											sigma_ip_grad_sigma_ip_inv_cross_cov_T_cluster_i[ipar].col(i));
									}
								}
							}
						}
						if (calc_gradient_nugget && estimate_cov_par_index[0] > 0) {
							for (int inn = 0; inn < num_nn; ++inn) {
								B_grad_cluster_i[num_par_gp - 1].coeffRef(i, nearest_neighbors_cluster_i[i][inn]) = -A_i_grad_sigma2(0, inn);
							}
							product.noalias() = A_i_grad_sigma2 * cov_mat_obs_neighbors;
							D_grad_cluster_i[num_par_gp - 1].coeffRef(i, i) -= product(0, 0);
						}
					}//end calc_gradient
				}//end if i > 0;
				if (i == 0 && calc_gradient) {
					if (gp_approx == "full_scale_vecchia") {
						for (int j = 0; j < num_gp_total; ++j) {
							int ind_first_par = j * num_par_comp;
							for (int ipar = 0; ipar < num_par_comp; ++ipar) {
								if (!(exclude_marg_var_grad && ipar == 0) && estimate_cov_par_index[ind_first_par + ipar + nugget_offset_ind_est] > 0) {
									D_grad_cluster_i[ind_first_par + ipar].coeffRef(i, i) -= sigma_ip_inv_cross_cov_T_cluster_i.col(i).dot(2 * sigma_cross_cov_gradT[ipar].col(i) -
										sigma_ip_grad_sigma_ip_inv_cross_cov_T_cluster_i[ipar].col(i));
								}
							}
						}
					}
				}
			}//end loop over data i
		}
		if (calc_cov_factor) {
			// 'D_inv_cluster_i' still contains D here, it is inverted below after checking it
			const bool has_zero_D = (D_inv_cluster_i.diagonal().array() == 0.).any();
			if (has_zero_D) {
				const char* zero_D_msg = "The matrix D in the Vecchia approximation contains zero values, i.e., the Gaussian process has a "
					"conditional variance of zero at some locations. This happens, e.g., for observations located exactly at the origin "
					"for the 'hurst' and 'linear' covariance functions, whose Gaussian process is zero at the origin. Such observations "
					"are currently not supported by a Vecchia approximation of a latent Gaussian process (non-Gaussian likelihoods or "
					"gp_approx = 'vecchia_latent'). Use, e.g., gp_approx = 'none' ";
				if (gauss_likelihood) {
					Log::REWarning(zero_D_msg);
				}
				else {
					Log::REFatal(zero_D_msg);
				}
			}
			// Note: NaN and infinite values are not checked here. They can occur temporarily during the optimization, whose line
			//	search recovers from a NaN or infinite negative log-likelihood
			else if ((D_inv_cluster_i.diagonal().array() < 0.).any()) {
				const char* min_D_inv_below_zero_msg = "The matrix D in the Vecchia approximation contains negative values. "
					"This likely results from numerical instabilities ";
				if (gauss_likelihood) {
					Log::REWarning(min_D_inv_below_zero_msg);
				}
				else {
					Log::REFatal(min_D_inv_below_zero_msg);
				}
			}
#pragma omp parallel for schedule(static)
			for (data_size_t i = 0; i < num_re_cluster_i; ++i) {
				D_inv_cluster_i.coeffRef(i, i) = 1. / D_inv_cluster_i.coeffRef(i, i);
			}
		}
#ifdef GPBOOST_PHASE_TIMERS
		OperatorExport::ExportVecchiaFactor(calc_gradient ? "vecchia_factor_gradient" : "vecchia_factor",
			re_comps_vecchia_cluster_i[0]->GetCoords(), re_comps_vecchia_cluster_i[0]->CovPars(), nearest_neighbors_cluster_i,
			B_cluster_i, D_inv_cluster_i, B_grad_cluster_i, D_grad_cluster_i, calc_cov_factor, calc_gradient, transf_scale, nugget_var);
#endif
	}//end CalcCovFactorGradientVecchia

	/*!
	* \brief Check whether a matrix is L^-1 * Sigma_mn^T, where L is the Cholesky factor of the inducing point matrix
	*		and Sigma_mn^T the transposed cross covariance matrix, by multiplying its first and last column by L
	*/
	static bool IsCholIpCrossCov(const chol_den_mat_t& chol_fact_sigma_ip,
		const den_mat_t& sigma_cross_cov,
		const den_mat_t& chol_ip_cross_cov) {
		if (chol_ip_cross_cov.cols() == 0 || chol_ip_cross_cov.cols() != sigma_cross_cov.rows() ||
			chol_ip_cross_cov.rows() != sigma_cross_cov.cols() || chol_ip_cross_cov.rows() != chol_fact_sigma_ip.rows()) {
			return false;
		}
		const int last_col = (int)chol_ip_cross_cov.cols() - 1;
		for (int i = 0; i <= last_col; i += std::max(last_col, 1)) {
			const vec_t L_x = chol_fact_sigma_ip.matrixL() * chol_ip_cross_cov.col(i);
			const vec_t c = sigma_cross_cov.row(i).transpose();
			if ((L_x - c).norm() > 1e-6 * (L_x.norm() + c.norm())) {
				return false;
			}
		}
		return true;
	}//end IsCholIpCrossCov

	void CalcPredVecchiaObservedFirstOrder(bool CondObsOnly,
		data_size_t cluster_i,
		int num_data_pred,
		const std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_cross_cov_cluster_i,
		const chol_den_mat_t& chol_fact_sigma_ip_cluster_i,
		const den_mat_t& chol_ip_cross_cov_obs_model,
		const chol_den_mat_t& chol_fact_sigma_woodbury_cluster_i,
		den_mat_t& cross_cov_pred_ip,
		const sp_mat_rm_t& B_cluster_i,
		const sp_mat_rm_t& D_inv_cluster_i,
		const sp_mat_rm_t& Bt_D_inv_cluster_i,
		const sp_mat_rm_t& B_prior_cluster_i,
		const sp_mat_rm_t& D_inv_prior_cluster_i,
		std::map<data_size_t, std::vector<int>>& data_indices_per_cluster_pred,
		const den_mat_t& gp_coords_mat_obs,
		const den_mat_t& gp_coords_mat_pred,
		const double* gp_rand_coef_data_pred,
		const den_mat_t& gp_coords_mat_ip,
		int num_neighbors_pred,
		const string_t& vecchia_neighbor_selection,
		std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_vecchia,
		int num_gp_rand_coef,
		int num_gp_total,
		const vec_t& y_cluster_i,
		const double* weights,
		bool gauss_likelihood,
		RNG_t& rng,
		bool calc_pred_cov,
		bool calc_pred_var,
		bool sample_posterior,
		bool sample_prior,
		int num_post_samples,
		int num_prior_samples,
		den_mat_t& post_samples_id,
		den_mat_t& prior_samples_id,
		int base_seed,
		uint64_t& run_id,
		vec_t& pred_mean,
		den_mat_t& pred_cov,
		vec_t& pred_var,
		sp_mat_t& Bpo,
		sp_mat_t& Bp,
		vec_t& Dp,
		bool save_distances_isotropic_cov_fct,
		string_t& gp_approx,
		bool GPU_use) {
		data_size_t num_re_cli = re_comps_vecchia[0]->GetNumUniqueREs();
		std::shared_ptr<RECompGP<den_mat_t>> re_comp = re_comps_vecchia[0];
		int num_re_pred_cli = (int)gp_coords_mat_pred.rows();
		//Find nearest neighbors
		den_mat_t coords_all(num_re_cli + num_re_pred_cli, gp_coords_mat_obs.cols());
		coords_all << gp_coords_mat_obs, gp_coords_mat_pred;
		std::vector<std::vector<int>> nearest_neighbors_cluster_i(num_re_pred_cli);
		std::vector<den_mat_t> dist_obs_neighbors_cluster_i(num_re_pred_cli);
		std::vector<den_mat_t> dist_between_neighbors_cluster_i(num_re_pred_cli);
		// Prediction points at training locations or at the same location need no check. 'Dp' is not inverted, and the nugget
		//	effect or the jitter makes the covariance matrix of neighbors at the same location invertible
		bool check_has_duplicates = false;
		bool distances_saved = re_comp->HasIsotropicCovFct() && save_distances_isotropic_cov_fct;
		bool scale_coordinates = re_comp->UseScaledCoordinates();
		den_mat_t coords_scaled;
		if (scale_coordinates) {
			const vec_t pars = re_comp->CovPars();
			re_comp->ScaleCoordinates(pars, coords_all, coords_scaled);
		}
		// Components for full scale vecchia
		den_mat_t chol_ip_cross_cov_pred, chol_ip_cross_cov_obs_own;
		// L^-1 * Sigma_mn^T for the observations: the one of the model is used if it matches, it is an m x n matrix
		const den_mat_t* chol_ip_cross_cov_obs_ptr = &chol_ip_cross_cov_obs_own;
		// Cross-covariance between predictions and inducing points C_pm
		den_mat_t cov_mat_pred_id, cross_dist;
		std::shared_ptr<RECompGP<den_mat_t>> re_comp_cross_cov_cluster_i_pred_ip;
		// Components for prediction of full scale vecchia
		if (gp_approx == "full_scale_vecchia") {
			const den_mat_t* sigma_cross_cov = re_comps_cross_cov_cluster_i[0]->GetSigmaPtr();
			re_comp_cross_cov_cluster_i_pred_ip = re_comps_cross_cov_cluster_i[0];
			re_comp_cross_cov_cluster_i_pred_ip->AddPredCovMatrices(gp_coords_mat_ip, gp_coords_mat_pred, cross_cov_pred_ip,
				cov_mat_pred_id, true, false, true, nullptr, false, cross_dist);
			if (IsCholIpCrossCov(chol_fact_sigma_ip_cluster_i, *sigma_cross_cov, chol_ip_cross_cov_obs_model)) {
				chol_ip_cross_cov_obs_ptr = &chol_ip_cross_cov_obs_model;
			}
			else {
				TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_sigma_ip_cluster_i,
					(*sigma_cross_cov).transpose(), chol_ip_cross_cov_obs_own, false);
			}
			TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_sigma_ip_cluster_i,
				cross_cov_pred_ip.transpose(), chol_ip_cross_cov_pred, false);
		}
		const den_mat_t& chol_ip_cross_cov_obs = *chol_ip_cross_cov_obs_ptr;
		// L^-1 * Sigma_mn^T at the observed and the prediction locations for the neighbor search with residual correlations
		const den_mat_t empty_mat;
		const ColumnBlocksView chol_ip_cross_cov_obs_pred = (gp_approx == "full_scale_vecchia" && vecchia_neighbor_selection == "residual_correlation") ?
			ColumnBlocksView(chol_ip_cross_cov_obs, chol_ip_cross_cov_pred) : ColumnBlocksView(empty_mat);
		if (CondObsOnly) {
			if ((gp_approx == "full_scale_vecchia" && vecchia_neighbor_selection == "residual_correlation") || vecchia_neighbor_selection == "correlation") {
				find_nearest_neighbors_Vecchia_FSA_fast(coords_all, num_re_cli + num_re_pred_cli, num_neighbors_pred, chol_ip_cross_cov_obs_pred,
					&chol_fact_sigma_ip_cluster_i, vecchia_neighbor_selection,
					re_comps_vecchia, nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i, dist_between_neighbors_cluster_i, num_re_cli,
					num_re_cli - 1, check_has_duplicates, distances_saved, false, (int)num_re_cli, GPU_use);
			}
			else {
				if (!scale_coordinates) {
					find_nearest_neighbors_Vecchia_fast_AR1Aware(coords_all, num_re_cli + num_re_pred_cli, num_neighbors_pred,
						nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i, dist_between_neighbors_cluster_i, num_re_cli, num_re_cli - 1, check_has_duplicates,
						vecchia_neighbor_selection, rng, distances_saved, GPU_use, re_comp);
				}
				else {
					find_nearest_neighbors_Vecchia_fast(coords_scaled, num_re_cli + num_re_pred_cli, num_neighbors_pred,
						nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i, dist_between_neighbors_cluster_i, num_re_cli, num_re_cli - 1, check_has_duplicates,
						vecchia_neighbor_selection, rng, distances_saved, GPU_use);
				}
			}
		}
		else {//find neighbors among both the observed and prediction locations
			if ((gp_approx == "full_scale_vecchia" && vecchia_neighbor_selection == "residual_correlation") || vecchia_neighbor_selection == "correlation") {
				find_nearest_neighbors_Vecchia_FSA_fast(coords_all, num_re_cli + num_re_pred_cli, num_neighbors_pred, chol_ip_cross_cov_obs_pred,
					&chol_fact_sigma_ip_cluster_i, vecchia_neighbor_selection,
					re_comps_vecchia, nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i, dist_between_neighbors_cluster_i, num_re_cli,
					-1, check_has_duplicates, distances_saved, true, (int)num_re_cli, GPU_use);
			}
			else {
				if (!scale_coordinates) {
					find_nearest_neighbors_Vecchia_fast_AR1Aware(coords_all, num_re_cli + num_re_pred_cli, num_neighbors_pred,
						nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i, dist_between_neighbors_cluster_i, num_re_cli, -1, check_has_duplicates,
						vecchia_neighbor_selection, rng, distances_saved, GPU_use, re_comp);
				}
				else {
					find_nearest_neighbors_Vecchia_fast(coords_scaled, num_re_cli + num_re_pred_cli, num_neighbors_pred,
						nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i, dist_between_neighbors_cluster_i, num_re_cli, -1, check_has_duplicates,
						vecchia_neighbor_selection, rng, distances_saved, GPU_use);
				}
			}
		}
		//Random coefficients
		std::vector<std::vector<den_mat_t>> z_outer_z_obs_neighbors_cluster_i(num_re_pred_cli);
		if (num_gp_rand_coef > 0) {
			for (int j = 0; j < num_gp_rand_coef; ++j) {
				std::vector<double> rand_coef_data = re_comps_vecchia[j + 1]->RandCoefData();//First entries are the observed data, then the predicted data
				for (const auto& id : data_indices_per_cluster_pred[cluster_i]) {//TODO: maybe do the following in parallel? (see CalcPredVecchiaPredictedFirstOrder)
					rand_coef_data.push_back(gp_rand_coef_data_pred[j * num_data_pred + id]);
				}
#pragma omp parallel for schedule(static)
				for (int i = 0; i < num_re_pred_cli; ++i) {
					if (j == 0) {
						z_outer_z_obs_neighbors_cluster_i[i] = std::vector<den_mat_t>(num_gp_rand_coef);
					}
					int dim_z = (int)nearest_neighbors_cluster_i[i].size() + 1;
					vec_t coef_vec(dim_z);
					coef_vec(0) = rand_coef_data[num_re_cli + i];
					if ((num_re_cli + i) > 0) {
						for (int ii = 1; ii < dim_z; ++ii) {
							coef_vec(ii) = rand_coef_data[nearest_neighbors_cluster_i[i][ii - 1]];
						}
					}
					z_outer_z_obs_neighbors_cluster_i[i][j] = coef_vec * coef_vec.transpose();
				}
			}
		}
		// Determine Triplet for initializing Bpo and Bp
		std::vector<Triplet_t> entries_init_Bpo, entries_init_Bp;
		for (int i = 0; i < num_re_pred_cli; ++i) {
			entries_init_Bp.push_back(Triplet_t(i, i, 1.));//Put 1 on the diagonal
			for (int inn = 0; inn < (int)nearest_neighbors_cluster_i[i].size(); ++inn) {
				if (nearest_neighbors_cluster_i[i][inn] < num_re_cli) {//nearest neighbor belongs to observed data
					entries_init_Bpo.push_back(Triplet_t(i, nearest_neighbors_cluster_i[i][inn], 0.));
				}
				else {//nearest neighbor belongs to predicted data
					entries_init_Bp.push_back(Triplet_t(i, nearest_neighbors_cluster_i[i][inn] - num_re_cli, 0.));
				}
			}
		}
		Bpo = sp_mat_t(num_re_pred_cli, num_re_cli);
		Bp = sp_mat_t(num_re_pred_cli, num_re_pred_cli);
		Dp = vec_t(num_re_pred_cli);
		Bpo.setFromTriplets(entries_init_Bpo.begin(), entries_init_Bpo.end());//initialize matrices (in order that the code below can be run in parallel)
		Bp.setFromTriplets(entries_init_Bp.begin(), entries_init_Bp.end());
		if (gauss_likelihood) {
			Dp.setOnes();//Put 1 on the diagonal (for nugget effect if gauss_likelihood, see comment below on why we add the nugget effect variance irrespective of 'predict_response')
		}
		else {
			Dp.setZero();
		}
		bool var_on_diag = re_comps_vecchia[0]->VarianceOnDiagonal();
		if (!var_on_diag) {
			CHECK(!distances_saved);
		}
#pragma omp parallel
		{
			// workspaces of a thread, which keep their memory from one point to the next, except for the covariance matrices,
			//	which 'CalculateCovMat()' allocates anew
			den_mat_t cov_mat_obs_neighbors, cov_mat_between_neighbors;
			den_mat_t cov_grad_dummy; //not used, just as mock argument for functions below
			const std::vector<int> calc_grad_index_dummy;
			den_mat_t coords_i, coords_nn_i, A_i, solution, product;
			vec_t coords_i_vec;
			std::vector<int> ind_i(1);
			Eigen::LLT<den_mat_t> chol_fact_between_neighbors;
			den_mat_t cov_mat_obs_neighbors_j, cov_mat_between_neighbors_j;
			den_mat_t sigma_ip_inv_cross_cov_neighbors;
			std::vector<int> ind_pred(1);
#pragma omp for schedule(static)
			for (int i = 0; i < num_re_pred_cli; ++i) {
				int num_nn = (int)nearest_neighbors_cluster_i[i].size();
				for (int j = 0; j < num_gp_total; ++j) {
					if (j == 0) {
						if (!distances_saved) {
							ind_i[0] = num_re_cli + i;
							coords_i = coords_all(ind_i, Eigen::all);
							coords_nn_i = coords_all(nearest_neighbors_cluster_i[i], Eigen::all);
						}
						re_comps_vecchia[j]->CalcSigmaAndSigmaGradVecchia(dist_obs_neighbors_cluster_i[i], coords_i, coords_nn_i,
							cov_mat_obs_neighbors, &cov_grad_dummy, false, true, 1., false, calc_grad_index_dummy);//write on matrices directly for first GP component
						re_comps_vecchia[j]->CalcSigmaAndSigmaGradVecchia(dist_between_neighbors_cluster_i[i], coords_nn_i, coords_nn_i,
							cov_mat_between_neighbors, &cov_grad_dummy, false, true, 1., true, calc_grad_index_dummy);
						// Residual process of full-scale Vecchia approximation
						if (gp_approx == "full_scale_vecchia") {
							ind_pred[0] = i;
							// Cross-covariance neighbors and inducing points
							sigma_ip_inv_cross_cov_neighbors.resize(chol_ip_cross_cov_obs.rows(), num_nn);
							for (int inn = 0; inn < num_nn; ++inn) {
								if (nearest_neighbors_cluster_i[i][inn] < num_re_cli) {//nearest neighbor belongs to observed data
									sigma_ip_inv_cross_cov_neighbors.col(inn) = chol_ip_cross_cov_obs.col(nearest_neighbors_cluster_i[i][inn]);
								}
								else {
									sigma_ip_inv_cross_cov_neighbors.col(inn) = chol_ip_cross_cov_pred.col(nearest_neighbors_cluster_i[i][inn] - num_re_cli);
								}
							}
							product.noalias() = sigma_ip_inv_cross_cov_neighbors.transpose() * chol_ip_cross_cov_pred(Eigen::all, ind_pred);
							cov_mat_obs_neighbors -= product;
							product.noalias() = sigma_ip_inv_cross_cov_neighbors.transpose() * sigma_ip_inv_cross_cov_neighbors;
							cov_mat_between_neighbors -= product;
						}
					}//end if j == 0
					else {//random coefficient GPs
						re_comps_vecchia[j]->CalcSigmaAndSigmaGradVecchia(dist_obs_neighbors_cluster_i[i], coords_i, coords_nn_i,
							cov_mat_obs_neighbors_j, &cov_grad_dummy, false, true, 1., false, calc_grad_index_dummy);
						re_comps_vecchia[j]->CalcSigmaAndSigmaGradVecchia(dist_between_neighbors_cluster_i[i], coords_nn_i, coords_nn_i,
							cov_mat_between_neighbors_j, &cov_grad_dummy, false, true, 1., true, calc_grad_index_dummy);
						//multiply by coefficient matrix
						cov_mat_obs_neighbors_j.array() *= (z_outer_z_obs_neighbors_cluster_i[i][j - 1].block(1, 0, num_nn, 1)).array();
						cov_mat_between_neighbors_j.array() *= (z_outer_z_obs_neighbors_cluster_i[i][j - 1].block(1, 1, num_nn, num_nn)).array();
						cov_mat_obs_neighbors += cov_mat_obs_neighbors_j;
						cov_mat_between_neighbors += cov_mat_between_neighbors_j;
					}
				}//end loop over components j
				//Calculate matrices A and D as well as their derivatives
				//1. add first summand of matrix D (ZCZ^T_{ii})
				for (int j = 0; j < num_gp_total; ++j) {
					double d_comp_j;
					if (var_on_diag) {
						d_comp_j = re_comps_vecchia[j]->GetMarginalVariance();
					}
					else {
						coords_i_vec = coords_all.row(num_re_cli + i);
						d_comp_j = re_comps_vecchia[j]->CalculateCovarianceOneEntry(coords_i_vec, coords_i_vec);
					}
					if (j > 0) {//random coefficient
						d_comp_j *= z_outer_z_obs_neighbors_cluster_i[i][j - 1](0, 0);
					}
					Dp[i] += d_comp_j;
				}
				if (gp_approx == "full_scale_vecchia") {
					Dp[i] -= chol_ip_cross_cov_pred.col(i).array().square().sum();
				}
				//2. remaining terms
				if (gauss_likelihood) {
					for (int ii = 0; ii < num_nn; ++ii) {
						if (weights != nullptr && nearest_neighbors_cluster_i[i][ii] < num_re_cli) {
							cov_mat_between_neighbors(ii, ii) += 1. / weights[nearest_neighbors_cluster_i[i][ii]];
						}
						else {
							cov_mat_between_neighbors(ii, ii) += 1.;//add nugget effect
						}
					}
					//Note: we add the nugget effect variance irrespective of 'predict_response' since (i) this is numerically more stable and
					//	(ii) otherwise we would have to add it only for the neighbors in the observed training data if predict_response == false
					//	If predict_response == false, the nugget variance is simply subtracted from the predictive covariance matrix later again.
				}
				else {
					cov_mat_between_neighbors.diagonal().array() *= JITTER_MULT_VECCHIA;//Avoid numerical problems when there is no nugget effect
				}
				chol_fact_between_neighbors.compute(cov_mat_between_neighbors);
				solution = chol_fact_between_neighbors.solve(cov_mat_obs_neighbors);
				A_i = solution.transpose();
				for (int inn = 0; inn < num_nn; ++inn) {
					if (nearest_neighbors_cluster_i[i][inn] < num_re_cli) {//nearest neighbor belongs to observed data
						Bpo.coeffRef(i, nearest_neighbors_cluster_i[i][inn]) -= A_i(0, inn);
					}
					else {
						Bp.coeffRef(i, nearest_neighbors_cluster_i[i][inn] - num_re_cli) -= A_i(0, inn);
					}
				}
				product.noalias() = A_i * cov_mat_obs_neighbors;
				Dp[i] -= product(0, 0);
			}//end loop over data i
		}
		// row-major
		sp_mat_rm_t Bpo_rm = sp_mat_rm_t(Bpo);
		sp_mat_rm_t Bp_rm = sp_mat_rm_t(Bp);
		if (gauss_likelihood) {
			if (gp_approx == "full_scale_vecchia") {
				const den_mat_t* sigma_cross_cov = re_comps_cross_cov_cluster_i[0]->GetSigmaPtr();
				vec_t vecchia_y = chol_fact_sigma_woodbury_cluster_i.solve((*sigma_cross_cov).transpose() * (Bt_D_inv_cluster_i * (B_cluster_i * y_cluster_i)));
				pred_mean = -Bpo_rm * (y_cluster_i - (*sigma_cross_cov) * vecchia_y);
				if (!CondObsOnly) {
					sp_L_solve(Bp.valuePtr(), Bp.innerIndexPtr(), Bp.outerIndexPtr(), num_re_pred_cli, pred_mean.data());
				}
				pred_mean += cross_cov_pred_ip * vecchia_y;
				if (calc_pred_cov || calc_pred_var) {
					// The predictive covariance is Bp^-1 Dp Bp^-T + H S^-1 H^T with H = Sigma_pm + Bp^-1 Bpo Sigma_nm (Bpo contains the
					//	negative regression coefficients of the Vecchia approximation) and S = Sigma_m + Sigma_mn B^T D^-1 B Sigma_nm, whose
					//	Cholesky factor is 'chol_fact_sigma_woodbury_cluster_i'. Both summands are positive semidefinite, and there are no
					//	cancellations of terms of the order of the marginal variance
					den_mat_t H(num_re_pred_cli, (*sigma_cross_cov).cols());
#pragma omp parallel for schedule(static)
					for (int i = 0; i < (*sigma_cross_cov).cols(); ++i) {
						H.col(i) = Bpo_rm * (*sigma_cross_cov).col(i);
					}
					if (CondObsOnly) {
						if (calc_pred_cov) {
							pred_cov = Dp.asDiagonal();
						}
						if (calc_pred_var) {
							pred_var = Dp;
						}
					}
					else {
						TriangularSolve<sp_mat_t, den_mat_t, den_mat_t>(Bp, H, H, false);
						if (calc_pred_cov) {
							CalcLInvDLInvT(Bp, Dp, pred_cov);
						}
						if (calc_pred_var) {
							CalcDiagLInvDLInvT(Bp, Dp, pred_var);
						}
					}
					H += cross_cov_pred_ip;
					den_mat_t L_inv_Ht;// L^-1 H^T for S = L L^T
					TriangularSolveGivenCholesky<chol_den_mat_t, den_mat_t, den_mat_t, den_mat_t>(chol_fact_sigma_woodbury_cluster_i,
						H.transpose(), L_inv_Ht, false);
					if (calc_pred_cov) {
						if (num_re_pred_cli > 10000) {
							Log::REInfo("The computational complexity and the storage of the predictive covariance martix heavily depend on the number of prediction location. "
								"Therefore, if this number is large we recommend only computing the predictive variances ");
						}
						pred_cov.noalias() += L_inv_Ht.transpose() * L_inv_Ht;
					}
					if (calc_pred_var) {
						pred_var += L_inv_Ht.colwise().squaredNorm().transpose();
					}
				}
			} // end FSVA
			else {
				pred_mean = -Bpo * y_cluster_i;
				if (!CondObsOnly) {
					sp_L_solve(Bp.valuePtr(), Bp.innerIndexPtr(), Bp.outerIndexPtr(), num_re_pred_cli, pred_mean.data());
				}
				if (calc_pred_cov || calc_pred_var) {
					if (calc_pred_var) {
						pred_var = vec_t(num_re_pred_cli);
					}
					if (CondObsOnly) {
						if (calc_pred_cov) {
							pred_cov = Dp.asDiagonal();
						}
						if (calc_pred_var) {
							pred_var = Dp;
						}
					}
					else {
						if (calc_pred_cov) {
							CalcLInvDLInvT(Bp, Dp, pred_cov);
						}
						if (calc_pred_var) {
							CalcDiagLInvDLInvT(Bp, Dp, pred_var);
						}
					}
				}//end calc_pred_cov || calc_pred_var
			}// end Vecchia
		}//end if gauss_likelihood
		den_mat_t samples_id_IP;
		// Samples B^-1 D^(1/2) z are obtained by triangular solves with B, since B^-1 is not sparse
		if (sample_posterior) {
			post_samples_id.resize(num_re_pred_cli, num_post_samples);
			GenRandVecNormalParallel(base_seed, run_id, post_samples_id);
			post_samples_id = Dp.cwiseSqrt().asDiagonal() * post_samples_id;
			if (!CondObsOnly) {
				TriangularSolve<sp_mat_t, den_mat_t, den_mat_t>(Bp, post_samples_id, post_samples_id, false);
			}
			if (gp_approx == "full_scale_vecchia") {
				//// Matheron approach
				/// Joint samples
				// IP-Part
				samples_id_IP.resize((int)chol_ip_cross_cov_obs.rows(), num_post_samples);
				GenRandVecNormalParallel(base_seed, run_id, samples_id_IP);
				den_mat_t joint_samples_id_IP_pred = chol_ip_cross_cov_pred.transpose() * samples_id_IP;
				den_mat_t joint_samples_id_IP_obs = chol_ip_cross_cov_obs.transpose() * samples_id_IP;
				// Vecchia-Part
				den_mat_t joint_samples_id_Vecchia_obs((int)chol_ip_cross_cov_obs.cols(), num_post_samples);
				GenRandVecNormalParallel(base_seed, run_id, joint_samples_id_Vecchia_obs);
				const vec_t D_sqrt = D_inv_cluster_i.diagonal().cwiseInverse().cwiseSqrt();
				joint_samples_id_Vecchia_obs = D_sqrt.asDiagonal() * joint_samples_id_Vecchia_obs;
				TriangularSolve<sp_mat_rm_t, den_mat_t, den_mat_t>(B_cluster_i, joint_samples_id_Vecchia_obs, joint_samples_id_Vecchia_obs, false);
				den_mat_t joint_samples_id_Vecchia_pred = post_samples_id;
				den_mat_t B_po_joint_samples_id_Vecchia_obs(num_re_pred_cli, num_post_samples);
#pragma omp parallel for schedule(static)
				for (int i = 0; i < num_post_samples; ++i) {
					B_po_joint_samples_id_Vecchia_obs.col(i) = Bpo_rm * joint_samples_id_Vecchia_obs.col(i);
				}
				if (!CondObsOnly) {
					TriangularSolve<sp_mat_t, den_mat_t, den_mat_t>(Bp, B_po_joint_samples_id_Vecchia_obs, B_po_joint_samples_id_Vecchia_obs, false);
				}
				joint_samples_id_Vecchia_pred -= B_po_joint_samples_id_Vecchia_obs;
				// Combined
				den_mat_t joint_samples_id_obs = joint_samples_id_IP_obs + joint_samples_id_Vecchia_obs;
				den_mat_t joint_samples_id_pred = joint_samples_id_IP_pred + joint_samples_id_Vecchia_pred;
				/// Matheron step
				const den_mat_t* sigma_cross_cov = re_comps_cross_cov_cluster_i[0]->GetSigmaPtr();
				den_mat_t y_minus_joint_samples_id_obs = -joint_samples_id_obs;
				den_mat_t vecchia_y_minus_joint_samples_id_obs((*sigma_cross_cov).cols(), num_post_samples);
#pragma omp parallel for schedule(static)   
				for (int i = 0; i < num_post_samples; ++i) {
					vecchia_y_minus_joint_samples_id_obs.col(i) = chol_fact_sigma_woodbury_cluster_i.solve((*sigma_cross_cov).transpose() * (Bt_D_inv_cluster_i * (B_cluster_i * y_minus_joint_samples_id_obs.col(i))));
				}
#pragma omp parallel for schedule(static)   
				for (int i = 0; i < num_post_samples; ++i) {
					post_samples_id.col(i) = - Bpo_rm * (y_minus_joint_samples_id_obs.col(i) - (*sigma_cross_cov) * vecchia_y_minus_joint_samples_id_obs.col(i));
				}
				if (!CondObsOnly) {
					TriangularSolve<sp_mat_t, den_mat_t, den_mat_t>(Bp, post_samples_id, post_samples_id, false);
				}
				post_samples_id += cross_cov_pred_ip * vecchia_y_minus_joint_samples_id_obs;
				post_samples_id += joint_samples_id_pred;
			}
		}//end sample_posterior
		if (sample_prior) {
			prior_samples_id.resize(num_re_cli, num_prior_samples);
			GenRandVecNormalParallel(base_seed, run_id, prior_samples_id);
			const vec_t D_sqrt = D_inv_prior_cluster_i.diagonal().cwiseInverse().cwiseSqrt();
			prior_samples_id = D_sqrt.asDiagonal() * prior_samples_id;
			TriangularSolve<sp_mat_rm_t, den_mat_t, den_mat_t>(B_prior_cluster_i, prior_samples_id, prior_samples_id, false);
			if (gp_approx == "full_scale_vecchia") {
				// IP-Part
				samples_id_IP.resize((int)chol_ip_cross_cov_obs.rows(), num_prior_samples);
				GenRandVecNormalParallel(base_seed, run_id, samples_id_IP);
				prior_samples_id.noalias() += chol_ip_cross_cov_obs.transpose() * samples_id_IP;
			}
		}//end sample_prior
		if (gauss_likelihood) {
			//release matrices that are not needed anymore
			Bpo.resize(0, 0);
			Bp.resize(0, 0);
			if (!sample_posterior) {
				Dp.resize(0);//Dp is needed afterwards for removing the nugget effect from samples of the latent process
			}
		}
	}//end CalcPredVecchiaObservedFirstOrder

	void CalcPredVecchiaPredictedFirstOrder(data_size_t cluster_i,
		int num_data_pred,
		std::map<data_size_t, std::vector<int>>& data_indices_per_cluster_pred,
		const den_mat_t& gp_coords_mat_obs,
		const den_mat_t& gp_coords_mat_pred,
		const double* gp_rand_coef_data_pred,
		int num_neighbors_pred,
		const string_t& vecchia_neighbor_selection,
		std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_vecchia,
		int num_gp_rand_coef,
		int num_gp_total,
		const vec_t& y_cluster_i,
		const double* weights,
		RNG_t& rng,
		bool calc_pred_cov,
		bool calc_pred_var,
		vec_t& pred_mean,
		den_mat_t& pred_cov,
		vec_t& pred_var,
		bool save_distances_isotropic_cov_fct,
		bool GPU_use) {
		int num_data_cli = (int)gp_coords_mat_obs.rows();
		int num_data_pred_cli = (int)gp_coords_mat_pred.rows();
		int num_data_tot = num_data_cli + num_data_pred_cli;
		//Find nearest neighbors
		den_mat_t coords_all(num_data_tot, gp_coords_mat_obs.cols());
		coords_all << gp_coords_mat_pred, gp_coords_mat_obs;
		std::vector<std::vector<int>> nearest_neighbors_cluster_i(num_data_tot);
		std::vector<den_mat_t> dist_obs_neighbors_cluster_i(num_data_tot);
		std::vector<den_mat_t> dist_between_neighbors_cluster_i(num_data_tot);
		bool check_has_duplicates = false;
		std::shared_ptr<RECompGP<den_mat_t>> re_comp = re_comps_vecchia[0];
		bool distances_saved = re_comp->HasIsotropicCovFct() && save_distances_isotropic_cov_fct;
		bool scale_coordinates = re_comp->UseScaledCoordinates();
		den_mat_t coords_scaled;
		if (scale_coordinates) {
			const vec_t pars = re_comp->CovPars();
			re_comp->ScaleCoordinates(pars, coords_all, coords_scaled);
		}
		if (vecchia_neighbor_selection == "correlation") {
			den_mat_t chol_ip_cross_cov;
			find_nearest_neighbors_Vecchia_FSA_fast(coords_all, num_data_tot, num_neighbors_pred, chol_ip_cross_cov, nullptr,
				vecchia_neighbor_selection, re_comps_vecchia, nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i,
				dist_between_neighbors_cluster_i, 0, -1, check_has_duplicates, distances_saved, true, num_data_tot, GPU_use);
		}
		else if (!scale_coordinates) {
			find_nearest_neighbors_Vecchia_fast_AR1Aware(coords_all, num_data_tot, num_neighbors_pred,
				nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i, dist_between_neighbors_cluster_i, 0, -1, check_has_duplicates,
				vecchia_neighbor_selection, rng, distances_saved, GPU_use, re_comp);
		}
		else {
			find_nearest_neighbors_Vecchia_fast(coords_scaled, num_data_tot, num_neighbors_pred,
				nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i, dist_between_neighbors_cluster_i, 0, -1, check_has_duplicates,
				vecchia_neighbor_selection, rng, distances_saved, GPU_use);
		}
		//Prepare data for random coefficients
		std::vector<std::vector<den_mat_t>> z_outer_z_obs_neighbors_cluster_i(num_data_tot);
		if (num_gp_rand_coef > 0) {
			for (int j = 0; j < num_gp_rand_coef; ++j) {
				std::vector<double> rand_coef_data(num_data_tot);//First entries are the predicted data, then the observed data
#pragma omp parallel for schedule(static)
				for (int i = 0; i < num_data_pred_cli; ++i) {
					rand_coef_data[i] = gp_rand_coef_data_pred[j * num_data_pred + data_indices_per_cluster_pred[cluster_i][i]];
				}
#pragma omp parallel for schedule(static)
				for (int i = 0; i < num_data_cli; ++i) {
					rand_coef_data[num_data_pred_cli + i] = re_comps_vecchia[j + 1]->RandCoefData()[i];
				}
#pragma omp parallel for schedule(static)
				for (int i = 0; i < num_data_tot; ++i) {
					if (j == 0) {
						z_outer_z_obs_neighbors_cluster_i[i] = std::vector<den_mat_t>(num_gp_rand_coef);
					}
					int dim_z = (int)nearest_neighbors_cluster_i[i].size() + 1;
					vec_t coef_vec(dim_z);
					coef_vec(0) = rand_coef_data[i];
					if (i > 0) {
						for (int ii = 1; ii < dim_z; ++ii) {
							coef_vec(ii) = rand_coef_data[nearest_neighbors_cluster_i[i][ii - 1]];
						}
					}
					z_outer_z_obs_neighbors_cluster_i[i][j] = coef_vec * coef_vec.transpose();
				}
			}
		}
		// Determine Triplet for initializing Bo, Bop, and Bp
		std::vector<Triplet_t> entries_init_Bo, entries_init_Bop, entries_init_Bp;
		for (int i = 0; i < num_data_pred_cli; ++i) {
			entries_init_Bp.push_back(Triplet_t(i, i, 1.));//Put 1 on the diagonal
			for (int inn = 0; inn < (int)nearest_neighbors_cluster_i[i].size(); ++inn) {
				entries_init_Bp.push_back(Triplet_t(i, nearest_neighbors_cluster_i[i][inn], 0.));
			}
		}
		for (int i = 0; i < num_data_cli; ++i) {
			entries_init_Bo.push_back(Triplet_t(i, i, 1.));//Put 1 on the diagonal
			for (int inn = 0; inn < (int)nearest_neighbors_cluster_i[i + num_data_pred_cli].size(); ++inn) {
				if (nearest_neighbors_cluster_i[i + num_data_pred_cli][inn] < num_data_pred_cli) {//nearest neighbor belongs to predicted data
					entries_init_Bop.push_back(Triplet_t(i, nearest_neighbors_cluster_i[i + num_data_pred_cli][inn], 0.));
				}
				else {//nearest neighbor belongs to predicted data
					entries_init_Bo.push_back(Triplet_t(i, nearest_neighbors_cluster_i[i + num_data_pred_cli][inn] - num_data_pred_cli, 0.));
				}
			}
		}
		sp_mat_t Bo(num_data_cli, num_data_cli);
		sp_mat_t Bop(num_data_cli, num_data_pred_cli);
		sp_mat_t Bp(num_data_pred_cli, num_data_pred_cli);
		Bo.setFromTriplets(entries_init_Bo.begin(), entries_init_Bo.end());//initialize matrices (in order that the code below can be run in parallel)
		Bop.setFromTriplets(entries_init_Bop.begin(), entries_init_Bop.end());
		Bp.setFromTriplets(entries_init_Bp.begin(), entries_init_Bp.end());
		vec_t Do_inv(num_data_cli);
		vec_t Dp_inv(num_data_pred_cli);
		if (weights != nullptr) {
			for (int i = 0; i < num_data_cli; ++i) {
				Do_inv[i] = 1. / weights[i];//Put observation-specific nugget on the diagonal
			}
		}
		else {
			Do_inv.setOnes();//Put 1 on the diagonal (for nugget effect)
		}
		Dp_inv.setOnes();
		bool var_on_diag = re_comps_vecchia[0]->VarianceOnDiagonal();
		if (!var_on_diag) {
			CHECK(!distances_saved);
		}
#pragma omp parallel
		{
			// workspaces of a thread, which keep their memory from one point to the next, except for the covariance matrices,
			//	which 'CalculateCovMat()' allocates anew
			den_mat_t cov_mat_obs_neighbors, cov_mat_between_neighbors;
			den_mat_t cov_grad_dummy; //not used, just as mock argument for functions below
			const std::vector<int> calc_grad_index_dummy;
			den_mat_t coords_i, coords_nn_i, A_i, solution, product;
			vec_t coords_i_vec;
			std::vector<int> ind_i(1);
			Eigen::LLT<den_mat_t> chol_fact_between_neighbors;
			den_mat_t cov_mat_obs_neighbors_j, cov_mat_between_neighbors_j;
#pragma omp for schedule(static)
			for (int i = 0; i < num_data_tot; ++i) {
				int num_nn = (int)nearest_neighbors_cluster_i[i].size();
				//define covariance and gradient matrices
				if (i > 0) {
					for (int j = 0; j < num_gp_total; ++j) {
						if (j == 0) {
							if (!distances_saved) {
								ind_i[0] = i;
								coords_i = coords_all(ind_i, Eigen::all);
								coords_nn_i = coords_all(nearest_neighbors_cluster_i[i], Eigen::all);
							}
							re_comps_vecchia[j]->CalcSigmaAndSigmaGradVecchia(dist_obs_neighbors_cluster_i[i], coords_i, coords_nn_i,
								cov_mat_obs_neighbors, &cov_grad_dummy, false, true, 1., false, calc_grad_index_dummy);//write on matrices directly for first GP component
							re_comps_vecchia[j]->CalcSigmaAndSigmaGradVecchia(dist_between_neighbors_cluster_i[i], coords_nn_i, coords_nn_i,
								cov_mat_between_neighbors, &cov_grad_dummy, false, true, 1., true, calc_grad_index_dummy);
						}
						else {//random coefficient GPs
							re_comps_vecchia[j]->CalcSigmaAndSigmaGradVecchia(dist_obs_neighbors_cluster_i[i], coords_i, coords_nn_i,
								cov_mat_obs_neighbors_j, &cov_grad_dummy, false, true, 1., false, calc_grad_index_dummy);
							re_comps_vecchia[j]->CalcSigmaAndSigmaGradVecchia(dist_between_neighbors_cluster_i[i], coords_nn_i, coords_nn_i,
								cov_mat_between_neighbors_j, &cov_grad_dummy, false, true, 1., true, calc_grad_index_dummy);
							//multiply by coefficient matrix
							cov_mat_obs_neighbors_j.array() *= (z_outer_z_obs_neighbors_cluster_i[i][j - 1].block(1, 0, num_nn, 1)).array();
							cov_mat_between_neighbors_j.array() *= (z_outer_z_obs_neighbors_cluster_i[i][j - 1].block(1, 1, num_nn, num_nn)).array();
							cov_mat_obs_neighbors += cov_mat_obs_neighbors_j;
							cov_mat_between_neighbors += cov_mat_between_neighbors_j;
						}
					}//end loop over components j
				}
				//Calculate matrices A and D as well as their derivatives
				//1. add first summand of matrix D (ZCZ^T_{ii})
				for (int j = 0; j < num_gp_total; ++j) {
					double d_comp_j;
					if (var_on_diag) {
						d_comp_j = re_comps_vecchia[j]->GetMarginalVariance();
					}
					else {
						coords_i_vec = coords_all.row(i);
						d_comp_j = re_comps_vecchia[j]->CalculateCovarianceOneEntry(coords_i_vec, coords_i_vec);
					}
					if (j > 0) {//random coefficient
						d_comp_j *= z_outer_z_obs_neighbors_cluster_i[i][j - 1](0, 0);
					}
					if (i < num_data_pred_cli) {
						Dp_inv[i] += d_comp_j;
					}
					else {
						Do_inv[i - num_data_pred_cli] += d_comp_j;
					}
				}
				//2. remaining terms
				if (i > 0) {
					for (int ii = 0; ii < num_nn; ++ii) {
						if (weights != nullptr && nearest_neighbors_cluster_i[i][ii] >= num_data_pred_cli) {
							cov_mat_between_neighbors(ii, ii) += 1. / weights[nearest_neighbors_cluster_i[i][ii] - num_data_pred_cli];
						}
						else {
							cov_mat_between_neighbors(ii, ii) += 1.;//add nugget effect
						}
					}
					chol_fact_between_neighbors.compute(cov_mat_between_neighbors);
					solution = chol_fact_between_neighbors.solve(cov_mat_obs_neighbors);
					A_i = solution.transpose();
					for (int inn = 0; inn < num_nn; ++inn) {
						if (i < num_data_pred_cli) {
							Bp.coeffRef(i, nearest_neighbors_cluster_i[i][inn]) -= A_i(0, inn);
						}
						else {
							if (nearest_neighbors_cluster_i[i][inn] < num_data_pred_cli) {//nearest neighbor belongs to predicted data
								Bop.coeffRef(i - num_data_pred_cli, nearest_neighbors_cluster_i[i][inn]) -= A_i(0, inn);
							}
							else {
								Bo.coeffRef(i - num_data_pred_cli, nearest_neighbors_cluster_i[i][inn] - num_data_pred_cli) -= A_i(0, inn);
							}
						}
					}
					if (i < num_data_pred_cli) {
						product.noalias() = A_i * cov_mat_obs_neighbors;
						Dp_inv[i] -= product(0, 0);
					}
					else {
						product.noalias() = A_i * cov_mat_obs_neighbors;
						Do_inv[i - num_data_pred_cli] -= product(0, 0);
					}
				}
				if (i < num_data_pred_cli) {
					Dp_inv[i] = 1 / Dp_inv[i];
				}
				else {
					Do_inv[i - num_data_pred_cli] = 1 / Do_inv[i - num_data_pred_cli];
				}
			}//end loop over data i
		}
		sp_mat_t cond_prec = Bp.transpose() * Dp_inv.asDiagonal() * Bp + Bop.transpose() * Do_inv.asDiagonal() * Bop;
		chol_cholmod_sp_mat_t CholFact;
		CholFact.compute(cond_prec);
		vec_t y_aux = Bop.transpose() * (Do_inv.asDiagonal() * (Bo * y_cluster_i));
		pred_mean = -CholFact.solve(y_aux);
		if (calc_pred_cov || calc_pred_var) {
			sp_mat_t cond_prec_chol_inv(num_data_pred_cli, num_data_pred_cli);
			cond_prec_chol_inv.setIdentity();
			TriangularSolveGivenCholesky<chol_cholmod_sp_mat_t, sp_mat_t, sp_mat_t, sp_mat_t>(CholFact, cond_prec_chol_inv, cond_prec_chol_inv, false);
			if (calc_pred_cov) {
				pred_cov = den_mat_t(cond_prec_chol_inv.transpose() * cond_prec_chol_inv);
			}
			if (calc_pred_var) {
				pred_var = vec_t(num_data_pred_cli);
#pragma omp parallel for schedule(static)
				for (int i = 0; i < num_data_pred_cli; ++i) {
					pred_var[i] = (cond_prec_chol_inv.col(i)).dot(cond_prec_chol_inv.col(i));
				}
			}
		}//end calc_pred_cov || calc_pred_var
	}//end CalcPredVecchiaPredictedFirstOrder

	void CalcPredVecchiaLatentObservedFirstOrder(bool CondObsOnly,
		const den_mat_t& gp_coords_mat_obs,
		const den_mat_t& gp_coords_mat_pred,
		int num_neighbors_pred,
		const string_t& vecchia_neighbor_selection,
		std::vector<std::shared_ptr<RECompGP<den_mat_t>>>& re_comps_vecchia,
		const vec_t& y_cluster_i,
		const double* weights,
		RNG_t& rng,
		bool calc_pred_cov,
		bool calc_pred_var,
		bool predict_response,
		vec_t& pred_mean,
		den_mat_t& pred_cov,
		vec_t& pred_var,
		bool save_distances_isotropic_cov_fct,
		bool GPU_use) {
		int num_data_cli = (int)gp_coords_mat_obs.rows();
		CHECK(num_data_cli == re_comps_vecchia[0]->GetNumUniqueREs());
		int num_data_pred_cli = (int)gp_coords_mat_pred.rows();
		int num_data_tot = num_data_cli + num_data_pred_cli;
		//Find nearest neighbors
		den_mat_t coords_all(num_data_cli + num_data_pred_cli, gp_coords_mat_obs.cols());
		coords_all << gp_coords_mat_obs, gp_coords_mat_pred;
		//Determine number of unique observartion locations
		std::vector<int> uniques;//unique points
		std::vector<int> unique_idx;//used for constructing incidence matrix Z_ if there are duplicates
		DetermineUniqueDuplicateCoordsFast(gp_coords_mat_obs, num_data_cli, uniques, unique_idx);
		int num_coord_unique_obs = (int)uniques.size();
		//Determine unique locations (observed and predicted)
		DetermineUniqueDuplicateCoordsFast(coords_all, num_data_tot, uniques, unique_idx);
		int num_coord_unique = (int)uniques.size();
		den_mat_t coords_all_unique;
		if ((int)uniques.size() == num_data_tot) {//no multiple observations at the same locations -> no incidence matrix needed
			coords_all_unique = coords_all;
		}
		else {
			coords_all_unique = coords_all(uniques, Eigen::all);
		}
		//Determine incidence matrices
		sp_mat_t Z_o = sp_mat_t(num_data_cli, uniques.size());
		sp_mat_t Z_p = sp_mat_t(num_data_pred_cli, uniques.size());
		std::vector<Triplet_t> entries_Z_o, entries_Z_p;
		for (int i = 0; i < num_data_tot; ++i) {
			if (i < num_data_cli) {
				entries_Z_o.push_back(Triplet_t(i, unique_idx[i], 1.));
			}
			else {
				entries_Z_p.push_back(Triplet_t(i - num_data_cli, unique_idx[i], 1.));
			}
		}
		Z_o.setFromTriplets(entries_Z_o.begin(), entries_Z_o.end());
		Z_p.setFromTriplets(entries_Z_p.begin(), entries_Z_p.end());
		sp_mat_t R_inv_obs(num_data_cli, num_data_cli);
		std::vector<Triplet_t> entries_R_inv_obs(num_data_cli);
		for (int i = 0; i < num_data_cli; ++i) {
			entries_R_inv_obs[i] = Triplet_t(i, i, weights == nullptr ? 1. : weights[i]);
		}
		R_inv_obs.setFromTriplets(entries_R_inv_obs.begin(), entries_R_inv_obs.end());
		std::vector<std::vector<int>> nearest_neighbors_cluster_i(num_coord_unique);
		std::vector<den_mat_t> dist_obs_neighbors_cluster_i(num_coord_unique);
		std::vector<den_mat_t> dist_between_neighbors_cluster_i(num_coord_unique);
		bool check_has_duplicates = true;
		std::shared_ptr<RECompGP<den_mat_t>> re_comp = re_comps_vecchia[0];
		bool distances_saved = re_comp->HasIsotropicCovFct() && save_distances_isotropic_cov_fct;
		bool scale_coordinates = re_comp->UseScaledCoordinates();
		den_mat_t coords_unique_scaled;
		if (scale_coordinates) {
			const vec_t pars = re_comp->CovPars();
			re_comp->ScaleCoordinates(pars, coords_all_unique, coords_unique_scaled);
		}
		if (CondObsOnly) {//find neighbors among both the observed locations only
			if (vecchia_neighbor_selection == "correlation") {
				den_mat_t chol_ip_cross_cov;
				find_nearest_neighbors_Vecchia_FSA_fast(coords_all_unique, num_coord_unique, num_neighbors_pred, chol_ip_cross_cov, nullptr,
					vecchia_neighbor_selection, re_comps_vecchia, nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i,
					dist_between_neighbors_cluster_i, 0, num_coord_unique_obs - 1, check_has_duplicates, distances_saved,
					false, num_coord_unique_obs, GPU_use);
			}
			else if (!scale_coordinates) {
				find_nearest_neighbors_Vecchia_fast_AR1Aware(coords_all_unique, num_coord_unique, num_neighbors_pred,
					nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i, dist_between_neighbors_cluster_i, 0, num_coord_unique_obs - 1, check_has_duplicates,
					vecchia_neighbor_selection, rng, distances_saved, GPU_use, re_comp);
			}
			else {
				find_nearest_neighbors_Vecchia_fast(coords_unique_scaled, num_coord_unique, num_neighbors_pred,
					nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i, dist_between_neighbors_cluster_i, 0, num_coord_unique_obs - 1, check_has_duplicates,
					vecchia_neighbor_selection, rng, distances_saved, GPU_use);
				coords_unique_scaled.resize(0, 0);
			}
		}
		else {//find neighbors among both the observed and prediction locations
			if (vecchia_neighbor_selection == "correlation") {
				den_mat_t chol_ip_cross_cov;
				find_nearest_neighbors_Vecchia_FSA_fast(coords_all_unique, num_coord_unique, num_neighbors_pred, chol_ip_cross_cov, nullptr,
					vecchia_neighbor_selection, re_comps_vecchia, nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i,
					dist_between_neighbors_cluster_i, 0, -1, check_has_duplicates, distances_saved,
					true, num_coord_unique_obs, GPU_use);
			}
			else if (!scale_coordinates) {
				find_nearest_neighbors_Vecchia_fast_AR1Aware(coords_all_unique, num_coord_unique, num_neighbors_pred,
					nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i, dist_between_neighbors_cluster_i, 0, -1, check_has_duplicates,
					vecchia_neighbor_selection, rng, distances_saved, GPU_use, re_comp);
			}
			else {
				find_nearest_neighbors_Vecchia_fast(coords_unique_scaled, num_coord_unique, num_neighbors_pred,
					nearest_neighbors_cluster_i, dist_obs_neighbors_cluster_i, dist_between_neighbors_cluster_i, 0, -1, check_has_duplicates,
					vecchia_neighbor_selection, rng, distances_saved, GPU_use);
				coords_unique_scaled.resize(0, 0);
			}
		}
		if (check_has_duplicates) {
			Log::REFatal("Duplicates found among training and test coordinates. "
				"This is not supported for predictions with a Vecchia approximation for the latent process ('latent_') ");
		}
		// Determine Triplet for initializing Bpo and Bp
		std::vector<Triplet_t> entries_init_B;
		for (int i = 0; i < num_coord_unique; ++i) {
			entries_init_B.push_back(Triplet_t(i, i, 1.));//Put 1 on the diagonal
			for (int inn = 0; inn < (int)nearest_neighbors_cluster_i[i].size(); ++inn) {
				entries_init_B.push_back(Triplet_t(i, nearest_neighbors_cluster_i[i][inn], 0.));
			}
		}
		sp_mat_t B(num_coord_unique, num_coord_unique);
		B.setFromTriplets(entries_init_B.begin(), entries_init_B.end());//initialize matrices (in order that the code below can be run in parallel)
		vec_t D(num_coord_unique);
		bool var_on_diag = re_comps_vecchia[0]->VarianceOnDiagonal();
		if (!var_on_diag) {
			CHECK(!distances_saved);
		}
#pragma omp parallel
		{
			// workspaces of a thread, which keep their memory from one point to the next, except for the covariance matrices,
			//	which 'CalculateCovMat()' allocates anew
			den_mat_t cov_mat_obs_neighbors, cov_mat_between_neighbors;
			den_mat_t cov_grad_dummy; //not used, just as mock argument for functions below
			const std::vector<int> calc_grad_index_dummy;
			den_mat_t coords_i, coords_nn_i, A_i, solution, product;
			vec_t coords_i_vec;
			std::vector<int> ind_i(1);
			Eigen::LLT<den_mat_t> chol_fact_between_neighbors;
#pragma omp for schedule(static)
			for (int i = 0; i < num_coord_unique; ++i) {
				int num_nn = (int)nearest_neighbors_cluster_i[i].size();
				//define covariance and gradient matrices
				if (i > 0) {
					if (!distances_saved) {
						ind_i[0] = i;
						coords_i = coords_all_unique(ind_i, Eigen::all);
						coords_nn_i = coords_all_unique(nearest_neighbors_cluster_i[i], Eigen::all);
					}
					re_comps_vecchia[0]->CalcSigmaAndSigmaGradVecchia(dist_obs_neighbors_cluster_i[i], coords_i, coords_nn_i,
						cov_mat_obs_neighbors, &cov_grad_dummy, false, true, 1., false, calc_grad_index_dummy);//write on matrices directly for first GP component
					re_comps_vecchia[0]->CalcSigmaAndSigmaGradVecchia(dist_between_neighbors_cluster_i[i], coords_nn_i, coords_nn_i,
						cov_mat_between_neighbors, &cov_grad_dummy, false, true, 1., true, calc_grad_index_dummy);
				}
				//Calculate matrices A and D as well as their derivatives
				//1. add first summand of matrix D (ZCZ^T_{ii})
				if (var_on_diag) {
					D[i] = re_comps_vecchia[0]->GetMarginalVariance();
				}
				else {
					coords_i_vec = coords_all_unique.row(i);
					D[i] = re_comps_vecchia[0]->CalculateCovarianceOneEntry(coords_i_vec, coords_i_vec);
				}
				//2. remaining terms
				if (i > 0) {
					cov_mat_between_neighbors.diagonal().array() *= JITTER_MULT_VECCHIA;//Avoid numerical problems when there is no nugget effect
					chol_fact_between_neighbors.compute(cov_mat_between_neighbors);
					solution = chol_fact_between_neighbors.solve(cov_mat_obs_neighbors);
					A_i = solution.transpose();
					for (int inn = 0; inn < num_nn; ++inn) {
						B.coeffRef(i, nearest_neighbors_cluster_i[i][inn]) -= A_i(0, inn);
					}
					product.noalias() = A_i * cov_mat_obs_neighbors;
					D[i] -= product(0, 0);
				}
			}//end loop over data i
		}
		vec_t D_inv = D.cwiseInverse();
		//Calculate inverse of covariance matrix for observed data using the Woodbury identity
		sp_mat_t Z_o_T_R_inv = Z_o.transpose() * R_inv_obs;
		sp_mat_t M_aux_Woodbury = B.transpose() * D_inv.asDiagonal() * B + Z_o_T_R_inv * Z_o;
		chol_cholmod_sp_mat_t CholFac_M_aux_Woodbury;
		CholFac_M_aux_Woodbury.compute(M_aux_Woodbury);
		if (calc_pred_cov || calc_pred_var) {
			//B^-1 is not sparse, it is only formed for the predictive (co-)variances
			sp_mat_t B_inv(num_coord_unique, num_coord_unique);
			B_inv.setIdentity();
			TriangularSolve<sp_mat_t, sp_mat_t, sp_mat_t>(B, B_inv, B_inv, false);
			sp_mat_t MInvSqrtX_Z_o_T;
			TriangularSolveGivenCholesky<chol_cholmod_sp_mat_t, sp_mat_t, sp_mat_t, sp_mat_t>(CholFac_M_aux_Woodbury, Z_o_T_R_inv, MInvSqrtX_Z_o_T, false);
			sp_mat_t ZoSigmaZoT_plusR_Inv = -MInvSqrtX_Z_o_T.transpose() * MInvSqrtX_Z_o_T + R_inv_obs;
			sp_mat_t Z_p_B_inv = Z_p * B_inv;
			sp_mat_t Z_p_B_inv_D = Z_p_B_inv * D.asDiagonal();
			sp_mat_t ZpSigmaZoT = Z_p_B_inv_D * (B_inv.transpose() * Z_o.transpose());
			sp_mat_t M_aux = ZpSigmaZoT * ZoSigmaZoT_plusR_Inv;
			pred_mean = M_aux * y_cluster_i;
			if (calc_pred_cov) {
				pred_cov = den_mat_t(Z_p_B_inv_D * Z_p_B_inv.transpose() - M_aux * ZpSigmaZoT.transpose());
				if (predict_response) {
					pred_cov.diagonal().array() += 1.;
				}
			}
			if (calc_pred_var) {
				pred_var = vec_t(num_data_pred_cli);
#pragma omp parallel for schedule(static)
				for (int i = 0; i < num_data_pred_cli; ++i) {
					vec_t v1 = Z_p_B_inv_D.row(i);
					vec_t v2 = Z_p_B_inv.row(i);
					vec_t v3 = M_aux.row(i);
					vec_t v4 = ZpSigmaZoT.row(i);
					pred_var[i] = v1.dot(v2) - (v3.dot(v4));
				}
				// the following code does not run correctly on some compilers
//#pragma omp parallel for schedule(static)
				//for (int i = 0; i < num_data_pred_cli; ++i) {
				//	pred_var[i] = (Z_p_B_inv_D.row(i)).dot(Z_p_B_inv.row(i)) - (M_aux.row(i)).dot(ZpSigmaZoT.row(i));
				//}
				if (predict_response) {
					pred_var.array() += 1.;
				}
			}
		}//end calc_pred_cov || calc_pred_var
		else {
			vec_t resp_aux = Z_o_T_R_inv * y_cluster_i;
			vec_t resp_aux2 = CholFac_M_aux_Woodbury.solve(resp_aux);
			resp_aux = R_inv_obs * (y_cluster_i - Z_o * resp_aux2);
			vec_t Sigma_resp_aux = Z_o.transpose() * resp_aux;
			TriangularSolve<sp_mat_t, vec_t, vec_t>(B, Sigma_resp_aux, Sigma_resp_aux, true);
			Sigma_resp_aux.array() *= D.array();
			TriangularSolve<sp_mat_t, vec_t, vec_t>(B, Sigma_resp_aux, Sigma_resp_aux, false);
			pred_mean = Z_p * Sigma_resp_aux;
		}
	}//end CalcPredVecchiaLatentObservedFirstOrder

}  // namespace GPBoost
