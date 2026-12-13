/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2020 - 2024 Fabio Sigrist and Tim Gyger. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_GP_UTIL_H_
#define GPB_GP_UTIL_H_
#include <memory>
#include <GPBoost/type_defs.h>
#include <GPBoost/utils.h>
#include <LightGBM/utils/log.h>
using LightGBM::Log;

namespace GPBoost {

	/*!
	* \brief Determine unique locations and map duplicates in coordinates to first occurance of unique locations. Two points are
	*		duplicates if their distance is below EPSILON_NUMBERS. The tolerance is absolute, as in the other checks for duplicates
	*		(e.g., in the neighbor search of the Vecchia approximation), so that whether two points are duplicates does not
	*		depend on the other points
	* \param coords Coordinates
	* \param num_data Number of data points
	* \param[out] uniques Index of unique coordinates / points
	* \param[out] unique_idx Index that indicates for every data point the corresponding unique point. Used for constructing incidence matrix Z_ if there are duplicates
	*/
	void DetermineUniqueDuplicateCoordsFast(const den_mat_t& coords,
		data_size_t num_data,
		std::vector<int>& uniques,
		std::vector<int>& unique_idx);

	/*!
	* \brief Projections of points for the neighbor searches of Ra and Kim (1993), which visit the candidates in the order of their
	*		projections and stop when the squared difference of the projections times 'bound_factor' exceeds the largest squared
	*		distance that is still needed. The projections are the sums of the coordinates (bound_factor = dimension) unless these sums
	*		vary much less than the points, e.g., for points on a line with x_1 + x_2 = const or for coordinates that sum to one. The
	*		candidates would then hardly be pruned, and the projections on the first principal direction of the points are used
	*		instead (bound_factor = 1)
	* \param coords Coordinates
	* \param allow_principal_direction If false, the sums of the coordinates are used in any case
	* \param[out] projections Projections of the points
	* \return bound_factor
	*/
	double ProjectCoordinatesNeighborSearch(const den_mat_t& coords,
		bool allow_principal_direction,
		std::vector<double>& projections);

	/*!
	* \brief Calculate distance matrix (dense matrix)
	* \param coords1 First set of points
	* \param coords2 Second set of points
	* \param only_one_set_of_coords If true, coords1 == coords2, and dist is a symmetric square matrix
	* \param[out] dist Matrix of dimension coords2.rows() x coords1.rows() with distances between all pairs of points in coords1 and coords2 (rows in coords1 and coords2). Often, coords1 == coords2
	*/
	template <class T_mat, typename std::enable_if <std::is_same<den_mat_t, T_mat>::value>::type* = nullptr >
	void CalculateDistances(const den_mat_t& coords1,
		const den_mat_t& coords2,
		bool only_one_set_of_coords,
		den_mat_t& dist) {
		dist = den_mat_t(coords2.rows(), coords1.rows());
		dist.setZero();
#pragma omp parallel for schedule(static)
		for (int i = 0; i < coords2.rows(); ++i) {
			int first_j = 0;
			if (only_one_set_of_coords) {
				dist(i, i) = 0.;
				first_j = i + 1;
			}
			for (int j = first_j; j < coords1.rows(); ++j) {
				dist(i, j) = (coords2.row(i) - coords1.row(j)).lpNorm<2>();
			}
		}
		if (only_one_set_of_coords) {
			dist.triangularView<Eigen::StrictlyLower>() = dist.triangularView<Eigen::StrictlyUpper>().transpose();
		}
	}//end CalculateDistances (dense)
	template <class T_mat, typename std::enable_if <std::is_same<sp_mat_t, T_mat>::value || std::is_same<sp_mat_rm_t, T_mat>::value>::type* = nullptr >
	void CalculateDistances(const den_mat_t& coords1,
		const den_mat_t& coords2,
		bool only_one_set_of_coords,
		T_mat& dist) {
		std::vector<Triplet_t> triplets;
		int n_max_entry;
		if (only_one_set_of_coords) {
			n_max_entry = (int)(coords1.rows() - 1) * (int)coords2.rows();
		}
		else {
			n_max_entry = (int)coords1.rows() * (int)coords2.rows();
		}
		triplets.reserve(n_max_entry);
		//every thread collects its triplets in its own vector and they are concatenated afterwards
		int num_threads;
#ifdef _OPENMP
		num_threads = omp_get_max_threads();
#else
		num_threads = 1;
#endif
		std::vector<std::vector<Triplet_t>> triplets_private(num_threads);
#pragma omp parallel
		{
			int thread_nb;
#ifdef _OPENMP
			thread_nb = omp_get_thread_num();
#else
			thread_nb = 0;
#endif
			std::vector<Triplet_t>& triplets_local = triplets_private[thread_nb];
			triplets_local.reserve((size_t)n_max_entry / (size_t)num_threads + 64);
#pragma omp for schedule(static)
			for (int i = 0; i < coords2.rows(); ++i) {
				int first_j = 0;
				if (only_one_set_of_coords) {
					triplets_local.emplace_back(i, i, 0.);
					first_j = i + 1;
				}
				for (int j = first_j; j < coords1.rows(); ++j) {
					double dist_i_j = (coords2.row(i) - coords1.row(j)).lpNorm<2>();
					triplets_local.emplace_back(i, j, dist_i_j);
					if (only_one_set_of_coords) {
						triplets_local.emplace_back(j, i, dist_i_j);
					}
				}
			}
		}
		for (auto& triplets_local : triplets_private) {
			triplets.insert(triplets.end(), std::make_move_iterator(triplets_local.begin()), std::make_move_iterator(triplets_local.end()));
		}
		dist = T_mat(coords2.rows(), coords1.rows());
		dist.setFromTriplets(triplets.begin(), triplets.end());
		dist.makeCompressed();
	}//end CalculateDistances (sparse)

	/*!
	* \brief Calculate distance matrix when compactly supported covariance functions are used
	* \param coords1 First set of points
	* \param coords2 Second set of points
	* \param only_one_set_of_coords If true, coords1 == coords2, and dist is a symmetric square matrix
	* \param taper_range Range parameter of Wendland covariance function / taper beyond which the covariance is zero, and distances are thus not needed
	* \param show_number_non_zeros If true, the percentage of non-zero values is shown
	* \param[out] dist Matrix of dimension coords2.rows() x coords1.rows() with distances between all pairs of points in coords1 and coords2 (rows in coords1 and coords2). Often, coords1 == coords2
	*/
	template <class T_mat, typename std::enable_if <std::is_same<den_mat_t, T_mat>::value>::type* = nullptr >
	void CalculateDistancesTapering(const den_mat_t& coords1, //(this is a placeholder which is not used, only here for template compatibility)
		const den_mat_t& coords2,
		bool only_one_set_of_coords,
		double,
		bool,
		den_mat_t& dist) {
		CalculateDistances<T_mat>(coords1, coords2, only_one_set_of_coords, dist);
	}//end CalculateDistancesTapering (dense)
	template <class T_mat, typename std::enable_if <std::is_same<sp_mat_t, T_mat>::value || std::is_same<sp_mat_rm_t, T_mat>::value>::type* = nullptr >
	void CalculateDistancesTapering(const den_mat_t& coords1,
		const den_mat_t& coords2,
		bool only_one_set_of_coords,
		double taper_range,
		bool show_number_non_zeros,
		T_mat& dist) {
		std::vector<Triplet_t> triplets;
		int n_max_entry;
		if (only_one_set_of_coords) {
			n_max_entry = 30 * (int)coords1.rows();
		}
		else {
			n_max_entry = 10 * (int)coords1.rows() + 10 * (int)coords2.rows();
		}
		triplets.reserve(n_max_entry);
		//Sort along the sum of the coordinates
		int num_data;
		int dim_coords = (int)coords1.cols();
		double taper_range_square = taper_range * taper_range;
		if (only_one_set_of_coords) {
			num_data = (int)coords1.rows();
		}
		else {
			num_data = (int)(coords1.rows() + coords2.rows());
		}
		// 'coords_sum' are the sums of the coordinates or, if they hardly vary, projections on another direction, see 'ProjectCoordinatesNeighborSearch'
		std::vector<double> coords_sum;
		std::vector<int> sort_sum(num_data);
		double bound_factor;
		if (only_one_set_of_coords) {
			bound_factor = ProjectCoordinatesNeighborSearch(coords1, true, coords_sum);
		}
		else {
			den_mat_t coords_all(num_data, dim_coords);
			coords_all << coords2, coords1;
			bound_factor = ProjectCoordinatesNeighborSearch(coords_all, true, coords_sum);
		}
		SortIndeces<double>(coords_sum, sort_sum);
		std::vector<int> sort_inv_sum(num_data);
#pragma omp parallel for schedule(static)
		for (int i = 0; i < num_data; ++i) {
			sort_inv_sum[sort_sum[i]] = i;
		}
		// Search for and calculate distances that are smaller than taper_range
		//  using a fast approach based on results of Ra and Kim (1993)
		//every thread collects its triplets in its own vector and they are concatenated afterwards
		int num_threads;
#ifdef _OPENMP
		num_threads = omp_get_max_threads();
#else
		num_threads = 1;
#endif
		std::vector<std::vector<Triplet_t>> triplets_private(num_threads);
#pragma omp parallel
		{
			int thread_nb;
#ifdef _OPENMP
			thread_nb = omp_get_thread_num();
#else
			thread_nb = 0;
#endif
			std::vector<Triplet_t>& triplets_local = triplets_private[thread_nb];
#pragma omp for schedule(static)
			for (int i = 0; i < coords2.rows(); ++i) {
				if (only_one_set_of_coords) {
					triplets_local.emplace_back(i, i, 0.);
				}
				bool down = true;
			bool up = true;
			int up_i = sort_inv_sum[i];
			int down_i = sort_inv_sum[i];
			double smd, sed;
			while (up || down) {
				if (down_i == 0) {
					down = false;
				}
				if (up_i == (num_data - 1)) {
					up = false;
				}
				if (down) {
					down_i--;
					if ((only_one_set_of_coords && sort_sum[down_i] > i) ||
						(!only_one_set_of_coords && sort_sum[down_i] >= coords2.rows())) {
						smd = std::pow(coords_sum[sort_sum[down_i]] - coords_sum[i], 2);
						if (smd > bound_factor * taper_range_square) {
							down = false;
						}
						else {
							if (only_one_set_of_coords) {
								sed = (coords1(sort_sum[down_i], Eigen::all) - coords1(i, Eigen::all)).squaredNorm();
							}
							else {
								sed = (coords1(sort_sum[down_i] - coords2.rows(), Eigen::all) - coords2(i, Eigen::all)).squaredNorm();
							}
							if (sed < taper_range_square) {
								double dist_i_j = std::sqrt(sed);
								if (only_one_set_of_coords) {
									triplets_local.emplace_back(i, sort_sum[down_i], dist_i_j);
									triplets_local.emplace_back(sort_sum[down_i], i, dist_i_j);
								}
								else {
									triplets_local.emplace_back(i, sort_sum[down_i] - coords2.rows(), dist_i_j);
								}
							}//end sed < taper_range_square
						}//end smd <= bound_factor * taper_range_square
					}
				}//end down
				if (up) {
					up_i++;
					if ((only_one_set_of_coords && sort_sum[up_i] > i) ||
						(!only_one_set_of_coords && sort_sum[up_i] >= coords2.rows())) {
						smd = std::pow(coords_sum[sort_sum[up_i]] - coords_sum[i], 2);
						if (smd > bound_factor * taper_range_square) {
							up = false;
						}
						else {
							if (only_one_set_of_coords) {
								sed = (coords1(sort_sum[up_i], Eigen::all) - coords1(i, Eigen::all)).squaredNorm();
							}
							else {
								sed = (coords1(sort_sum[up_i] - coords2.rows(), Eigen::all) - coords2(i, Eigen::all)).squaredNorm();
							}
							if (sed < taper_range_square) {
								double dist_i_j = std::sqrt(sed);
								if (only_one_set_of_coords) {
									triplets_local.emplace_back(i, sort_sum[up_i], dist_i_j);
									triplets_local.emplace_back(sort_sum[up_i], i, dist_i_j);
								}
								else {
									triplets_local.emplace_back(i, sort_sum[up_i] - coords2.rows(), dist_i_j);
								}
							}//end sed < taper_range_square
						}//end smd <= bound_factor * taper_range_square
					}
				}//end up
			}//end while (up || down)
		}//end loop over data i
		}//end #pragma omp parallel
		for (auto& triplets_local : triplets_private) {
			triplets.insert(triplets.end(), std::make_move_iterator(triplets_local.begin()), std::make_move_iterator(triplets_local.end()));
		}

// Old, slow version
//#pragma omp parallel for schedule(static)
//		for (int i = 0; i < coords2.rows(); ++i) {
//			int first_j = 0;
//			if (only_one_set_of_coords) {
//#pragma omp critical
//				{
//					triplets.emplace_back(i, i, 0.);
//				}
//				first_j = i + 1;
//			}
//			for (int j = first_j; j < coords1.rows(); ++j) {
//				double dist_i_j = (coords2.row(i) - coords1.row(j)).lpNorm<2>();
//				if (dist_i_j < taper_range) {
//#pragma omp critical
//					{
//						triplets.emplace_back(i, j, dist_i_j);
//						if (only_one_set_of_coords) {
//							triplets.emplace_back(j, i, dist_i_j);
//						}
//					}
//				}
//			}
//		}

		dist = T_mat(coords2.rows(), coords1.rows());
		dist.setFromTriplets(triplets.begin(), triplets.end());
		dist.makeCompressed();
		if (show_number_non_zeros) {
			double prct_non_zero;
			int non_zeros = (int)dist.nonZeros();
			if (only_one_set_of_coords) {
				prct_non_zero = ((double)non_zeros) / coords1.rows() / coords1.rows() * 100.;
				int num_non_zero_row = non_zeros / (int)coords1.rows();
				Log::REInfo("Average number of non-zero entries per row in covariance matrix: %d (%g %%)", num_non_zero_row, prct_non_zero);
			}
			else {
				prct_non_zero = non_zeros / coords1.rows() / coords2.rows() * 100.;
				Log::REInfo("Number of non-zero entries in covariance matrix: %d (%g %%)", non_zeros, prct_non_zero);
			}
		}
	}//end CalculateDistancesTapering (sparse)

	/*!
	* \brief Subtract the inner product M^TM from a matrix Sigma
	* \param[out] Sigma Matrix from which M^TM is subtracted
	* \param M Matrix M
	* \param only_triangular true/false only compute triangular matrix
	*/
	template <class T_mat, typename std::enable_if <std::is_same<den_mat_t, T_mat>::value>::type* = nullptr >
	void SubtractInnerProdFromMat(T_mat& Sigma,
		const den_mat_t& M,
		bool only_triangular) {
		CHECK(Sigma.rows() == M.cols());
		CHECK(Sigma.cols() == M.cols());
#pragma omp parallel for schedule(static)
		for (int i = 0; i < Sigma.rows(); ++i) {
			for (int j = i; j < Sigma.cols(); ++j) {
				Sigma(i, j) -= M.col(i).dot(M.col(j));
				if (!only_triangular) {
					if (j > i) {
						Sigma(j, i) = Sigma(i, j);
					}
				}
			}
		}
	}//end SubtractInnerProdFromMat (dense)
	template <class T_mat, typename std::enable_if <std::is_same<sp_mat_t, T_mat>::value || std::is_same<sp_mat_rm_t, T_mat>::value>::type* = nullptr >
	void SubtractInnerProdFromMat(T_mat & Sigma,
		const den_mat_t & M,
		bool only_triangular) {
		CHECK(Sigma.rows() == M.cols());
		CHECK(Sigma.cols() == M.cols());
#pragma omp parallel for schedule(static)
		for (int k = 0; k < Sigma.outerSize(); ++k) {
			for (typename T_mat::InnerIterator it(Sigma, k); it; ++it) {
				int i = (int)it.row();
				int j = (int)it.col();
				if (i <= j) {
					it.valueRef() -= M.col(i).dot(M.col(j));
					if (!only_triangular) {
						if (i < j) {
							Sigma.coeffRef(j, i) = Sigma.coeff(i, j);
						}
					}
				}
			}
		}
	}//end SubtractInnerProdFromMat (sparse)

	/*!
	* \brief Subtract the product M1^T * M2 from a matrix Sigma
	* \param[out] Sigma Matrix from which M1^T * M2 is subtracted
	* \param M1 Matrix M1
	* \param M2 Matrix M2
	* \param only_triangular true/false only compute triangular matrix
	*/
	template <class T_mat, typename std::enable_if <std::is_same<den_mat_t, T_mat>::value>::type* = nullptr >
	void SubtractProdFromMat(T_mat& Sigma,
		const den_mat_t& M1,
		const den_mat_t& M2,
		bool only_triangular) {
		CHECK(Sigma.rows() == M1.cols());
		CHECK(Sigma.cols() == M2.cols());
#pragma omp parallel for schedule(static)
		for (int i = 0; i < Sigma.rows(); ++i) {
			for (int j = i; j < Sigma.cols(); ++j) {
				Sigma(i, j) -= M1.col(i).dot(M2.col(j));
				if (!only_triangular) {
					if (j > i) {
						Sigma(j, i) = Sigma(i, j);
					}
				}
			}
		}
	}//end SubtractProdFromMat (dense)
	template <class T_mat, typename std::enable_if <std::is_same<sp_mat_t, T_mat>::value || std::is_same<sp_mat_rm_t, T_mat>::value>::type* = nullptr >
	void SubtractProdFromMat(T_mat & Sigma,
		const den_mat_t & M1,
		const den_mat_t & M2,
		bool only_triangular) {
		CHECK(Sigma.rows() == M1.cols());
		CHECK(Sigma.cols() == M2.cols());
#pragma omp parallel for schedule(static)
		for (int k = 0; k < Sigma.outerSize(); ++k) {
			for (typename T_mat::InnerIterator it(Sigma, k); it; ++it) {
				int i = (int)it.row();
				int j = (int)it.col();
				if (i <= j) {
					it.valueRef() -= M1.col(i).dot(M2.col(j));
					if (!only_triangular) {
						if (i < j) {
							Sigma.coeffRef(j, i) = Sigma.coeff(i, j);
						}
					}
				}
			}
		}
	}//end SubtractProdFromMat (sparse)

	/*!
	* \brief Subtract the product M1^T * M2 from a matrix non square Sigma (prediction)
	* \param[out] Sigma Matrix from which M1^T * M2 is subtracted
	* \param M1 Matrix M1
	* \param M2 Matrix M2
	*/
	template <class T_mat, typename std::enable_if <std::is_same<den_mat_t, T_mat>::value>::type* = nullptr >
	void SubtractProdFromNonSqMat(T_mat& Sigma,
		const den_mat_t& M1,
		const den_mat_t& M2) {
		CHECK(Sigma.rows() == M1.cols());
		CHECK(Sigma.cols() == M2.cols());
#pragma omp parallel for schedule(static)
		for (int i = 0; i < Sigma.rows(); ++i) {
			for (int j = 0; j < Sigma.cols(); ++j) {
				Sigma(i, j) -= M1.col(i).dot(M2.col(j));
			}
		}
	}//end SubtractProdFromNonSqMat (dense)
	template <class T_mat, typename std::enable_if <std::is_same<sp_mat_t, T_mat>::value || std::is_same<sp_mat_rm_t, T_mat>::value>::type* = nullptr >
	void SubtractProdFromNonSqMat(T_mat & Sigma,
		const den_mat_t & M1,
		const den_mat_t & M2) {
		CHECK(Sigma.rows() == M1.cols());
		CHECK(Sigma.cols() == M2.cols());
#pragma omp parallel for schedule(static)
		for (int k = 0; k < Sigma.outerSize(); ++k) {
			for (typename T_mat::InnerIterator it(Sigma, k); it; ++it) {
				int i = (int)it.row();
				int j = (int)it.col();
				it.valueRef() -= M1.col(i).dot(M2.col(j));
			}
		}
	}//end SubtractProdFromNonSqMat (sparse)

	/*!
	* \brief Subtract the matrix from a matrix Sigma
	* \param[out] Sigma Matrix from which M is subtracted
	* \param M Matrix
	*/
	template <class T_mat, typename std::enable_if <std::is_same<den_mat_t, T_mat>::value>::type* = nullptr >
	void SubtractMatFromMat(T_mat& Sigma,
		const den_mat_t& M) {
#pragma omp parallel for schedule(static)
		for (int i = 0; i < Sigma.rows(); ++i) {
			for (int j = i; j < Sigma.cols(); ++j) {
				Sigma(i, j) -= M(i, j);
				if (j > i) {
					Sigma(j, i) = Sigma(i, j);
				}
			}
		}
	}//end SubtractMatFromMat (dense)
	template <class T_mat, typename std::enable_if <std::is_same<sp_mat_t, T_mat>::value || std::is_same<sp_mat_rm_t, T_mat>::value>::type* = nullptr >
	void SubtractMatFromMat(T_mat & Sigma,
		const den_mat_t & M) {
#pragma omp parallel for schedule(static)
		for (int k = 0; k < Sigma.outerSize(); ++k) {
			for (typename T_mat::InnerIterator it(Sigma, k); it; ++it) {
				int i = (int)it.row();
				int j = (int)it.col();
				if (i <= j) {
					it.valueRef() -= M(i, j);
					if (i < j) {
						Sigma.coeffRef(j, i) = Sigma.coeff(i, j);
					}
				}
			}
		}
	}//end SubtractMatFromMat (sparse)

	/*
	Calculate the smallest distance between each of the data points and any of the input means.
	* \param means data cluster means that determine the inducing points
	* \param data data coordinates
	* \param[out] distances smallest distance between each of the data points and any of the input means.
	*		Entries that are negative on input are treated as "not yet set" and are always overwritten
	*/
	void closest_distance(const den_mat_t& means,
		const den_mat_t& data,
		vec_t& distances);

	/*
	This is an alternate initialization method based on the [kmeans++](https://en.wikipedia.org/wiki/K-means%2B%2B)
	initialization algorithm.
	* \param data data coordinates
	* \param k Size of inducing points
	* \param gen RNG
	* \param[out] means data cluster means that determine the inducing points
	*/
	void random_plusplus(const den_mat_t& data,
		int k,
		RNG_t& gen,
		den_mat_t& means);

	/*
	One iteration of Lloyd's algorithm: every data point is assigned to its closest mean, and every mean is replaced by the mean of
	its data points.
	* \param data data coordinates
	* \param[out] clusters index of the mean each data point is closest to (the first one if several are equally close)
	* \param[in,out] means data cluster means that determine the inducing points; a mean without data points is not changed
	*/
	void calculate_means(const den_mat_t& data,
		vec_t& clusters,
		den_mat_t& means);

	/*
	This implementation of k-means uses [Lloyd's Algorithm](https://en.wikipedia.org/wiki/Lloyd%27s_algorithm)
	with the [kmeans++](https://en.wikipedia.org/wiki/K-means%2B%2B) used for initializing the means.
	* \param data Coordinates / input features
	* \param k Number of cluster centers (usually = inducing points)
	* \param gen RNG
	* \param[out] means data cluster means that determine the inducing points
	* \param[out] max_int maximal number of iterations
	* \params initial_means_provided If true, means contains intial values for the means
	*/
	void kmeans_plusplus(const den_mat_t& data,
		int k,
		RNG_t& gen,
		den_mat_t& means,
		int max_it,
		bool initial_means_provided);

	/*
	Determines indices of data which is inside a ball with given radius around given point
	* \param data data coordinates
	* \param indices_start indices of data considered
	* \param radius radius of ball
	* \param mid centre of ball
	* \param[out] indices indices of data points inside ball
	*/
	void data_in_ball(const den_mat_t& data,
		const std::vector<int>& indices_start,
		double radius,
		const vec_t& mid,
		std::vector<int>& indices);

	/*
	CoverTree Algorithmus
	* \param data data coordinates
	* \param eps size of cover part
	* \param gen RNG
	* \param[out] means data cluster means that determine the inducing points
	*/
	void CoverTree(const den_mat_t& data,
		double eps,
		RNG_t& gen,
		den_mat_t& means);

	/*!
	* \brief Matrix-multiplication A * B = C (dense)
	* \param A First Matrix
	* \param B Second Matrix
	* \param[out] C = A * B
	* \param GPU_use if false Use CPU
	*/
	void matmul(const den_mat_t& A, const den_mat_t& B, den_mat_t& C, bool GPU_use);

	/*!
	* \brief Matrix-multiplication A^T * B = C (dense) without forming A^T
	* \param A_transposed A.transpose() of a matrix A
	* \param B Second Matrix
	* \param[out] C = A^T * B
	* \param GPU_use if false Use CPU
	*/
	void matmul(const Eigen::Transpose<den_mat_t>& A_transposed, const den_mat_t& B, den_mat_t& C, bool GPU_use);
	void matmul(const Eigen::Transpose<const den_mat_t>& A_transposed, const den_mat_t& B, den_mat_t& C, bool GPU_use);

	/*!
	* \brief A version number that is unique in the process. A matrix that is used in several products on the GPU gets a new one
	*		whenever it changes, so that a product reuses the copy on the GPU of the matrix with the same version
	*/
	int64_t NewMatrixVersion();

	/*! \brief Releases the copy on the GPU of the matrix with version 'version', if there is one */
	void ReleaseMatrixOnGPU(int64_t version);

	/*!
	* \brief Returns the GPU memory that GPBoost keeps for later allocations but no longer uses to the driver, so that other
	*		libraries can use it
	*/
	void ReleaseUnusedGPUMemory();

	/*! \brief Whether a model with GPU_use = true uses the GPU: the library has been built with CUDA and a CUDA device can be used */
	bool CUDAAvailable();

	/*!
	* \brief Matrix-multiplication A^T * diag(d) * B = C (dense) for matrices with many more rows than columns, see 'CalcAtDB()'
	* \param A First Matrix
	* \param d Diagonal of the weight matrix
	* \param B Second Matrix
	* \param[out] C = A^T * diag(d) * B
	* \param GPU_use if false Use CPU
	* \param A_version Version of A from NewMatrixVersion(), with which its copy on the GPU is kept for later products, or -1 if
	*		the copy is not kept
	*/
	void matmul_AtDB(const den_mat_t& A, const vec_t& d, const den_mat_t& B, den_mat_t& C, bool GPU_use, int64_t A_version = -1);

	/*!
	* \brief Symmetric matrix-multiplication A^T * diag(d) * A = C (dense) for a matrix with many more rows than columns, see 'CalcAtDA()'
	* \param A Matrix
	* \param d Diagonal of the weight matrix, nullptr for the identity
	* \param[out] C = A^T * diag(d) * A
	* \param GPU_use if false Use CPU
	* \param A_version Version of A, see matmul_AtDB()
	*/
	void matmul_AtDA(const den_mat_t& A, const vec_t* d, den_mat_t& C, bool GPU_use, int64_t A_version = -1);

	/*!
	* \brief Matrix-multiplication A * B = C (sparse)
	* \param A First Matrix
	* \param B Second Matrix
	* \param[out] C = A * B
	* \param GPU_use if false Use CPU
	*/
	void spmatmul(const sp_mat_rm_t& A, const sp_mat_rm_t& B, sp_mat_rm_t& C, bool GPU_use);

	/*!
	* \brief Linear solve L^{-1} * R = X for given Cholesky factor L
	* \param chol Cholesky factor L
	* \param R_host Right-hand side
	* \param[out] X = L^{-1} * R
	* \param GPU_use if false Use CPU
	*/
	void solve_lower_triangular(const chol_den_mat_t& chol, const den_mat_t& R_host, den_mat_t& X_host, bool GPU_use);

	/*!
	* \brief Linear solve A^{-1} * R = X for given Cholesky factor L of A
	* \param chol Cholesky factor L
	* \param R_host Right-hand side
	* \param[out] X = A^{-1} * R
	* \param GPU_use if false Use CPU
	*/
	void solve_linear_sys(const chol_den_mat_t& chol, const den_mat_t& R_host, den_mat_t& X_host, bool GPU_use);

	/*!
	* \brief Products of the matrices B and D of a Vecchia approximation with the cross-covariance Sigma_nm of a full-scale
	*		Vecchia approximation on the GPU. The Gram matrix is calculated as Sigma_nm^T (B^T D^-1 B Sigma_nm), which equals
	*		(B Sigma_nm)^T (D^-1 B Sigma_nm) of 'CalcGramCrossCovVecchia()' on the CPU up to rounding
	* \param B Matrix B
	* \param D_inv_diag Diagonal of D^-1
	* \param Bt_D_inv B^T D^-1
	* \param cross_cov Sigma_nm
	* \param cross_cov_version Version of Sigma_nm, see matmul_AtDB()
	* \param[out] D_inv_B_cross_cov D^-1 B Sigma_nm
	* \param[out] Bt_D_inv_B_cross_cov B^T D^-1 B Sigma_nm
	* \param[out] gram Sigma_nm^T B^T D^-1 B Sigma_nm
	* \return False if the products have not been calculated on the GPU (no CUDA build or device, or not enough memory)
	*/
	bool VecchiaCrossCovProductsGPU(const sp_mat_rm_t& B,
		const vec_t& D_inv_diag,
		const sp_mat_rm_t& Bt_D_inv,
		const den_mat_t& cross_cov,
		int64_t cross_cov_version,
		den_mat_t& D_inv_B_cross_cov,
		den_mat_t& Bt_D_inv_B_cross_cov,
		den_mat_t& gram);

	/*!
	* \brief Variances of the predictive process of a FITC approximation, i.e., the diagonal of Sigma_nm Sigma_m^-1 Sigma_mn, on the GPU
	* \param chol Cholesky factorization of Sigma_m
	* \param cross_cov Sigma_nm
	* \param cross_cov_version Version of Sigma_nm, see matmul_AtDB()
	* \param[out] variance Diagonal of Sigma_nm Sigma_m^-1 Sigma_mn
	* \return False if the variances have not been calculated on the GPU (no CUDA build or device, or not enough memory)
	*/
	bool PredictiveProcessVarianceGPU(const chol_den_mat_t& chol,
		const den_mat_t& cross_cov,
		int64_t cross_cov_version,
		vec_t& variance);

	/*!
	* \brief Terms of the derivative of a FITC approximation with respect to a covariance parameter on the GPU. With A = Sigma_nm Sigma_m^-1,
	*		the derivative G of Sigma_m, and the derivative C of Sigma_nm, these are 2 a_i^T c_i - a_i^T G a_i for every row i of A and
	*		C, and Sigma_mn diag(d) C. A is calculated in the first call with a version 'cross_cov_sigma_ip_inv_version' and kept on
	*		the GPU for the further calls with this version, until it is released with ReleaseMatrixOnGPU()
	* \param chol Cholesky factorization of Sigma_m
	* \param cross_cov Sigma_nm
	* \param cross_cov_version Version of Sigma_nm, see matmul_AtDB()
	* \param cross_cov_sigma_ip_inv_version Version of A from NewMatrixVersion()
	* \param sigma_ip_grad G
	* \param cross_cov_grad C
	* \param d Diagonal of the weight matrix
	* \param[out] diag_terms 2 a_i^T c_i - a_i^T G a_i
	* \param[out] cross_cov_d_cross_cov_grad Sigma_mn diag(d) C
	* \return False if the terms have not been calculated on the GPU (no CUDA build or device, or not enough memory)
	*/
	bool FITCGradTermsGPU(const chol_den_mat_t& chol,
		const den_mat_t& cross_cov,
		int64_t cross_cov_version,
		int64_t cross_cov_sigma_ip_inv_version,
		const den_mat_t& sigma_ip_grad,
		const den_mat_t& cross_cov_grad,
		const vec_t& d,
		vec_t& diag_terms,
		den_mat_t& cross_cov_d_cross_cov_grad);

}  // namespace GPBoost

#endif   // GPB_GP_UTIL_H_
