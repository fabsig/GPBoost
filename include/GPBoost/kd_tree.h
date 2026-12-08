/*!
* This file is part of GPBoost a C++ library for combining
*	boosting with Gaussian process and mixed effects models
*
* Copyright (c) 2026 Fabio Sigrist. All rights reserved.
*
* Licensed under the Apache License Version 2.0. See LICENSE file in the project root for license information.
*/
#ifndef GPB_KD_TREE_H_
#define GPB_KD_TREE_H_

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

// The functions that the searches on the GPU share with those on the CPU are compiled for both, see cuda_kernel.cu
#ifdef __CUDACC__
#define GPB_HOST_DEVICE __host__ __device__
#else
#define GPB_HOST_DEVICE
#endif

namespace GPBoost {

	/*!
	* \brief Squared Euclidean distance between two points with 'dim' coordinates each. All nearest-neighbor searches of the
	*		Vecchia approximation, on the CPU and on the GPU, calculate the squared distances with this function, such that they
	*		find the same neighbors
	*/
	GPB_HOST_DEVICE inline double SquaredDistance(const double* a,
		const double* b,
		int dim) {
		double squared_distance = 0.;
		for (int k = 0; k < dim; ++k) {
			const double diff = a[k] - b[k];
#ifdef __CUDA_ARCH__
			// nvcc would otherwise contract the multiplication and the addition to a fused multiply-add, which rounds differently
			squared_distance = __dadd_rn(squared_distance, __dmul_rn(diff, diff));
#else
			squared_distance += diff * diff;
#endif
		}
		return squared_distance;
	}

	/*!
	* \brief Inserts a point into the list of the k neighbors with the smallest scores (e.g., squared distances) found so far,
	*		which is sorted by increasing score and, for equal scores, by increasing index. The point is not inserted if it comes
	*		after the last point of the list in this order, which is otherwise dropped
	* \param score Score of the point
	* \param index Index of the point
	* \param k Length of the list
	* \param[out] neighbors Indices of the neighbors, initialized with the largest int
	* \param[out] scores Scores of the neighbors, initialized with infinity
	*/
	GPB_HOST_DEVICE inline void InsertNeighbor(double score,
		int index,
		int k,
		int* neighbors,
		double* scores) {
		if (score > scores[k - 1] || (score == scores[k - 1] && index > neighbors[k - 1])) {
			return;
		}
		int t = k - 1;
		while (t > 0 && (score < scores[t - 1] || (score == scores[t - 1] && index < neighbors[t - 1]))) {
			scores[t] = scores[t - 1];
			neighbors[t] = neighbors[t - 1];
			--t;
		}
		scores[t] = score;
		neighbors[t] = index;
	}

	/*!
	* \brief Nearest neighbors of point i among the points before it (and not after 'end_search_at') with the algorithm of Ra and
	*		Kim (1993), on the CPU and on the GPU. Ties are broken by the index as in the k-d tree, see 'InsertNeighbor'
	* \param bound_factor The candidates are visited in the order of 'coords_sum' until the squared difference to 'coords_sum[i]'
	*		exceeds 'bound_factor' times the largest squared distance among the neighbors, see 'ProjectCoordinatesNeighborSearch'.
	*		The absolute difference is first reduced by 'projection_error' and the squared distance enlarged by its rounding
	*		error, such that rounding does not drop a candidate that is as near as the farthest neighbor, e.g., on a grid
	* \param projection_error Bound of the rounding errors of the differences of 'coords_sum'
	* \param coords Coordinates ('num_data' x 'dim_coords', row-major)
	* \param sort_sum Indices of the points sorted by 'coords_sum'
	* \param sort_inv_sum Positions of the points in 'sort_sum'
	* \param[out] neighbors_i Indices of the neighbors (length 'num_nearest_neighbors'), sorted by increasing squared distance and index
	* \param[out] nn_square_dist Squared distances of the neighbors (length 'num_nearest_neighbors')
	*/
	GPB_HOST_DEVICE inline void find_nearest_neighbors_fast_internal(const int i,
		const int num_data,
		const int num_nearest_neighbors,
		const int end_search_at,
		const double bound_factor,
		const double projection_error,
		const double* coords,
		const int dim_coords,
		const int* sort_sum,
		const int* sort_inv_sum,
		const double* coords_sum,
		int* neighbors_i,
		double* nn_square_dist) {
		for (int j = 0; j < num_nearest_neighbors; ++j) {
			neighbors_i[j] = INT_MAX;
			nn_square_dist[j] = INFINITY;
		}
		const double* coords_i = &coords[(std::size_t)i * dim_coords];
		// bound of the relative rounding errors of the squared distances and of the products in the comparison
		const double rel_error_bound = 1. + 4. * (dim_coords + 4) * DBL_EPSILON;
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
					const double min_diff_sum = fabs(coords_sum[candidate] - coords_sum[i]) - projection_error;
					if (min_diff_sum > 0. && min_diff_sum * min_diff_sum > rel_error_bound * bound_factor * nn_square_dist[num_nearest_neighbors - 1]) {
						down = false;
					}
					else {
						InsertNeighbor(SquaredDistance(&coords[(std::size_t)candidate * dim_coords], coords_i, dim_coords),
							candidate, num_nearest_neighbors, neighbors_i, nn_square_dist);
					}
				}
			}//end down
			if (up) {
				up_i++;
				const int candidate = sort_sum[up_i];
				if (candidate < i && candidate <= end_search_at) {
					const double min_diff_sum = fabs(coords_sum[candidate] - coords_sum[i]) - projection_error;
					if (min_diff_sum > 0. && min_diff_sum * min_diff_sum > rel_error_bound * bound_factor * nn_square_dist[num_nearest_neighbors - 1]) {
						up = false;
					}
					else {
						InsertNeighbor(SquaredDistance(&coords[(std::size_t)candidate * dim_coords], coords_i, dim_coords),
							candidate, num_nearest_neighbors, neighbors_i, nn_square_dist);
					}
				}
			}//end up
		}//end while (up || down)
	}//end find_nearest_neighbors_fast_internal

	/*!
	* \brief k-d tree for the k points with the smallest scores (e.g., the squared distances to a query point) among the points
	*		with an index smaller than a bound, which are the candidate neighbors of the Vecchia approximation. Every node stores
	*		the bounding box of its points and the smallest index among them, so that subtrees without candidates are skipped.
	*		Ties are broken by the index. The search is exact if the lower bound of the scores of the points in a box does not
	*		exceed the score of any of these points, also in floating point arithmetic
	*/
	class KdTree {
	public:
		/*!
		* \brief Builds the tree
		* \param coords Coordinates of the points, the coordinates of one point after another ('num_points' x 'dim', row-major)
		* \param num_points Number of points
		* \param dim Number of coordinates of a point
		* \param point_indices Indices of the points, which are compared with the bound and returned as neighbors (length
		*		'num_points'). If nullptr, the indices are 0, ..., num_points - 1
		*/
		KdTree(const double* coords,
			int num_points,
			int dim,
			const int* point_indices = nullptr);

		/*!
		* \brief Finds the k nearest neighbors of a point, i.e., the points with the smallest squared distances, see 'FindSmallestScores'
		* \param query Coordinates of the point
		*/
		void FindNearestNeighbors(const double* query,
			int bound,
			int k,
			int* neighbors,
			double* squared_distances) const {
			FindSmallestScores(bound, k,
				[query, this](const double* point, int) { return SquaredDistance(point, query, dim_); },
				[query, this](const double* lower, const double* upper) { return BoxSquaredDistance(lower, upper, query, dim_); },
				neighbors, squared_distances);
		}

		/*!
		* \brief Finds the k points with the smallest scores among the points of the tree with an index smaller than 'bound'
		* \param bound Only points with an index smaller than this are neighbors. If there are fewer than k of them, the
		*		remaining entries of 'neighbors' and 'scores' are the largest int and infinity
		* \param k Number of neighbors
		* \param point_score Score of a point, called as point_score(coordinates of the point, index of the point)
		* \param box_bound Lower bound of the scores of the points in a box, called as box_bound(smallest coordinates,
		*		largest coordinates)
		* \param[out] neighbors Indices of the neighbors (length k), sorted by increasing score and index
		* \param[out] scores Scores of the neighbors (length k)
		*/
		template <class PointScore, class BoxBound>
		void FindSmallestScores(int bound,
			int k,
			const PointScore& point_score,
			const BoxBound& box_bound,
			int* neighbors,
			double* scores) const {
			for (int t = 0; t < k; ++t) {
				neighbors[t] = std::numeric_limits<int>::max();
				scores[t] = std::numeric_limits<double>::infinity();
			}
			if (nodes_[0].min_index < bound) {
				SearchSubtree(0, box_bound(&box_lower_[0], &box_upper_[0]), bound, k, point_score, box_bound, neighbors, scores);
			}
		}

		/*!
		* \brief Lower bound of the squared distances of a query point to the points in a box. It is calculated with the same
		*		operations as 'SquaredDistance' for the point of the box that is nearest to the query point and is thus not
		*		larger than the squared distance of any point in the box
		*/
		static double BoxSquaredDistance(const double* lower,
			const double* upper,
			const double* query,
			int dim) {
			double squared_distance = 0.;
			for (int k = 0; k < dim; ++k) {
				double nearest = query[k];
				if (query[k] < lower[k]) {
					nearest = lower[k];
				}
				else if (query[k] > upper[k]) {
					nearest = upper[k];
				}
				const double diff = nearest - query[k];
				squared_distance += diff * diff;
			}
			return squared_distance;
		}

	private:
		struct Node {
			/*! \brief Range of the points of the node in 'index_' and 'coords_' */
			int begin;
			int end;
			/*! \brief Children (-1 for a leaf) */
			int left;
			int right;
			/*! \brief Smallest index of the points of the node */
			int min_index;
		};
		/*! \brief Number of points up to which a node is not split */
		static constexpr int LEAF_SIZE_ = 16;
		int dim_;
		std::vector<Node> nodes_;
		/*! \brief Bounding boxes of the nodes: smallest and largest coordinates (num_nodes x dim, row-major) */
		std::vector<double> box_lower_;
		std::vector<double> box_upper_;
		/*! \brief Indices of the points, ordered such that the points of every node are contiguous */
		std::vector<int> index_;
		/*! \brief Coordinates of the points in the order of 'index_' (row-major) */
		std::vector<double> coords_;

		template <class PointScore, class BoxBound>
		void SearchSubtree(int node,
			double node_bound,
			int bound,
			int k,
			const PointScore& point_score,
			const BoxBound& box_bound,
			int* neighbors,
			double* scores) const {
			// a box with the same bound as the last neighbor can contain a point with the same score and a smaller index
			if (node_bound > scores[k - 1]) {
				return;
			}
			const Node& nd = nodes_[node];
			if (nd.left < 0) {
				for (int j = nd.begin; j < nd.end; ++j) {
					if (index_[j] < bound) {
						InsertNeighbor(point_score(&coords_[(std::size_t)j * dim_], index_[j]), index_[j], k, neighbors, scores);
					}
				}
				return;
			}
			// The child with the smaller bound is searched first. Children without candidates are skipped
			const bool search_left = nodes_[nd.left].min_index < bound;
			const bool search_right = nodes_[nd.right].min_index < bound;
			double left_bound = std::numeric_limits<double>::infinity();
			double right_bound = std::numeric_limits<double>::infinity();
			if (search_left) {
				left_bound = box_bound(&box_lower_[(std::size_t)nd.left * dim_], &box_upper_[(std::size_t)nd.left * dim_]);
			}
			if (search_right) {
				right_bound = box_bound(&box_lower_[(std::size_t)nd.right * dim_], &box_upper_[(std::size_t)nd.right * dim_]);
			}
			if (left_bound <= right_bound) {
				if (search_left) {
					SearchSubtree(nd.left, left_bound, bound, k, point_score, box_bound, neighbors, scores);
				}
				if (search_right) {
					SearchSubtree(nd.right, right_bound, bound, k, point_score, box_bound, neighbors, scores);
				}
			}
			else {
				if (search_right) {
					SearchSubtree(nd.right, right_bound, bound, k, point_score, box_bound, neighbors, scores);
				}
				if (search_left) {
					SearchSubtree(nd.left, left_bound, bound, k, point_score, box_bound, neighbors, scores);
				}
			}
		}//end SearchSubtree
	};

}  // namespace GPBoost

#endif   // GPB_KD_TREE_H_
