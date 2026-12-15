Neighbor searches of Vecchia and VIF approximations
===================================================

Vecchia approximations (``gp_approx = "vecchia"``) and the Vecchia part of VIF approximations (``gp_approx = "vif"``) condition every point on at most ``num_neighbors`` points that come before it in the ordering (see ``vecchia_ordering`` in the `model specification parameters <https://github.com/fabsig/GPBoost/blob/master/docs/Main_parameters.rst#model-specification-parameters>`__). This page describes how GPBoost searches these neighbors. All searches are exact.

Which neighbors are searched
----------------------------

* By default, the neighbors are the nearest points in Euclidean distance. They are searched once when the model is created.

* For ``matern_ard``, ``matern_ard_estimate_shape``, ``gaussian_ard``, ``matern_space_time``, and ``matern_space_time_estimate_shape``, the correlation decreases with the Euclidean distance between the coordinates divided by their range parameters. The neighbors are the nearest points in these scaled coordinates, i.e., the points with the largest correlations, and they are found with the searches for Euclidean neighbors below.

* For ``space_time_gneiting``, ``space_time_gneiting_powered_exponential``, and ``ar1_mf_<base>`` with ``gp_approx = "vecchia"``, the neighbors are the points with the largest absolute correlations. With ``gp_approx = "vecchia_euclidean"`` and with ``gp_approx = "vif"``, they are the nearest points in Euclidean distance.

* With ``gp_approx = "vif_correlation_based"``, the neighbors are the points with the largest absolute correlations of the residual process of the VIF approximation, for all covariance functions.

In the last three cases, the neighbors depend on the covariance parameters. During parameter estimation, they are searched at the start, after iterations 1, 2, 4, 8, and so on, and after convergence. After the search at convergence, the convergence criterion is checked again with the new neighbors, and the optimization continues if it is no longer satisfied. The neighbors of prediction points are found with the same searches as those of the training points.

Euclidean nearest neighbors
---------------------------

* Up to 20 coordinates, the neighbors are searched with a k-d tree. The tree splits the points recursively at the median of the coordinate in which they are spread most, until a node has at most 16 points. Every node stores the bounding box and the smallest index of its points. The search for a point visits the nearer child of a node first. It skips nodes whose bounding box is farther away than the current ``num_neighbors``-th nearest neighbor and nodes without points that come before the point.

* For more than 20 coordinates, the neighbors are searched with the mean-distance-ordered search of Ra and Kim (1993), which is faster than a k-d tree in high dimensions. The points are sorted by the sums of their coordinates, or by their projections on the first principal direction if these sums vary much less than the points. The search for a point visits the other points in this order, starting next to the point and moving in both directions. It stops in a direction once the difference of the projections shows that no nearer point can follow.

* With ``GPU_use = TRUE`` and at least 12 coordinates, the neighbors of all points except the first 1000 are searched on the GPU by comparing every point with all points before it. In measurements with 10^6 points, an NVIDIA RTX 4090, and 16 cores of an AMD EPYC 9554, this was 3 to 40 times faster than the searches on the CPU for 12 to 30 coordinates and slower for 10 coordinates.

Largest correlations
--------------------

These searches rank the points by the correlation distance ``sqrt(1 - |rho|)``, where ``rho`` is the correlation of two points.

* ``space_time_gneiting`` and ``space_time_gneiting_powered_exponential``: The neighbors are searched with a k-d tree over the time, which is the first coordinate, and the spatial coordinates. The covariance is the product of a factor that decreases with the time lag and of a Matern correlation (a powered exponential correlation for ``space_time_gneiting_powered_exponential``) whose argument is the spatial distance divided by a factor that increases with the time lag. For a point and a node of the tree, the first factor is at most its value at the smallest time lag between the point and the bounding box of the node. The spatial correlation is at most its value at the smallest spatial distance and the largest time lag. The search skips a node if the product of these two bounds is smaller than the absolute correlation of the current ``num_neighbors``-th neighbor. To choose the coordinate at which a node is split, the extents of the node in time and space are divided by the time lag and the spatial distance at which the covariance falls to half of the variance. This search runs on the CPU also with ``GPU_use = TRUE``, since it is faster than a comparison of all pairs of points on the GPU.

* ``ar1_mf_<base>`` with an isotropic base covariance function whose correlation decreases with the distance (``exponential``, ``matern``, ``matern_estimate_shape``, ``gaussian``, and ``powered_exponential``): For two points with given fidelity levels, the absolute correlation decreases with the distance between their input coordinates. The neighbors of a point are therefore among the ``num_neighbors`` nearest points before it at each of the two fidelity levels. These points are found with one k-d tree per fidelity level, and the neighbors are the ones among them with the largest absolute correlations.

* Other ``ar1_mf_<base>`` covariance functions (e.g., ``ar1_mf_matern_ard``, ``ar1_mf_hurst``, ``ar1_mf_space_time_gneiting``, and ``ar1_mf_space_time_gneiting_powered_exponential``): Every point is compared with all points before it, on the CPU.

Residual correlations of VIF approximations
-------------------------------------------

With ``gp_approx = "vif_correlation_based"``, the neighbors of the Vecchia part of a VIF approximation are the points with the largest absolute correlations of the residual process, i.e., of the Gaussian process minus its predictive process approximation given the inducing points. Its covariance is ``r(x, y) = c(x, y) - a(x)^T a(y)``, where ``c`` is the covariance function, ``a(x) = L^-1 k(Z, x)``, ``k(Z, x)`` contains the covariances of the inducing points ``Z`` with ``x``, and ``L`` is the Cholesky factor of the covariance matrix of the inducing points. The points are ranked by the correlation distance as above. There are three searches:

* k-d tree, for ``space_time_gneiting``, ``space_time_gneiting_powered_exponential``, and the covariance functions whose correlation decreases with the distance between the coordinates or the scaled coordinates (e.g., ``matern``, ``gaussian``, ``matern_ard``, and ``matern_space_time``): The tree is built over the coordinates, which are scaled by the range parameters for the ARD and space-time covariance functions, with leaves of 32 points. For ``space_time_gneiting`` and ``space_time_gneiting_powered_exponential``, the coordinate at which a node is split is chosen as above. Every node stores the smallest residual variance of its points and, for every inducing point, the smallest and the largest covariance with its points. With the kriging weights ``w(x) = L^-T a(x)``, the low-rank part ``a(x)^T a(y) = w(x)^T k(Z, y)`` lies in an interval that follows from these covariances and the signs of the weights. Together with the smallest and the largest covariance ``c(x, y)`` over the bounding box of the node, this gives an upper bound of the absolute residual correlations of ``x`` with the points of the node, and the search skips nodes as above. Nearby points are searched together in blocks of up to 64 points, which visit the nodes of the tree together. Before the search, every point evaluates its ``2 num_neighbors`` nearest points in the coordinates of the tree and starts with the ``num_neighbors``-th smallest of their correlation distances as the threshold for skipping nodes.

* Comparison of all pairs on the CPU: Every point is compared with all points before it, in blocks of points and candidates, with the low-rank parts calculated as matrix products.

* Comparison of all pairs on the GPU, with ``GPU_use = TRUE``, for ``exponential`` and ``matern`` with smoothness 0.5, 1.5, or 2.5 (also their ARD and space-time versions), ``space_time_gneiting`` with these smoothness values, ``gaussian``, ``gaussian_ard``, and ``powered_exponential``: The first 1000 points are searched on the CPU. On GPUs whose single-precision speed is at least eight times their double-precision speed (e.g., consumer GPUs such as the GeForce RTX series), the Matern covariance functions and ``space_time_gneiting`` first calculate the residual correlations in single precision with bounds of their rounding errors. The candidates that can still be neighbors are then evaluated in double precision, and points for which too many such candidates remain are searched again in double precision. The neighbors are thus the same as with double precision.

For the other covariance functions (e.g., ``hurst`` and ``ar1_mf_<base>``), all pairs are compared on the CPU. For the covariance functions with a k-d tree, how much its bounds prune depends strongly on the covariance parameters and the inducing points. In measurements, they pruned well for space-time data with short correlation ranges and hardly when the inducing points explained most of the variance. The search is therefore chosen anew every time the neighbors are searched:

1. If there are fewer than 128 points to search, or fewer than ``10 m (n_c + n_q)`` pairs of points and candidates (``m`` inducing points, ``n_c`` candidates, ``n_q`` points to search), all pairs are compared, since building the tree would then cost more than about a tenth of a comparison of all pairs. For the training points, this is the case for fewer than about ``40 m`` points.

2. Otherwise, the tree is built and searches the neighbors of 32 sample points at the quantiles of the number of candidates. The number of evaluated candidates plus twice the number of evaluated bounds of nodes, divided by the number of candidates and averaged over the sample, estimates the work of the tree relative to a comparison of all pairs.

3. Without a GPU, the tree searches all points if this estimate is at most 0.25, and otherwise all pairs are compared on the CPU. In measurements with 6 to 64 threads, the ratio of the runtimes of the tree and of a comparison of all pairs was 1.1 to 4.3 times the estimate, and with the threshold 0.25, the tree was not slower in any of them.

4. With ``GPU_use = TRUE`` and a covariance function that the GPU search supports, the tree searches all points if the estimate is at most 0.005, and otherwise all pairs are compared on the GPU. With an NVIDIA RTX 4090 and 16 cores of an AMD EPYC 7763, the tree was faster than the GPU for estimates below 0.006 to 0.011 at 10^6 points.

The three searches calculate the residual correlations with different operations. Points whose residual correlations differ only by rounding errors can therefore be ordered differently by different searches, so that the neighbors can depend on the device and on the search that is chosen.

References
----------

Ra, S.-W. and Kim, J.-K. (1993). A fast mean-distance-ordered partial codebook search algorithm for image vector quantization. *IEEE Transactions on Circuits and Systems II: Analog and Digital Signal Processing*, 40(9), 576-579.
