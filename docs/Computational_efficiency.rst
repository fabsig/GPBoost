Comments on computational efficiency
====================================

Estimation and prediction with random effects models and Gaussian process (GP) models can be computationally demanding for large data (not just in GPBoost). Below, we list some strategies for computational efficiency. 

* **Gaussian process approximations**: The `GPBoost library implements several scalable GP approximations <https://github.com/fabsig/GPBoost/blob/master/docs/Main_parameters.rst#model-specification-parameters>`__ which can be enabled via the ``gp_approx`` argument.

   * In general, we recommend **Vecchia approximations** (``gp_approx = "vecchia"``). The parameter ``num_neighbors`` controls a trade-off between runtime and accuracy (smaller = faster). See `here <http://arxiv.org/abs/2004.02653>`__ for more information on the methodological background.

   * For higher-dimensional inputs (say > 10), `VIF (Vecchia\-Inducing\-Points Full\-Scale) approximations <https://arxiv.org/abs/2507.05064>`__ (``gp_approx = "vif"``) can be more accurate. The parameters ``num_neighbors`` and ``num_ind_points`` control a trade-off between runtime and accuracy (smaller = faster).

* **Iterative methods** (instead of the Cholesky decomposition) can additionally speed-up computations. These are activated by default when possible. Additional speed-ups can be obtained by **setting the ``cg_max_num_it`` and ``cg_max_num_it_tridiag`` parameters to lower values**, say, 100 or 10 (default = 1000). This can be done by calling the ``set_optim_params`` function prior to running the GPBoost algorithm or by setting this in the ``params`` argument when calling the ``fit`` function of a GPModel. This option is particularly relevant for the GPBoost algorithm.

   * ``gp_model$set_optim_params(params=list(cg_max_num_it = 10, cg_max_num_it_tridiag = 10))`` (R)
   * ``gp_model.set_optim_params(params={"cg_max_num_it": 10, "cg_max_num_it_tridiag": 10})`` (Python)
   * Do some sensitivity checks (try multiple values) to make sure that this does not distort your results.

* **CPU parallelization using OpenMP**

   * GPBoost automatically does CPU parallelization using OpenMP. By default, ``GPModel``\ s use the number of physical performance cores: on CPUs whose cores have different speeds (e.g., the performance and efficiency cores of recent Intel CPUs or Apple silicon), the fastest cores are counted, and hyperthreads are counted only once. The next fastest cores are added if the fastest ones alone would leave only a single thread, and on Linux a CPU bandwidth limit of a control group (e.g., of a container) is respected as well. If the environment variable ``OMP_NUM_THREADS`` is set, it takes precedence over both the topology of the CPU and the limit of the control group, and the number of threads that OpenMP is configured to use is taken as it is if the cores of the CPU cannot be determined. In either case, the limits of the OpenMP runtime itself still apply, in particular the limit of the contention group (``OMP_THREAD_LIMIT``). Since the parallel loops of GPBoost distribute their work evenly over all threads and then wait for the slowest one, threads running on slow cores can make an entire model slower. **For some computers with many and different CPU cores, it can be advantageous to choose a different number of OpenMP threads.** This can be done using the ``num_parallel_threads`` argument of the ``GPModel()`` constructor.
   * **The number of threads that gives the shortest runtime can be determined by benchmarking** the machine with ``gpb.tune.num.threads()`` (R) or ``gpboost.tune_num_threads()`` (Python). This measures how long representative GPBoost calculations (a grouped random effects model, a non-Gaussian Gaussian process model with a Vecchia approximation and iterative methods, and crossed grouped random effects with iterative methods) take with different numbers of threads, and it uses the number of threads that it selects for all models of the session for which no ``num_parallel_threads`` is specified. The benchmark is never run automatically, it takes roughly half a minute, and the number of threads that it selects is a tuned default and not an optimal number of threads: the best number of threads depends on the model, on the size of the data and on the machine. CPU parallelization using OpenMP.
   * **For the best performance, try different values of**  ``num_parallel_threads`` **on the**  ``GPModel`` **you are using**. 

* **BLAS library**: For Cholesky factorizations, inverses, and triangular solves of dense matrices and for the dense parts of sparse Cholesky factorizations, GPBoost uses an optimized BLAS and LAPACK library (OpenBLAS, Intel MKL, or Apple's Accelerate) if one is available, and its own code based on Eigen otherwise. On Apple silicon with macOS 13.3 or later, this is Accelerate, which is faster there than OpenBLAS. Otherwise, in Python, this is the library of scipy if it is OpenBLAS or MKL. In R, this is the BLAS library of R if R uses OpenBLAS or MKL, or an OpenBLAS library that is linked into the package (on Windows, if Rtools provides it). On Intel Macs with macOS 13.3 or later, Accelerate is used if there is none of these. Such a library is considerably faster for large dense matrices, e.g., for Gaussian processes without approximation, and for Vecchia approximations with non-Gaussian likelihoods and Cholesky decompositions. ``gpb.get.blas()`` (R) and ``gpboost.get_blas()`` (Python) show which library is used, and ``gpb.set.blas("builtin")`` (R) and ``gpboost.set_blas("builtin")`` (Python) switch it off. If they report ``builtin``, OpenBLAS can be obtained in R by installing it as the BLAS of R (e.g., ``sudo apt install libopenblas0-pthread`` on Debian and Ubuntu, followed by a restart of R) and in Python by installing a scipy that uses OpenBLAS (e.g., the pip wheels for Linux and Windows). The environment variable ``GPBOOST_BLAS=builtin``, set before the package is loaded, keeps GPBoost from using a BLAS library at all, e.g., if one crashes. OpenBLAS before version 0.3.29 (e.g., in scipy 1.15 or earlier) uses at most the number of threads it started with (e.g., ``OPENBLAS_NUM_THREADS``), since these versions can crash when their number of threads is raised.

* **Disabling hyperparameter parameter estimation in the GPBoost algorithm** can make training faster. In this case, you should consider them as tuning parameters that are chosen using, e.g., cross-validation. 

   * ``gpb.train(..., train_gp_model_cov_pars=FALSE)`` (R)
   * ``gpb.train(..., train_gp_model_cov_pars=False)`` (Python)

* You can also **increase the convergence tolerance for the hyperparameter estimation**. This means that hyperparameters are estimated less accurately but faster.

   * ``gp_model$set_optim_params(params=list(delta_rel_conv=1e-3))`` (R)
   * ``gp_model.set_optim_params(params={"delta_rel_conv": 1e-3})`` (Python)
   * Do some sensitivity checks (try multiple values) to make sure that this does not distort your results.

* To get a better understanding of the progress of the hyperparameter optimization, set the option ``trace`` to true in the ``gp_model``.

   * ``gp_model$set_optim_params(params=list(trace=TRUE))`` (R)
   * ``gp_model.set_optim_params(params={"trace": True})`` (Python)