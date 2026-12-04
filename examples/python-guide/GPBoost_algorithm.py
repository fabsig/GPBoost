# -*- coding: utf-8 -*-
"""
Examples on how to do use the GPBoost and LaGaBoost algorithms 
for various likelihoods and different random effects models:
  - grouped (aka clustered) random effects models
  - Gaussian process (GP) models

- Currently supported likelihoods: 
    see https://github.com/fabsig/GPBoost/blob/master/docs/Main_parameters.rst#likelihood 
- Currently supported covariance functions for GPs 
    including ARD, estimating the smoothness parameter, and space-time models: 
    see https://github.com/fabsig/GPBoost/blob/master/docs/Main_parameters.rst#cov-function
- Scalable GP approximations such as Vecchia and VIF approximations:
    https://github.com/fabsig/GPBoost/blob/master/docs/Main_parameters.rst#gp-approx

Author: Fabio Sigrist
"""

import gpboost as gpb
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
plt.style.use('ggplot')
print("It is recommended that the examples are run in interactive mode")

def f1d(x):
    """Non-linear fixed effects function for simulation"""
    return 1 / (1 + np.exp(-(x - 0.5) * 10)) - 0.5

def simulate_response_variable(lp, rand_eff, likelihood):
    """Function that simulates response variable for various likelihoods"""
    n = len(rand_eff)
    if likelihood == "gaussian":
        xi = np.sqrt(0.05) * np.random.normal(size=n) # error term
        y = lp + rand_eff + xi
    elif likelihood == "bernoulli_probit":
        probs = stats.norm.cdf(lp + rand_eff)
        y = np.random.uniform(size=n) < probs
        y = y.astype(np.float64)
    elif likelihood == "bernoulli_logit":
        probs = 1 / (1 + np.exp(-(lp + rand_eff)))
        y = np.random.uniform(size=n) < probs
        y = y.astype(np.float64)
    elif likelihood == "poisson":
        mu = np.exp(lp + rand_eff)
        y = stats.poisson.ppf(np.random.uniform(size=n), mu=mu)
    elif likelihood == "gamma":
        mu = np.exp(lp + rand_eff)
        shape = 10
        y = mu / shape * stats.gamma.ppf(np.random.uniform(size=n), a=shape)
    elif likelihood == "negative_binomial":
        mu = np.exp(lp + rand_eff)
        shape = 1.5
        p = shape / (shape + mu)
        y = stats.nbinom.ppf(np.random.uniform(size=n), p=p, n=shape)
    return y

# Choose likelihood: either "gaussian" (=regression), 
#                     "bernoulli_probit", "bernoulli_logit", (=classification)
#                     "poisson", "gamma", or "negative_binomial"
# For a list of all currently supported likelihoods, see https://github.com/fabsig/GPBoost/blob/master/docs/Main_parameters.rst#likelihood
likelihood = "gaussian"

"""
Combine tree-boosting and grouped random effects model
"""
# --------------------Simulate data----------------
n = 5000  # number of samples
m = 500  # number of groups
np.random.seed(1)
# Simulate grouped random effects
group = np.arange(n)  # grouping variable
for i in range(m):
    group[int(i * n / m):int((i + 1) * n / m)] = i
b1 = np.sqrt(0.25) * np.random.normal(size=m)  # simulate random effects
rand_eff = b1[group]
rand_eff = rand_eff - np.mean(rand_eff)
# Simulate fixed effects
p = 5 # number of predictor variables
X = np.random.rand(n, p)
f = f1d(X[:, 0])
y = simulate_response_variable(lp=f, rand_eff=rand_eff, likelihood=likelihood)
hst = plt.hist(y, bins=20)  # visualize response variable
plt.show(block=False)

#--------------------Training----------------
# Define random effects model
gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
# - Use the option "trace": true to monitor convergence of hyperparameter estimation of the gp_model. E.g.:
#   gp_model.set_optim_params(params={"trace": True})
# - iid boosting without random effects or GP: 
#   gp_model = gpb.GPModel(num_data=n, likelihood=likelihood)
# - The default optimizer for covariance parameters (hyperparameters) is "lbfgs".
#   This can be changed to, e.g., Nelder-Mead as follows:
#   gp_model.set_optim_params(params={"optimizer_cov": "nelder_mead"})

# Specify boosting parameters
# Note: these parameters are by no means optimal for all data sets but 
#       need to be chosen appropriately (see below)
num_boost_round = 250
if likelihood == "gaussian":
    num_boost_round = 50
elif likelihood in ("bernoulli_probit", "bernoulli_logit"):
    num_boost_round = 500
params = {'learning_rate': 0.01, 'max_depth': 3, 
          'num_leaves': 2**10, 'verbose': 0}

# Create dataset for gpb.train
data_train = gpb.Dataset(data=X, label=y)
bst = gpb.train(params=params, train_set=data_train,  gp_model=gp_model,
                num_boost_round=num_boost_round)
gp_model.summary() # Estimated random effects model

# Showing training loss
#gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
#bst = gpb.train(params=params, train_set=data_train,  gp_model=gp_model,
#                num_boost_round=num_boost_round, valid_sets=data_train)

#--------------------Prediction----------------
group_test = np.arange(m) # Predictions for existing groups
group_test_new = -np.ones(m) # Can also do predictions for new/unobserved groups
Xtest = np.zeros((m, p)) + 0.5
Xtest[:, 0] = np.linspace(0, 1, m)
# 1. Predict latent variable (pred_latent=True) and variance
pred = bst.predict(data=Xtest, group_data_pred=group_test, 
                   predict_var=True, pred_latent=True)
# pred['fixed_effect']: predictions for the latent fixed effects / tree ensemble
# pred['random_effect_mean']: mean predictions for the random effects
# pred['random_effect_cov']: predictive (co-)variances (if predict_var=True) of the random effects
# 2. Predict response variable (pred_latent=False)
pred_resp = bst.predict(data=Xtest, group_data_pred=group_test_new,
                        predict_var=True, pred_latent=False)
# pred_resp['response_mean']: mean predictions of the response variable 
#   which combines predictions from the tree ensemble and the random effects
# pred_resp['response_var']: predictive (co-)variances (if predict_var=True)

# Visualize fitted response variable
fig1, ax1 = plt.subplots()
ax1.plot(Xtest[:, 0], pred_resp['response_mean'], linewidth=2, label="Pred response")
ax1.scatter(X[:, 0], y, linewidth=2, color="black", alpha=0.02)
ax1.set_title("Data and predicted response variable")
ax1.legend()
plt.show(block=False)
# Visualize fitted (latent) fixed effects function
fig1, ax1 = plt.subplots()
ax1.plot(Xtest[:, 0], f1d(Xtest[:, 0]), linewidth=2, label="True F")
ax1.plot(Xtest[:, 0], pred['fixed_effect'], linewidth=2, label="Pred F")
ax1.set_title("Tue and predicted latent function F")
ax1.legend()
plt.show(block=False)
# Compare true and predicted random effects
plt.scatter(b1, pred['random_effect_mean'])
plt.title("Comparison of true and predicted random effects")
plt.xlabel("truth")
plt.ylabel("predicted")
plt.show(block=False)

# Define metric for parameter tuning and CV below
metric = "mse" 
if likelihood in ("bernoulli_probit", "bernoulli_logit"):
    metric = "binary_logloss"
# Can also use metric = "test_neg_log_likelihood" 
# For more options, see https://github.com/fabsig/GPBoost/blob/master/docs/Parameters.rst#metric-parameters
    
#--------------------Choosing tuning parameters using the TPESampler from optuna----------------
# Define search space
# Note: if the best combination found below is close to the bounday for a paramter, you might want to extend the corresponding range
search_space = { 'learning_rate': [0.001, 10],
                'min_data_in_leaf': [1, 1000],
                'max_depth': [-1,-1], # -1 means no depth limit as we tune 'num_leaves'. Can also additionally tune 'max_depth', e.g., 'max_depth': [-1,10]
                'num_leaves': [2, 1024],
                'lambda_l2': [0, 100],
                'max_bin': [63, np.min([10000,n])],             
                'feature_fraction': [0.5, 1],
                'line_search_step_length': [True, False] }
gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
# Run parameter optimization using the TPE algorithm and k-fold CV 
opt_params = gpb.tune_pars_TPE_algorithm_optuna(search_space=search_space, n_trials=100, 
                                                X=X, y=y, gp_model=gp_model,
                                                max_num_boost_round=1000, early_stopping_rounds=20, 
                                                nfold=5, metric=metric,
                                                cv_seed=4, tpe_seed=1, verbose_eval=1)
print("Best parameters: " + str(opt_params['best_params']))
print("Best number of iterations: " + str(opt_params['best_iter']))
print("Best score: " + str(opt_params['best_score']))

# Alternatively and faster: using manually defined validation data instead of cross-validation
np.random.seed(10)
permute_aux = np.random.permutation(n)
train_tune_idx = permute_aux[0:int(0.8 * n)] # use 20% of the data as validation data
valid_tune_idx = permute_aux[int(0.8 * n):n]
folds = [(train_tune_idx, valid_tune_idx)]
opt_params = gpb.tune_pars_TPE_algorithm_optuna(search_space=search_space, n_trials=100, 
                                                X=X, y=y, gp_model=gp_model,
                                                max_num_boost_round=1000, early_stopping_rounds=20, 
                                                folds=folds, metric=metric,
                                                cv_seed=4, tpe_seed=1, verbose_eval=1)

#--------------------Choosing tuning parameters using SMAC----------------
# SMAC is a Bayesian optimization method with a random forest as surrogate model. It requires the 'smac'
#   package (SMAC3), which can be installed with 'pip install smac'
# The same 'search_space' as for the TPE algorithm above is used
gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
# Run parameter optimization using SMAC and k-fold CV
opt_params = gpb.tune_pars_SMAC(search_space=search_space, n_trials=100,
                                X=X, y=y, gp_model=gp_model,
                                max_num_boost_round=1000, early_stopping_rounds=20,
                                nfold=5, metric=metric,
                                cv_seed=4, smac_seed=1, verbose_eval=1)
print("Best parameters: " + str(opt_params['best_params']))
print("Best number of iterations: " + str(opt_params['best_iter']))
print("Best score: " + str(opt_params['best_score']))

# Alternatively and faster: using manually defined validation data instead of cross-validation
opt_params = gpb.tune_pars_SMAC(search_space=search_space, n_trials=100,
                                X=X, y=y, gp_model=gp_model,
                                max_num_boost_round=1000, early_stopping_rounds=20,
                                folds=folds, metric=metric,
                                cv_seed=4, smac_seed=1, verbose_eval=1)

#--------------------Choosing tuning parameters using random grid search----------------
# Define parameter search grid
# Note: if the best combination found below is close to the bounday for a paramter, you might want to extend the corresponding range
param_grid = { 'learning_rate': [0.001, 0.01, 0.1, 1, 10], 
              'min_data_in_leaf': [1, 10, 100, 1000],
              'max_depth': [-1], # -1 means no depth limit as we tune 'num_leaves'. Can also additionally tune 'max_depth', e.g., 'max_depth': [-1, 1, 2, 3, 5, 10]
              'num_leaves': 2**np.arange(1,10),
              'lambda_l2': [0, 1, 10, 100],
              'max_bin': [250, 500, 1000, np.min([10000,n])],              
              'feature_fraction': [0.5, 0.75, 1],
              'line_search_step_length': [True, False]}
other_params = {'verbose': 0} # avoid trace information when training models
gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
data_train = gpb.Dataset(data=X, label=y)
# Run parameter optimization using random grid search and k-fold CV
# Note: deterministic grid search can be done by setting 'num_try_random=None'
opt_params = gpb.grid_search_tune_parameters(param_grid=param_grid, params=other_params,
                                             train_set=data_train, gp_model=gp_model,
                                             num_try_random=100, nfold=5, 
                                             num_boost_round=1000, early_stopping_rounds=20,
                                             verbose_eval=1, metric=metric, seed=4)                           
print("Best parameters: " + str(opt_params['best_params']))
print("Best number of iterations: " + str(opt_params['best_iter']))
print("Best score: " + str(opt_params['best_score']))

# Alternatively and faster: using manually defined validation data instead of cross-validation
np.random.seed(10)
permute_aux = np.random.permutation(n)
train_tune_idx = permute_aux[0:int(0.8 * n)] # use 20% of the data as validation data
valid_tune_idx = permute_aux[int(0.8 * n):n]
folds = [(train_tune_idx, valid_tune_idx)]
opt_params = gpb.grid_search_tune_parameters(param_grid=param_grid, params=other_params,
                                             train_set=data_train, gp_model=gp_model,
                                             num_try_random=100, folds=folds, 
                                             num_boost_round=1000, early_stopping_rounds=20,
                                             verbose_eval=1, metric=metric, seed=4)

#--------------------Cross-validation for determining number of iterations----------------
gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
data_train = gpb.Dataset(data=X, label=y)
cvbst = gpb.cv(params=params, train_set=data_train, gp_model=gp_model, 
               num_boost_round=1000, early_stopping_rounds=20,
               nfold=5, verbose_eval=True, show_stdv=False, seed=1, metric=metric)
metric_name = list(cvbst.keys())[0]
print("Best number of iterations: " + str(np.argmin(cvbst[metric_name]) + 1))

#--------------------Using a validation set for finding number of iterations----------------
# Partition data into training and validation data
np.random.seed(1)
train_ind = np.random.choice(n, int(0.8 * n), replace=False)
test_ind = [i for i in range(n) if i not in train_ind]
data_train = gpb.Dataset(X[train_ind, :], y[train_ind])
data_eval = gpb.Dataset(X[test_ind, :], y[test_ind], reference=data_train)
gp_model = gpb.GPModel(group_data=group[train_ind], likelihood=likelihood)
gp_model.set_prediction_data(group_data_pred=group[test_ind])
evals_result = {}  # record eval results for plotting
params['metric'] = metric
bst = gpb.train(params=params, train_set=data_train, num_boost_round=1000,
                gp_model=gp_model, valid_sets=data_eval, 
                early_stopping_rounds=20, evals_result=evals_result)
gpb.plot_metric(evals_result, figsize=(10, 5))# plot validation scores
plt.show(block=False)

#--------------------Model interpretation----------------
gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
data_train = gpb.Dataset(data=X, label=y)
bst = gpb.train(params=params, train_set=data_train,
                gp_model=gp_model, num_boost_round=num_boost_round)
# Split-based feature importances
feature_importances = bst.feature_importance(importance_type='gain')
plt_imp = gpb.plot_importance(bst, importance_type='gain')
# Partial dependence plot
from pdpbox import pdp
# note: pdpbox can also be run with newer versions of matplotlib. In case 
#       problems occurr during installation, try "pip install pdpbox --no-dependencies"
import pandas as pd
# Note: for the pdpbox package, the data needs to be a pandas DataFrame
Xpd = pd.DataFrame(X, columns=['variable_' + str(i) for i in range(p)])
pdp_dist = pdp.PDPIsolate(model=bst, df=Xpd.copy(), model_features=Xpd.columns, # need to copy() since PDPIsolate modifies the df
                           feature='variable_0', feature_name='variable_0', 
                           n_classes=0, num_grid_points=50,
                           predict_kwds={"ignore_gp_model": True, "pred_latent": True})
fig, axes = pdp_dist.plot(engine='matplotlib', plot_lines=True, frac_to_plot=0.1)
# Interaction plot
interact = pdp.PDPInteract(model=bst, df=Xpd.copy(), model_features=Xpd.columns,
                             features=['variable_0','variable_1'],
                             feature_names=['variable_0','variable_1'],
                             n_classes=0, predict_kwds={"ignore_gp_model": True, "pred_latent": True})
fig, axes = interact.plot(engine='matplotlib', plot_type='contour')

"""
NOTE (July 2026): version 0.3.0 of pdpbox's PDPInteract.plot(plot_type='contour') may fail with
  "QuadContourSet.set() got an unexpected keyword argument 'N'"
Cause: pdpbox calls matplotlib's contourf(..., N=level), but recent
  matplotlib (>=3.9) removed the 'N' kwarg (the correct one is 'levels').
Fix: in <site-packages>/pdpbox/pdp_utils.py, method _pdp_contour_plot,
  change 'N=level' to 'levels=level'.
Alternatively, monkey-patch before plotting:
  import matplotlib.axes
  _orig = matplotlib.axes.Axes.contourf
  def _cf(self, *a, **k):
      if "N" in k: k["levels"] = k.pop("N")
      return _orig(self, *a, **k)
  matplotlib.axes.Axes.contourf = _cf
"""

"""
NOTE: the above code is for pdpbox version 0.3.0 or latter, for earlier versions use:
pdp_dist = pdp.pdp_isolate(model=bst, dataset=Xpd, model_features=Xpd.columns,
                           feature='variable_0', num_grid_points=50,
                           predict_kwds={"ignore_gp_model": True, "pred_latent": True})
ax = pdp.pdp_plot(pdp_dist, 'variable_0', plot_lines=True, frac_to_plot=0.1)
interact = pdp.pdp_interact(model=bst, dataset=Xpd, model_features=Xpd.columns,
                             features=['variable_0','variable_1'],
                             predict_kwds={"ignore_gp_model": True, "pred_latent": True})
pdp.pdp_interact_plot(interact, ['variable_0','variable_1'], x_quantile=True,
                      plot_type='contour', plot_pdp=True) # Ignore the error message 'got an unexpected keyword argument 'contour_label_fontsize'' in 'pdp_interact_plot'
"""

# SHAP values and dependence plots (note: shap version>=0.36.0 is required)
import shap
shap_values = shap.TreeExplainer(bst).shap_values(X)
shap.summary_plot(shap_values, X)
shap.dependence_plot("Feature 0", shap_values, X)
# SHAP interaction values
shap_interaction_values = shap.TreeExplainer(bst).shap_interaction_values(shap_values)
shap.summary_plot(shap_interaction_values, X)
shap.dependence_plot(("Feature 0", "Feature 1"), shap_interaction_values, X, display_features=X)

#--------------------Saving a booster with a gp_model and loading it from a file----------------
# Train model and make prediction
gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
data_train = gpb.Dataset(data=X, label=y)
bst = gpb.train(params=params, train_set=data_train,
                gp_model=gp_model, num_boost_round=num_boost_round)
group_test = np.array([1,2,-1])
Xtest = np.random.rand(len(group_test), p)
pred = bst.predict(data=Xtest, group_data_pred=group_test, 
                   predict_var=True, pred_latent=True)
# Save model
bst.save_model('model.json')
# Load from file and make predictions again
bst_loaded = gpb.Booster(model_file = 'model.json')
pred_loaded = bst_loaded.predict(data=Xtest, group_data_pred=group_test, 
                                 predict_var=True, pred_latent=True)
# Check equality
print(pred['fixed_effect'] - pred_loaded['fixed_effect'])
print(pred['random_effect_mean'] - pred_loaded['random_effect_mean'])
print(pred['random_effect_cov'] - pred_loaded['random_effect_cov'])
# Accessing the saved gp_model
bst_loaded.gp_model.summary()

# Note: can also convert to string and load from string
# model_str = bst.model_to_string()
# bst_loaded = gpb.Booster(model_str = model_str)

#--------------------Continue training----------------
gp_model_cont = gpb.GPModel(group_data=group, likelihood=likelihood)
data_train = gpb.Dataset(data=X, label=y)
# Train for 10 boosting iterations
bst = gpb.train(params=params, train_set=data_train, # Note: 'params' is defined above in this demo
                gp_model=gp_model_cont, num_boost_round=10, keep_training_booster=True)
# Continue training with more boosting iterations
bst_cont = gpb.train(params=params, train_set=data_train,
                     gp_model=gp_model_cont, num_boost_round=num_boost_round-10,
                     init_model = bst, keep_training_booster=True)
pred_cont = bst_cont.predict(data=Xtest, group_data_pred=group_test, 
                                 predict_var=True, pred_latent=True)
# Check equality
print(pred['fixed_effect'] - pred_cont['fixed_effect'])
print(pred['random_effect_mean'] - pred_cont['random_effect_mean'])
print(pred['random_effect_cov'] - pred_cont['random_effect_cov'])
gp_model.summary()
gp_model_cont.summary()

#--------------------Custom validation loss for choosing the number of iterations----------------
def l4_loss(preds, data):
    y = data.get_label()
    loss = np.sum((preds - y) ** 4)/ len(y)
    return ("l4_loss", float(loss), False)  # False => lower is better
gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
data_train = gpb.Dataset(data=X, label=y)
params_cust = dict(params)
params_cust["first_metric_only"] = True # early stop only on the first metric
cvbst = gpb.cv(params=params_cust, train_set=data_train, gp_model=gp_model, 
               num_boost_round=1000, early_stopping_rounds=20,
               nfold=5, verbose_eval=True, show_stdv=False, seed=1, metric=metric,
               feval=l4_loss, use_gp_model_for_validation=False) # Currently, only use_gp_model_for_validation = False is supported
metric_name = list(cvbst.keys())[2]
print("Best number of iterations for custom loss: " + str(np.argmin(cvbst[metric_name]) + 1))

#--------------------Using offsets in GPBoost models----------------
gp_model = gpb.GPModel(group_data=group, likelihood=likelihood)
# 'init_score' corresponds to an offset for training
data_train = gpb.Dataset(data=X, label=y, init_score=-0.5*X[:, 0])
bst = gpb.train(params=params, train_set=data_train,  gp_model=gp_model,
                num_boost_round=num_boost_round) # Note: 'params' is defined above in this demo
# Add offset to predictions ('offset_pred'): example when prediction the latent variable
group_test = np.arange(m) # Predictions for existing groups
Xtest = np.zeros((m, p))
Xtest[:, 0] = np.linspace(0, 1, m)
pred_lat = bst.predict(data=Xtest, group_data_pred=group_test, 
                       predict_var=True, pred_latent=True, offset_pred=0.3*np.ones(Xtest.shape[0]))
fig1, ax1 = plt.subplots()
ax1.plot(Xtest[:, 0], f1d(Xtest[:, 0]), linewidth=2, label="True F")
ax1.plot(Xtest[:, 0], pred_lat['fixed_effect'], linewidth=2, label="Pred F")
ax1.set_title("Tue and predicted latent function F")
ax1.legend()
plt.show(block=False)
# Interpretation: the offset for training ('init_score') is negatively correlated with y,
#   and consequently the trained F(x) has larger magnitude at both ends to compensate for this. 
#   In addition, the offset for prediction ('offset_pred') shifts all predictions up
# Predict response variable
pred_resp = bst.predict(data=Xtest, group_data_pred=group_test,
                        predict_var=True, pred_latent=False, offset_pred=0.3*np.ones(Xtest.shape[0]))
fig1, ax1 = plt.subplots()
ax1.plot(Xtest[:, 0], pred_resp['response_mean'], linewidth=2, label="Pred response")
ax1.scatter(X[:, 0], y, linewidth=2, color="black", alpha=0.02)
ax1.set_title("Data and predicted response variable")
ax1.legend()
plt.show(block=False)


"""
Combine tree-boosting and Gaussian process model
"""
# --------------------Simulate data----------------
ntrain = 600  # number of samples
np.random.seed(10)
# training and test locations (=features) for Gaussian process
coords_train = np.column_stack((np.random.uniform(size=ntrain), np.random.uniform(size=ntrain)))
# exclude upper right corner
excl = ((coords_train[:, 0] >= 0.6) & (coords_train[:, 1] >= 0.6))
coords_train = coords_train[~excl, :]
ntrain = coords_train.shape[0]
nx = 30  # test data: number of grid points on each axis
coords_test_aux = np.arange(0, 1, 1 / nx)
coords_test_x1, coords_test_x2 = np.meshgrid(coords_test_aux, coords_test_aux)
coords_test = np.column_stack((coords_test_x1.flatten(), coords_test_x2.flatten()))
coords = np.vstack((coords_train, coords_test))
ntest = nx * nx
n = ntrain + ntest
# Simulate fixed effects
X_train = np.random.rand(ntrain, 2)
X_test = np.column_stack((np.linspace(0, 1, ntest), np.zeros(ntest)))
X = np.vstack((X_train, X_test))
f = f1d(X[:, 0])
# Simulate spatial Gaussian process
sigma2_1 = 0.25  # marginal variance of GP
rho = 0.1  # range parameter
D = np.zeros((n, n))  # distance matrix
for i in range(0, n):
    for j in range(i + 1, n):
        D[i, j] = np.linalg.norm(coords[i, :] - coords[j, :])
        D[j, i] = D[i, j]
D_scaled = 3**0.5 * D / rho
Sigma = sigma2_1 * (1. + D_scaled) * np.exp(-D_scaled) + np.diag(np.zeros(n) + 1e-20) # Matern 1.5 covariance
C = np.linalg.cholesky(Sigma)
b = C.dot(np.random.normal(size=n)) # simulate GP
b = b - np.mean(b)
y = simulate_response_variable(lp=f, rand_eff=b, likelihood=likelihood)
# Split into training and test data
y_train = y[0:ntrain]
y_test = y[ntrain:n]
b_train = b[0:ntrain]
b_test = b[ntrain:n]
hst = plt.hist(y_train, bins=20)  # visualize response variable
plt.show(block=False)

# Specify boosting parameters as dict
params = {'learning_rate': 0.1, 'max_depth': 3, 'verbose': 0}
num_boost_round = 10
if likelihood in ("bernoulli_probit", "bernoulli_logit"):
    num_boost_round = 50

#--------------------Training----------------
# Define Gaussian process model
gp_model = gpb.GPModel(gp_coords=coords_train, cov_function="matern", cov_fct_shape=1.5,
                       likelihood=likelihood, gp_approx="vecchia")
# GPs become slow for large data sets -> use an approximation such as a Vecchia approximation:
# gp_model = gpb.GPModel(gp_coords=coords_train, cov_function="matern", cov_fct_shape=1.5,
#                        likelihood=likelihood, gp_approx="vecchia")
# Create dataset for gpb.train
data_train = gpb.Dataset(X_train, y_train)
bst = gpb.train(params=params, train_set=data_train, gp_model=gp_model,
                num_boost_round=num_boost_round)
gp_model.summary() # Estimated random effects model

#--------------------Prediction----------------
# 1. Predict response variable (pred_latent=False)
pred_resp = bst.predict(data=X_test, gp_coords_pred=coords_test, 
                        predict_var=True, pred_latent=False)
# pred_resp['response_mean']: mean predictions of the response variable 
#   which combines predictions from the tree ensemble and the Gaussian process
# pred_resp['response_var']: predictive (co-)variances (if predict_var=True)
# 2. Predict latent variables (pred_latent=True)
pred = bst.predict(data=X_test, gp_coords_pred=coords_test, 
                   predict_var=True, pred_latent=True)
# pred['fixed_effect']: predictions for the latent fixed effects / tree ensemble
# pred['random_effect_mean']: mean predictions for the random effects
# pred['random_effect_cov']: predictive (co-)variances (if predict_var=True) of the (latent) Gaussian process
if likelihood == "gaussian":
    print(np.sum(np.abs(pred_resp['response_mean'] - pred['random_effect_mean'] - pred['fixed_effect'])))
# 3. Can also calculate predictive covariances
pred_cov = bst.predict(data=X_test[0:3,], gp_coords_pred=coords_test[0:3,],
                       predict_cov_mat=True, pred_latent=True)
# pred_cov['random_effect_cov']: predictive covariances of the (latent) Gaussian process
if likelihood == "gaussian":
    # Predictive covariances for the response variable are currently only supported for Gaussian likelihoods
    pred_resp_cov = bst.predict(data=X_test[0:3,], gp_coords_pred=coords_test[0:3,],
                                predict_cov_mat=True, pred_latent=False)
    # pred_resp_cov['response_var']: predictive covariances of the response variable

# Evaluate predictions
if likelihood in ("bernoulli_probit", "bernoulli_logit"):
    print("Test error:")
    pred_binary = pred_resp['response_mean'] > 0.5
    pred_binary = pred_binary.astype(np.float64)
    print(np.mean(pred_binary != y_test))
else:
    print("Test root mean square error:")
    print(np.sqrt(np.mean((pred_resp['response_mean'] - y_test) ** 2)))
print("Test root mean square error for latent GP:")
print(np.sqrt(np.mean((pred['random_effect_mean'] - b_test) ** 2)))

# Visualize predictions and compare to true values
fig, axs = plt.subplots(2, 2, figsize=[10,8])
# data and true GP
b_test_plot = b_test.reshape((nx, nx))
true_gp_contour = axs[0, 0].contourf(coords_test_x1, coords_test_x2, b_test_plot)
fig.colorbar(true_gp_contour, ax=axs[0, 0])
axs[0, 0].plot(coords_train[:, 0], coords_train[:, 1], '+', color="white", 
   markersize = 4)
axs[0, 0].set_title("True latent GP and training locations")
# predicted latent GP mean
pred_mu_plot = pred['random_effect_mean'].reshape((nx, nx))
pred_mean_contour = axs[0, 1].contourf(coords_test_x1, coords_test_x2, pred_mu_plot)
fig.colorbar(pred_mean_contour, ax=axs[0, 1])
axs[0, 1].set_title("Predicted latent GP mean")
# prediction uncertainty
pred_var_plot = pred['random_effect_cov'].reshape((nx, nx))
pred_var_contour = axs[1, 0].contourf(coords_test_x1, coords_test_x2, pred_var_plot)
fig.colorbar(pred_var_contour, ax=axs[1, 0])
axs[1, 0].set_title("Predicted latent GP standard deviation")
# latent predictor function F
axs[1, 1].plot(X_test[:, 0], f1d(X_test[:, 0]), linewidth=2, label="True F")
axs[1, 1].plot(X_test[:, 0], pred['fixed_effect'], linewidth=2, label="Pred F")
axs[1, 1].set_title("Predicted and true F")
axs[1, 1].legend()
plt.tight_layout()
plt.show()

# --------------------Posterior sampling----------------
sample_post = bst.predict(data=X_test, gp_coords_pred=coords_test,
                          sample_posterior=True, num_post_samples=100, pred_latent=True)
posterior_samples = sample_post["posterior_samples"]
# Compare predictive means and variances
mu_samp = np.mean(posterior_samples, axis=1)
var_samp = np.var(posterior_samples, axis=1)
fig, axs = plt.subplots(1, 2, figsize=[10, 4])
axs[0].scatter(pred["random_effect_mean"] + pred["fixed_effect"], mu_samp)
axs[0].set_xlabel("analytic predictive mean")
axs[0].set_ylabel("sample predictive mean")
axs[1].scatter(pred["random_effect_cov"], var_samp)
axs[1].set_xlabel("analytic predictive variance")
axs[1].set_ylabel("sample predictive variance")
plt.tight_layout()
plt.show()

#--------------------Conditioning on new data without re-training----------------
# One-day-ahead predictions with a spatio-temporal model whose tree ensemble and covariance parameters
#   are estimated only once
# Simulate a spatio-temporal Gaussian process at 50 locations on 30 days
num_locations = 50
num_days = 30
coords_space = np.random.uniform(size=(num_locations, 2))
time = np.repeat(np.arange(1, num_days + 1), num_locations)
coords_time_space = np.column_stack((time, np.tile(coords_space, (num_days, 1))))
n_st = len(time)
# Exponential space-time covariance function with marginal variance sigma2_1, temporal range 5, and spatial range 0.2
coords_scaled = coords_time_space / np.array([5., 0.2, 0.2])
D_st = np.sqrt(((coords_scaled[:, np.newaxis, :] - coords_scaled[np.newaxis, :, :]) ** 2).sum(axis=2))
Sigma_st = sigma2_1 * np.exp(-D_st) + np.diag(np.zeros(n_st) + 1e-10)
b_st = np.linalg.cholesky(Sigma_st).dot(np.random.normal(size=n_st))
X_st = np.random.rand(n_st, 2)
y_st = simulate_response_variable(lp=f1d(X_st[:, 0]), rand_eff=b_st, likelihood=likelihood)
# Train the model with the data of the first 20 days
gp_model = gpb.GPModel(gp_coords=coords_time_space[time <= 20], cov_function="matern_space_time",
                       cov_fct_shape=0.5, likelihood=likelihood, gp_approx="vecchia")
bst = gpb.train(params=params, train_set=gpb.Dataset(X_st[time <= 20], y_st[time <= 20]), gp_model=gp_model,
                num_boost_round=num_boost_round)
gp_model.summary()
pred_cond_first_20_days = bst.predict(data=X_st[time > 20], gp_coords_pred=coords_time_space[time > 20],
                                      pred_latent=False)
# Predictions for every day 'd' after day 20 are conditioned on all observations up to day 'd - 1'
#   without re-training the tree ensemble and re-estimating the covariance parameters (expanding window).
#   The features of the tree ensemble for the new conditioning data are given in 'data'
pred_one_day_ahead = np.zeros(np.sum(time > 20))
for d in range(21, num_days + 1):
    bst.set_conditioning_data(data=X_st[time < d], label=y_st[time < d], gp_coords=coords_time_space[time < d])
    pred = bst.predict(data=X_st[time == d], gp_coords_pred=coords_time_space[time == d], pred_latent=False)
    pred_one_day_ahead[time[time > 20] == d] = pred['response_mean']
# For a rolling window of, e.g., ten days, the observations of the days d - 10 to d - 1 are used instead:
# in_window = (time < d) & (time >= d - 10)
# bst.set_conditioning_data(data=X_st[in_window], label=y_st[in_window], gp_coords=coords_time_space[in_window])
if likelihood in ("bernoulli_probit", "bernoulli_logit"):
    print("Test error of one-day-ahead predictions and of predictions conditioned on the first 20 days:")
    print(np.array([np.mean((pred_one_day_ahead > 0.5) != y_st[time > 20]),
                    np.mean((pred_cond_first_20_days['response_mean'] > 0.5) != y_st[time > 20])]))
else:
    print("Test RMSE of one-day-ahead predictions and of predictions conditioned on the first 20 days:")
    print(np.array([np.sqrt(np.mean((pred_one_day_ahead - y_st[time > 20]) ** 2)),
                    np.sqrt(np.mean((pred_cond_first_20_days['response_mean'] - y_st[time > 20]) ** 2))]))

#--------------------Choosing tuning parameters----------------
"""
Carefully choosing tuning parameters is important.
See the above demo code for grouped random effects on how this can be done.
You just have to replace the gp_model. E.g.,
gp_model = gpb.GPModel(gp_coords=coords_train, cov_function="matern", cov_fct_shape=1.5, likelihood=likelihood)
In addition, the covariance function 'cov_function' and the smoothness 'cov_fct_shape' of a Matern covariance
function can be chosen together with the tuning parameters of the tree-boosting part, as shown in the following for SMAC
"""
search_space = { 'learning_rate': [0.001, 10],
                'min_data_in_leaf': [1, 1000],
                'max_depth': [-1,-1],
                'num_leaves': [2, 1024],
                'lambda_l2': [0, 100],
                'max_bin': [63, np.min([10000,ntrain])],
                'feature_fraction': [0.5, 1],
                'line_search_step_length': [True, False],
                'cov_function': {'values': ['matern', 'gaussian']}, # a set of values instead of a range [lower, upper]
                'cov_fct_shape': {'values': [0.5, 1.5, 2.5]} }
# 'gaussian' is the limit of 'matern' for an infinite smoothness and ignores 'cov_fct_shape'.
# 'cov_fct_shape' can also be a continuous range, e.g., 'cov_fct_shape': [0.5, 2.5], but a smoothness other than
#   0.5, 1.5, and 2.5 requires Bessel functions, which are slower to evaluate and not provided by all compilers
#   (e.g., clang on macOS)
# In every trial, the GP models of the cross-validation folds use the covariance function and the smoothness
#   of the trial and all other settings of 'gp_model' (e.g., the Vecchia approximation)
gp_model = gpb.GPModel(gp_coords=coords_train, cov_function="matern", cov_fct_shape=1.5,
                       likelihood=likelihood, gp_approx="vecchia")
opt_params = gpb.tune_pars_SMAC(search_space=search_space, n_trials=100,
                                X=X_train, y=y_train, gp_model=gp_model,
                                max_num_boost_round=1000, early_stopping_rounds=20,
                                nfold=4, metric="test_neg_log_likelihood",
                                cv_seed=4, smac_seed=1, verbose_eval=1)
print("Best parameters: " + str(opt_params['best_params']))
print("Best number of iterations: " + str(opt_params['best_iter']))
print("Best score: " + str(opt_params['best_score']))
# The chosen covariance function and smoothness are parameters of the GP model and not of the booster
best_params = dict(opt_params['best_params'])
cov_function = best_params.pop('cov_function')
cov_fct_shape = best_params.pop('cov_fct_shape')
gp_model = gpb.GPModel(gp_coords=coords_train, cov_function=cov_function, cov_fct_shape=cov_fct_shape,
                       likelihood=likelihood, gp_approx="vecchia")
bst = gpb.train(params=best_params, train_set=gpb.Dataset(X_train, y_train), gp_model=gp_model,
                num_boost_round=opt_params['best_iter'])

#--------------------Model interpretation----------------
"""
See the above demo code for grouped random effects on how this can be done.
"""

