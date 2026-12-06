# ======================================================================
# Rainfall Classification: Predicting Northern and Southern Australia from Daily Rainfall

# ======================================================================

# ======================================================================
# Task 0: Import Libraries
# ======================================================================

library(MASS)
library(pls)
library(randomForest)

SEED    = 42
P_MAX   = 50    # Largest number of components considered
B_MAX   = 1000  # Largest number of trees considered
N_SEEDS = 100   # Number of repeated random forests

COLS_CLASS = c("firebrick", "steelblue")  # North, South

# ======================================================================
# Task 1: Data Loading
# ======================================================================

# ---- Task 1.1: Load the Data -------------------------------------------

load_data = function(path) {
  df = read.csv(path)
  # The first 365 columns are daily rainfall and the last column is the label
  X = as.matrix(df[, 1:365])
  G = df$G
  return(list(df = df, X = X, G = G))
}

data_tran = load_data("data/rainfall_train.csv")
data_test = load_data("data/rainfall_test.csv")

df_tran = data_tran$df
X_tran  = data_tran$X
G_tran  = data_tran$G
X_test  = data_test$X
G_test  = data_test$G

print(dim(X_tran))
print(dim(X_test))
print(table(G_tran))
print(table(G_test))

# ---- Task 1.2: Average Rainfall of the Two Classes ---------------------

mean_north = colMeans(X_tran[G_tran == 0, ])
mean_south = colMeans(X_tran[G_tran == 1, ])

matplot(1:365, cbind(mean_north, mean_south), type = "l", lty = 1, col = COLS_CLASS,
        xlab = "Day of the Year", ylab = "Average Rainfall", main = "Average Daily Rainfall in the Training Data")
legend("top", legend = c("North (G = 0)", "South (G = 1)"), col = COLS_CLASS, lty = 1, bty = "n")

# North and South differ mostly in the timing of the rain. The North has much more rain at the start and the end of the year (the wet season in summer), while the South has more rain in the middle of the year (winter).

# ======================================================================
# Task 2: Classifiers on All Predictors
# ======================================================================

# ---- Task 2.1: Logistic Regression -------------------------------------

model_lgs_full = suppressWarnings(glm(G ~ ., data = df_tran, family = binomial(link = "logit")))

coefs = coef(model_lgs_full)
print(paste("Number of coefficients:", length(coefs)))
print(paste("Number of coefficients that cannot be estimated:", sum(is.na(coefs))))
print(paste("Largest absolute z value:", signif(max(abs(summary(model_lgs_full)$coefficients[, "z value"])), 3)))
print(paste("Residual deviance:", signif(deviance(model_lgs_full), 3)))

# ---- Task 2.2: Quadratic Discriminant Analysis (QDA) -------------------

msg_qda = tryCatch({
  qda(G ~ ., data = df_tran)
  "QDA was fitted"
}, error = function(e) conditionMessage(e))

print(msg_qda)

# **Why both classifiers fail**
# There are 365 predictors but only 150 training instances.
# - **Logistic regression:** the design matrix has rank 150 at most, so many coefficients cannot be estimated. The model also separates the two classes perfectly (the residual deviance is close to 0), so the estimates are not meaningful.
# - **QDA:** it needs an invertible covariance matrix for each class, which requires more instances in each class than predictors.
# Neither classifier should be used on the test set, so the dimension has to be reduced first.

# ======================================================================
# Task 3: Dimension Reduction
# ======================================================================

# ---- Task 3.1: Principal Component Analysis (PCA) ----------------------

model_pca = prcomp(X_tran)
Z_pca = model_pca$x
gamma = model_pca$rotation  # Projection matrix

# Recompute the components from the projection matrix
Z_pca_check = scale(X_tran, center = TRUE, scale = FALSE) %*% gamma

print(paste("Largest difference:", signif(max(abs(Z_pca - Z_pca_check)), 3)))

# ---- Task 3.2: Partial Least Squares (PLS) -----------------------------

# PLS looks for the directions of the predictors that have the largest covariance with the indicator of the South.

model_pls = plsr(G ~ ., data = df_tran, ncomp = P_MAX)
Z_pls = unclass(scores(model_pls))
phi   = model_pls$projection  # Projection matrix

# Recompute the components from the projection matrix
Z_pls_check = scale(X_tran, center = TRUE, scale = FALSE) %*% phi

print(paste("Largest difference:", signif(max(abs(Z_pls - Z_pls_check)), 3)))

# ---- Task 3.3: Variance Explained and Loadings -------------------------

var_pca = cumsum(model_pca$sdev^2) / sum(model_pca$sdev^2)
var_pls = cumsum(explvar(model_pls)) / 100

print("Cumulative proportion of variance of X explained:")
print(round(data.frame(Components = c(1, 2, 5, 10, 20), PCA = var_pca[c(1, 2, 5, 10, 20)], PLS = var_pls[c(1, 2, 5, 10, 20)]), 3), row.names = FALSE)

par(mfrow = c(1, 2))
matplot(1:365, gamma[, 1:2], type = "l", lty = 1, col = c("black", "orange"),
        xlab = "Day of the Year", ylab = "Loading", main = "PCA")
legend("top", legend = c("Component 1", "Component 2"), col = c("black", "orange"), lty = 1, cex = 0.8, bty = "n")
matplot(1:365, phi[, 1:2], type = "l", lty = 1, col = c("black", "orange"),
        xlab = "Day of the Year", ylab = "Loading", main = "PLS")
legend("top", legend = c("Component 1", "Component 2"), col = c("black", "orange"), lty = 1, cex = 0.8, bty = "n")

par(mfrow = c(1, 2))
plot(Z_pca[, 1:2], col = COLS_CLASS[G_tran + 1], pch = 16, xlab = "Component 1", ylab = "Component 2", main = "PCA")
legend("topright", legend = c("North", "South"), col = COLS_CLASS, pch = 16, cex = 0.8)
plot(Z_pls[, 1:2], col = COLS_CLASS[G_tran + 1], pch = 16, xlab = "Component 1", ylab = "Component 2", main = "PLS")
legend("topright", legend = c("North", "South"), col = COLS_CLASS, pch = 16, cex = 0.8)

# ======================================================================
# Task 4: Choosing the Number of Components
# ======================================================================

# The number of components, from 1 to 50, is chosen by leave-one-out cross validation (LOOCV). PLS uses the labels, so the components are recomputed in every fold without the held-out instance. PCA is treated in the same way.

# ---- Task 4.1: Functions -----------------------------------------------

calc_comps = function(X_fit, G_fit, X_new, method, p) {
  # Learn the projection from the fitting data only
  if (method == "PCA") {
    proj = prcomp(X_fit)$rotation[, 1:p, drop = FALSE]
  } else {
    proj = plsr(G_fit ~ X_fit, ncomp = p)$projection[, 1:p, drop = FALSE]
  }
  # New data is centred with the means of the fitting data
  means = colMeans(X_fit)
  Z_fit = sweep(X_fit, 2, means) %*% proj
  Z_new = sweep(X_new, 2, means) %*% proj
  colnames(Z_fit) = colnames(Z_new) = paste0("Z", 1:p)
  return(list(fit = as.data.frame(Z_fit), new = as.data.frame(Z_new)))
}

predict_clf = function(Z_fit, G_fit, Z_new, clf) {
  df_fit = cbind(Z_fit, G = G_fit)
  if (clf == "QDA") {
    model = qda(G ~ ., data = df_fit)
    return(as.numeric(as.character(predict(model, Z_new)$class)))
  }
  # Perfectly separated classes make glm raise warnings
  model = suppressWarnings(glm(G ~ ., data = df_fit, family = binomial(link = "logit")))
  return(as.numeric(predict(model, Z_new, type = "response") > 0.5))
}

calc_errs_loocv = function(X, G, method, clf) {
  errs = rep(0, P_MAX)
  for (i in 1:nrow(X)) {
    Z = calc_comps(X[-i, ], G[-i], X[i, , drop = FALSE], method, P_MAX)
    for (p in 1:P_MAX) {
      pred = predict_clf(Z$fit[, 1:p, drop = FALSE], G[-i], Z$new[, 1:p, drop = FALSE], clf)
      errs[p] = errs[p] + (pred != G[i])
    }
  }
  return(errs / nrow(X))
}

# ---- Task 4.2: LOOCV Errors --------------------------------------------

cv_qda_pca = calc_errs_loocv(X_tran, G_tran, "PCA", "QDA")
cv_qda_pls = calc_errs_loocv(X_tran, G_tran, "PLS", "QDA")
cv_lgs_pca = calc_errs_loocv(X_tran, G_tran, "PCA", "Logistic")
cv_lgs_pls = calc_errs_loocv(X_tran, G_tran, "PLS", "Logistic")

cvs = list("QDA + PCA" = cv_qda_pca, "QDA + PLS" = cv_qda_pls, "Logistic + PCA" = cv_lgs_pca, "Logistic + PLS" = cv_lgs_pls)

# In case of ties, the smallest number of components is chosen
p_best  = sapply(cvs, which.min)
cv_best = sapply(cvs, min)

print(data.frame(Classifier = names(cvs), Components = p_best, LOOCV_Error = round(cv_best, 3)), row.names = FALSE)

par(mfrow = c(2, 2))
for (name in names(cvs)) {
  plot(1:P_MAX, cvs[[name]], type = "l", xlab = "Number of Components", ylab = "LOOCV Error", main = name)
  points(p_best[name], cv_best[name], col = "red", pch = 16)
}

# ---- Task 4.3: What Happens if PLS Is Not Refitted in Each Fold --------

# For comparison, the PLS components are computed once from the whole training set and LOOCV is applied only to the classifier.

calc_errs_loocv_fixed = function(Z, G, clf) {
  errs = rep(0, P_MAX)
  Z = as.data.frame(Z[, 1:P_MAX])
  colnames(Z) = paste0("Z", 1:P_MAX)
  for (p in 1:P_MAX) {
    for (i in 1:nrow(Z)) {
      pred = predict_clf(Z[-i, 1:p, drop = FALSE], G[-i], Z[i, 1:p, drop = FALSE], clf)
      errs[p] = errs[p] + (pred != G[i])
    }
  }
  return(errs / nrow(Z))
}

cv_qda_leak = calc_errs_loocv_fixed(Z_pls, G_tran, "QDA")
cv_lgs_leak = calc_errs_loocv_fixed(Z_pls, G_tran, "Logistic")

print(paste("QDA + PLS, smallest LOOCV error without refitting:", round(min(cv_qda_leak), 3)))
print(paste("QDA + PLS, smallest LOOCV error with refitting:", round(min(cv_qda_pls), 3)))
writeLines("")
print(paste("Logistic + PLS, smallest LOOCV error without refitting:", round(min(cv_lgs_leak), 3)))
print(paste("Logistic + PLS, smallest LOOCV error with refitting:", round(min(cv_lgs_pls), 3)))

# **Why PLS has to be refitted**
# Without refitting, both classifiers make no LOOCV errors with PLS components. This is data leakage: the components were built with the label of the held-out instance, so that instance is no longer unseen. Refitting in each fold gives errors of 0.040 and 0.067, and these values are used to choose the number of components.
# **PCA or PLS (decided before looking at the test set)**
# - **QDA:** PLS is preferred. It has a lower LOOCV error (0.040 against 0.067) with half as many components (10 against 20). Fewer components matter for QDA, which estimates a separate covariance matrix for each class.
# - **Logistic regression:** PCA is preferred, with a LOOCV error of 0.040 against 0.067. PLS needs only 2 components, but makes more errors.
# Both gaps are only 4 instances out of 150, and the smallest of 50 LOOCV errors is an optimistic estimate, so neither preference is strong.

# ======================================================================
# Task 5: Test Errors of the Reduced Classifiers
# ======================================================================

calc_pred_test = function(method, clf, p) {
  Z = calc_comps(X_tran, G_tran, X_test, method, p)
  return(predict_clf(Z$fit, G_tran, Z$new, clf))
}

preds = list(
  "QDA + PCA"      = calc_pred_test("PCA", "QDA",      p_best["QDA + PCA"]),
  "QDA + PLS"      = calc_pred_test("PLS", "QDA",      p_best["QDA + PLS"]),
  "Logistic + PCA" = calc_pred_test("PCA", "Logistic", p_best["Logistic + PCA"]),
  "Logistic + PLS" = calc_pred_test("PLS", "Logistic", p_best["Logistic + PLS"])
)

n_errs = sapply(preds, function(pred) sum(pred != G_test))

print(data.frame(Classifier = names(preds), Components = p_best[names(preds)], Test_Errors = n_errs, Test_Error_Rate = round(n_errs / length(G_test), 3)), row.names = FALSE)

# ======================================================================
# Task 6: Random Forest
# ======================================================================

# ---- Task 6.1: Number of Trees -----------------------------------------

# The default number of candidate variables at each split is used, which is 19 for 365 predictors. The out-of-bag (OOB) error is followed as trees are added to one forest.

set.seed(SEED)
model_rf_max = randomForest(X_tran, factor(G_tran), ntree = B_MAX)
errs_oob = model_rf_max$err.rate[, "OOB"]

print(paste("Number of candidate variables at each split:", model_rf_max$mtry))
for (b in c(10, 50, 100, 200, 500, 1000)) {
  print(paste("OOB error with", b, "trees:", round(errs_oob[b], 3)))
}

plot(1:B_MAX, errs_oob, type = "l", xlab = "Number of Trees", ylab = "OOB Error", main = "OOB Error of the Random Forest")

# The OOB error drops quickly over the first 50 trees and then only moves between about 0.07 and 0.09, which is a difference of two instances. Choosing the number of trees with the smallest OOB error would mostly pick up this noise. Adding more trees does not make a random forest overfit, so 500 trees are used, well after the curve has levelled off.

B = 500

set.seed(SEED)
model_rf = randomForest(X_tran, factor(G_tran), ntree = B, importance = TRUE)

# ---- Task 6.2: Variable Importance -------------------------------------

varImpPlot(model_rf, type = 1, main = "Mean Decrease in OOB Accuracy")
varImpPlot(model_rf, type = 2, main = "Mean Decrease in Gini Index")

imp_acc  = importance(model_rf, type = 1)[, 1]
imp_gini = importance(model_rf, type = 2)[, 1]

par(mfrow = c(2, 1), mar = c(4, 4, 2, 1))
plot(1:365, imp_acc, type = "h", xlab = "Day of the Year", ylab = "Importance", main = "Mean Decrease in OOB Accuracy")
plot(1:365, imp_gini, type = "h", xlab = "Day of the Year", ylab = "Importance", main = "Mean Decrease in Gini Index")

print("20 most important days by the Gini index:")
print(sort(as.numeric(sub("X", "", names(sort(imp_gini, decreasing = TRUE))[1:20]))))

# The most important days are mainly from early January to early March, together with 31 December, and a smaller group of days in the middle of the year also stands out. These are periods where the two classes differ in Task 1.2: summer is the wet season in the North, while winter is wetter in the South. The difference is much larger in summer, which explains why summer days rank highest.
# Neighbouring days carry similar information, so the importance is shared among many correlated predictors and the ranking of individual days should not be read too closely.

# ---- Task 6.3: Test Error ----------------------------------------------

pred_rf = as.numeric(as.character(predict(model_rf, X_test)))
n_errs_rf = sum(pred_rf != G_test)

print(paste("Test errors:", n_errs_rf))
print(paste("Test error rate:", round(n_errs_rf / length(G_test), 3)))

# ---- Task 6.4: Stability of the Random Forest --------------------------

# Forests are trained with 100 different random seeds for several numbers of trees.

calc_errs_rf = function(b) {
  sapply(1:N_SEEDS, function(seed) {
    set.seed(seed)
    model = randomForest(X_tran, factor(G_tran), ntree = b)
    sum(predict(model, X_test) != factor(G_test, levels = c(0, 1)))
  })
}

bs = c(10, 50, 100, 500, 1000)
errs_rf = sapply(bs, calc_errs_rf)
colnames(errs_rf) = bs

print(data.frame(Trees = bs, Mean_Errors = round(colMeans(errs_rf), 2), SD = round(apply(errs_rf, 2, sd), 2), Min = apply(errs_rf, 2, min), Max = apply(errs_rf, 2, max)), row.names = FALSE)

boxplot(errs_rf, xlab = "Number of Trees", ylab = "Number of Test Errors", main = "Test Errors over 100 Random Seeds")

# The test error changes with the seed, because each tree is grown on a random bootstrap sample and each split considers a random subset of the predictors.
# Using more trees averages over more of this randomness. The standard deviation of the number of test errors falls from 1.18 with 10 trees to about 0.8 with 50 or more trees, and the range narrows from 0–6 to 2–4. It does not reach zero, probably because a few test instances receive close to half of the votes and can fall on either side. Fixing the seed makes a result reproducible, but does not make the forest itself more stable.

# ======================================================================
# Task 7: Comparison of the Five Classifiers
# ======================================================================

n_errs_all = c(n_errs, "Random Forest" = n_errs_rf)
n_test = length(G_test)

# Exact 95% confidence intervals of the test error rates
cis = t(sapply(n_errs_all, function(n) binom.test(n, n_test)$conf.int))

df_res = data.frame(
  Classifier = names(n_errs_all),
  CV_Error   = round(c(cv_best[names(preds)], errs_oob[B]), 3),
  Test_Errors = n_errs_all,
  Test_Error_Rate = round(n_errs_all / n_test, 3),
  CI_Lower = round(cis[, 1], 3),
  CI_Upper = round(cis[, 2], 3)
)

print(df_res, row.names = FALSE)

# - **Logistic + PLS** has the fewest test errors (1), followed by QDA + PLS and Logistic + PCA (2 each) and the random forest (3, which is also about its average over 100 seeds).
# - **QDA + PCA** has the most test errors (6). It uses 20 components, so each class needs 20 means and 210 variance and covariance terms, estimated from only 58 instances for the North. This high variance is a likely cause.
# - **PLS** builds its components with the label, so it needed fewer of them than PCA for each classifier (10 against 20 for QDA, and 2 against 10 for logistic regression).
# - The **random forest** works directly on all 365 predictors without dimension reduction.
# - The test set has only 41 instances and all the confidence intervals overlap. These results do not show that any of the five classifiers is reliably better than another.
