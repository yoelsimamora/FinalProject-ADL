# ============================================================================
# SPATIAL HURDLE KALIMANTAN v2 — 6 MODEL CONFIGURATIONS + OPTUNA TUNING
# Stage 1: XGBoost (Optuna), FL-XGB Fusion (Optuna), XGB-DualFocal (Optuna)
# Stage 2: ZTNB (glmmTMB) and ZTNB-BYM2 (INLA, outlier-guarded MC)
# Validation: 5 outer folds / 4 inner folds; 1 x 1 degree spatial blocks
#             (matched with Analisis.R)
# Prediction: hard gating, I(p >= threshold) * E[Y | Y > 0]
# ============================================================================

options(stringsAsFactors = FALSE)
set.seed(2025)

# ---- 0. Project paths and settings -----------------------------------------
PROJECT_DIR <- normalizePath(getwd(), winslash = "/", mustWork = TRUE)
DATA_FILE <- file.path(PROJECT_DIR, "data_model_11kovariat_2026_08.csv")
PY_FILE <- file.path(PROJECT_DIR, "fl_xgb_fusion.py")
OUT_DIR <- file.path(PROJECT_DIR, "hasil_perbandingan_6model_v2")
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

STAGE1_CKPT_DIR <- file.path(OUT_DIR, "checkpoint_stage1")
STAGE2_CKPT_DIR <- file.path(OUT_DIR, "checkpoint_stage2")
dir.create(STAGE1_CKPT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(STAGE2_CKPT_DIR, recursive = TRUE, showWarnings = FALSE)

N_OUTER <- 5L
N_INNER <- 4L
N_TRIALS_CV <- 40L
N_TRIALS_FINAL <- 60L
SEED <- 2025L
N_THREAD <- max(1L, parallel::detectCores(logical = FALSE) - 1L)
XGB_MAX_ROUNDS <- 2000L
XGB_EARLY_STOP <- 50L
FL_EPOCHS <- 35L
BYM2_MC_SAMPLES <- 1000L
BYM2_ETA_SD_CAP <- 1.0

if (!file.exists(DATA_FILE)) stop("CSV tidak ditemukan: ", DATA_FILE)
if (!file.exists(PY_FILE)) stop("fl_xgb_fusion.py tidak ditemukan di folder proyek.")

# ---- 1. Packages & Python setup --------------------------------------------
cran_pkgs <- c("data.table", "xgboost", "PRROC", "glmmTMB", "reticulate", "ggplot2", "sf")
need <- cran_pkgs[!vapply(cran_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(need)) install.packages(need)
if (!requireNamespace("INLA", quietly = TRUE)) {
  install.packages("INLA", repos = c(getOption("repos"),
    INLA = "https://inla.r-inla-download.org/R/stable"), dep = TRUE)
}
suppressPackageStartupMessages({
  library(data.table); library(xgboost); library(PRROC); library(glmmTMB)
  library(reticulate); library(INLA); library(ggplot2); library(sf)
})

# Kunci reticulate ke Python sistem (atau RETICULATE_PYTHON)
py_bin <- Sys.getenv("RETICULATE_PYTHON", unset = "")
if (!nzchar(py_bin)) {
  py_sys <- Sys.which("python")
  if (nzchar(py_sys)) py_bin <- normalizePath(py_sys, winslash = "/", mustWork = FALSE)
}
if (nzchar(py_bin) && file.exists(py_bin)) {
  use_python(py_bin, required = TRUE)
}

for (pkg in c("numpy", "torch", "xgboost", "optuna")) {
  if (!py_module_available(pkg)) py_install(pkg, pip = TRUE)
}
optuna <- import("optuna")
optuna$logging$set_verbosity(optuna$logging$WARNING)
source_python(PY_FILE)

# ---- 2. Read and prepare data ----------------------------------------------
d <- fread(DATA_FILE)
required <- c("cell_id", "provinsi", "ix", "iy", "lon", "lat", "Y",
  "hujan_3bln_sebelum_mm", "hari_kering_bln_sebelum",
  "lengas_tanah_3bln_sebelum", "tc_pohon", "tc_pertanian_semak",
  "hilang_hutan_3thn_frac", "gambut_frac_kementan", "konsesi_jarak_min",
  "elevasi_m", "jarak_jalan_km", "jarak_permukiman_km")
miss_cols <- setdiff(required, names(d))
if (length(miss_cols)) stop("Kolom wajib tidak ditemukan: ", paste(miss_cols, collapse = ", "))
if (anyNA(d[, ..required])) stop("Ada NA pada kolom wajib. Tangani sebelum pemodelan.")
if (any(d$Y < 0) || any(abs(d$Y - round(d$Y)) > 1e-8)) stop("Y harus berupa hitungan bulat non-negatif.")
if (anyDuplicated(d$cell_id)) stop("cell_id tidak unik.")
setorder(d, cell_id)
d[, z := as.integer(Y > 0)]
d[, `:=`(
  hujan3 = hujan_3bln_sebelum_mm,
  hari_kering = hari_kering_bln_sebelum,
  lengas = lengas_tanah_3bln_sebelum,
  pohon = tc_pohon,
  tani_semak = tc_pertanian_semak,
  hilang_hutan = hilang_hutan_3thn_frac,
  gambut = gambut_frac_kementan,
  log_konsesi = log1p(konsesi_jarak_min),
  elevasi = elevasi_m,
  log_jalan = log1p(jarak_jalan_km),
  log_mukim = log1p(jarak_permukiman_km)
)]
X_NAMES <- c("hujan3", "hari_kering", "lengas", "pohon", "tani_semak",
  "hilang_hutan", "gambut", "log_konsesi", "elevasi", "log_jalan", "log_mukim")
if (any(!vapply(d[, ..X_NAMES], is.numeric, logical(1)))) stop("Semua kovariat harus numerik.")
if (any(!is.finite(as.matrix(d[, ..X_NAMES])))) stop("Kovariat mengandung Inf/NaN.")
if (length(unique(d$z)) != 2L) stop("Stage 1 membutuhkan dua kelas pada keseluruhan data.")
cat("Rows:", nrow(d), " | positives:", sum(d$z), " | prevalence:", round(mean(d$z), 4), "\n")

# ---- 3. Spatial blocks (1 x 1 deg, matched with Analisis.R) ----------------
d[, block_id := paste(floor(lon), floor(lat), sep = "_")]

assign_spatial_folds_1deg <- function(block_id, y, K, seed = 2025L) {
  stopifnot(length(block_id) == length(y))
  set.seed(as.integer(seed))
  a <- data.table(i = seq_along(y), block = as.character(block_id), y = as.integer(y))
  bs <- a[, .(n_sel = .N, n_terbakar = sum(y)), by = block][sample(.N)][order(-n_terbakar)]
  beban <- data.table(fold = seq_len(K), n_terbakar = 0L, n_sel = 0L)
  set(bs, j = "fold", value = NA_integer_)
  for (j in seq_len(nrow(bs))) {
    f <- beban[order(n_terbakar, n_sel, fold)][1L, fold]
    set(bs, i = j, j = "fold", value = f)
    beban[fold == f, `:=`(
      n_terbakar = n_terbakar + bs$n_terbakar[j],
      n_sel = n_sel + bs$n_sel[j]
    )]
  }
  out <- merge(a[, .(i, block)], bs[, .(block, fold)], by = "block", all.x = TRUE, sort = FALSE)
  setorder(out, i)
  if (anyNA(out$fold)) stop("Ada blok 1x1 derajat yang belum memperoleh fold.")
  out$fold
}

d[, fold := assign_spatial_folds_1deg(block_id, z, N_OUTER, SEED)]
fold_check <- d[, .(n_cells = .N, positives = sum(z), prevalence = mean(z),
                    n_blocks = uniqueN(block_id)), by = fold][order(fold)]
fwrite(fold_check, file.path(OUT_DIR, "diagnostik_outer_folds.csv"))
cat("\n--- Diagnostik Outer Folds (Blok 1x1 derajat) ---\n")
print(fold_check)
if (any(fold_check$n_cells == 0) || any(fold_check$positives == 0)) {
  stop("Ada outer fold kosong / tanpa kelas positif.")
}

make_inner_folds <- function(blocks, y, K = N_INNER, seed = 2025L) {
  f <- assign_spatial_folds_1deg(blocks, y, K, seed)
  split(seq_along(y), f)
}

scale_train_test <- function(dd, tr, te) {
  mu <- vapply(dd[tr, ..X_NAMES], mean, numeric(1))
  ss <- vapply(dd[tr, ..X_NAMES], sd, numeric(1))
  ss[!is.finite(ss) | ss == 0] <- 1
  list(train = scale(as.matrix(dd[tr, ..X_NAMES]), mu, ss),
       test = scale(as.matrix(dd[te, ..X_NAMES]), mu, ss), center = mu, scale = ss)
}

# ---- 4. Stage 1 helpers & Optuna Tuning ------------------------------------
get_cv_best_iter <- function(cv, min_rounds = 50L) {
  bi <- cv$early_stop$best_iteration
  if (is.null(bi) || length(bi) == 0L || !is.finite(bi)) bi <- cv$best_iteration
  if (is.null(bi) || length(bi) == 0L || !is.finite(bi)) {
    bi <- which.max(cv$evaluation_log$test_aucpr_mean)
  }
  max(as.integer(min_rounds), as.integer(bi))
}

tune_xgb_optuna <- function(X_mat, y_vec, folds_list, n_trials = 40L, seed = 2025L) {
  inner_id <- integer(length(y_vec))
  for (j in seq_along(folds_list)) inner_id[folds_list[[j]]] <- j
  if (any(inner_id == 0L)) stop("Inner fold IDs tidak lengkap untuk Optuna.")

  res <- tune_xgb_optuna_py(
    X_train = X_mat,
    y_train = y_vec,
    inner_fold_id = inner_id,
    n_trials = as.integer(n_trials),
    max_rounds = as.integer(XGB_MAX_ROUNDS),
    early_stop = as.integer(XGB_EARLY_STOP),
    nthread = as.integer(N_THREAD),
    seed = as.integer(seed)
  )

  bp <- res$params
  best_params <- list(
    booster          = "gbtree",
    tree_method      = "hist",
    objective        = "binary:logistic",
    eval_metric      = "aucpr",
    eta              = as.numeric(bp$eta),
    max_depth        = as.integer(bp$max_depth),
    min_child_weight = as.numeric(bp$min_child_weight),
    subsample        = as.numeric(bp$subsample),
    colsample_bytree = as.numeric(bp$colsample_bytree),
    gamma            = as.numeric(bp$gamma),
    reg_alpha        = as.numeric(bp$reg_alpha),
    reg_lambda       = as.numeric(bp$reg_lambda),
    max_delta_step   = as.numeric(bp$max_delta_step),
    seed             = as.integer(seed),
    nthread          = as.integer(N_THREAD),
    verbosity        = 0L
  )
  best_nrounds <- max(50L, as.integer(res$nrounds))
  trials_dt <- rbindlist(lapply(res$trials, as.data.table), fill = TRUE)
  gc(FALSE)

  list(params = best_params, nrounds = best_nrounds,
       best_aucpr = as.numeric(res$best_aucpr), trials = trials_dt)
}

fit_warm_xgb <- function(X, y, params, nrounds) {
  xgb.train(params = params, data = xgb.DMatrix(X, label = y),
            nrounds = nrounds, verbose = 0)
}

spatial_oof_prob <- function(X, y, blocks, params, nrounds, seed) {
  folds <- make_inner_folds(blocks, y, N_INNER, seed)
  oof <- rep(NA_real_, length(y))
  for (j in seq_along(folds)) {
    va <- folds[[j]]; it <- setdiff(seq_along(y), va)
    if (length(unique(y[it])) < 2L) stop("Inner training fold hanya memiliki satu kelas.")
    mm <- fit_warm_xgb(X[it, , drop = FALSE], y[it], params, nrounds)
    oof[va] <- predict(mm, xgb.DMatrix(X[va, , drop = FALSE]))
  }
  if (any(!is.finite(oof))) stop("OOF predictions tidak lengkap.")
  pmin(pmax(oof, 1e-6), 1 - 1e-6)
}

fit_dualfocal_xgb <- function(Xtr, ytr, Xte, blocks, params, nrounds, seed) {
  p_warm <- predict(fit_warm_xgb(Xtr, ytr, params, nrounds), xgb.DMatrix(Xtr))
  p_oof <- spatial_oof_prob(Xtr, ytr, blocks, params, nrounds, seed)
  p_bar <- pmin(pmax((p_warm + p_oof) / 2, 1e-6), 1 - 1e-6)
  w1 <- ifelse(ytr == 1, 0.70 * (1 - p_warm)^0.80, 0.30 * p_warm^0.80)
  w2 <- ifelse(ytr == 1, 0.70 * (1 - p_oof)^0.80, 0.30 * p_oof^0.80)
  h <- -(p_bar * log(p_bar) + (1 - p_bar) * log(1 - p_bar)) / log(2)
  lambda <- pmin(pmax(0.65 + 0.75 * (h - 0.5), 0), 1)
  w <- exp(lambda * log(pmax(w1, 1e-8)) + (1 - lambda) * log(pmax(w2, 1e-8)))
  w <- pmin(pmax(w / mean(w), 0.1), 10)
  mm <- xgb.train(params = params, data = xgb.DMatrix(Xtr, label = ytr, weight = w),
                  nrounds = nrounds, verbose = 0)
  list(model = mm, p = predict(mm, xgb.DMatrix(Xte)), weights = w)
}

# ---- 5. Stage 2: ZTNB and ZTNB-BYM2 (with outlier guard) -------------------
form_x <- paste(X_NAMES, collapse = " + ")

# Queen adjacency on the complete grid
d[, node := seq_len(.N)]
key <- d[, .(ix, iy, node)]
dirs <- CJ(dx = -1:1, dy = -1:1)[!(dx == 0 & dy == 0)]
pairs <- rbindlist(lapply(seq_len(nrow(dirs)), function(j) {
  sh <- dirs[j]
  merge(key, key[, .(ix = ix - sh$dx, iy = iy - sh$dy, nb = node)],
        by = c("ix", "iy"), all = FALSE)[, .(node, nb)]
}), use.names = TRUE)
adj <- split(pairs$nb, factor(pairs$node, levels = d$node))
adj <- lapply(adj, function(v) sort(unique(as.integer(v))))
graph_file <- file.path(OUT_DIR, "graf_tetangga_queen.adj")
graph_lines <- c(as.character(nrow(d)), vapply(seq_len(nrow(d)), function(i) {
  nb <- adj[[i]]
  paste(c(i, length(nb), nb), collapse = " ")
}, character(1)))
writeLines(graph_lines, con = graph_file)

HYPER_BYM2 <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)),
                   phi = list(prior = "pc", param = c(0.5, 2/3)))
BYM2_TERM <- sprintf('f(node, model="bym2", graph="%s", scale.model=TRUE, hyper=HYPER_BYM2)',
                     normalizePath(graph_file, winslash = "/", mustWork = TRUE))
INLA_CTRL <- list(strategy = "simplified.laplace", int.strategy = "eb")

calc_ztnb_ey <- function(eta, theta, eta_max = 20) {
  eta_c <- pmax(pmin(eta, eta_max), -20)
  mu <- exp(eta_c)
  log_p0 <- -theta * log1p(mu / theta)
  denom <- pmax(-expm1(log_p0), 1e-12)
  mu / denom
}

fit_ztnb <- function(dd, tr, te) {
  trp <- tr[dd$Y[tr] > 0]
  if (length(trp) < 30L) stop("Observasi positif training terlalu sedikit untuk ZTNB.")
  fm <- as.formula(paste("Y ~", form_x))
  m <- glmmTMB(fm, family = truncated_nbinom2(link = "log"), data = dd[trp])
  eta <- as.numeric(predict(m, newdata = dd[te], type = "link", allow.new.levels = TRUE))
  theta <- as.numeric(sigma(m))
  if (!is.finite(theta) || theta <= 0) stop("Estimasi parameter size ZTNB tidak valid.")
  eta_max_tr <- log(max(dd$Y[trp]) * 1.5)
  ey <- calc_ztnb_ey(eta, theta, eta_max = eta_max_tr)
  if (any(!is.finite(ey)) || any(ey <= 0)) stop("Hasil E[Y | Y > 0] ZTNB tidak valid.")
  list(ey = ey, theta = theta, model = m)
}

fit_ztnb_bym2 <- function(dd, tr, te, seed = SEED, compute_dic = FALSE) {
  trp <- tr[dd$Y[tr] > 0]
  tmp <- copy(dd)
  tmp[, y_zt := NA_real_]
  tmp[trp, y_zt := Y]

  fm <- as.formula(paste("y_zt ~", form_x, "+", BYM2_TERM))
  ctrl_comp <- if (compute_dic) list(dic = TRUE, waic = TRUE) else list()

  m <- inla(
    fm,
    family = "zeroinflatednbinomial0",
    data = tmp,
    control.family = list(
      hyper = list(prob = list(initial = -20, fixed = TRUE))
    ),
    control.predictor = list(compute = TRUE, link = 1),
    control.compute = ctrl_comp,
    control.inla = INLA_CTRL,
    num.threads = N_THREAD,
    verbose = FALSE
  )

  eta <- m$summary.linear.predictor$mean[te]
  eta_sd <- m$summary.linear.predictor$sd[te]
  if (any(!is.finite(eta)) || any(!is.finite(eta_sd))) {
    stop("Linear predictor atau SD tidak valid.")
  }

  size_row <- grep("size", rownames(m$summary.hyperpar), ignore.case = TRUE)
  if (length(size_row) != 1L) {
    stop("Tidak dapat mengidentifikasi hyperparameter size pada output INLA.")
  }
  theta <- as.numeric(m$summary.hyperpar[size_row, "mean"])
  if (!is.finite(theta) || theta <= 0) stop("Estimasi parameter size tidak valid.")

  # Penanganan outlier log-normal ekor kanan (bebas leakage: batas dari data training saja):
  # 1) Cap eta_sd pada BYM2_ETA_SD_CAP (mencegah ledakan exp(eta + 0.5*sd^2) pada sel terisolasi)
  # 2) Cap eta_draw pada log(1.5 * max(Y_train_pos))
  eta_max_tr <- log(max(dd$Y[trp]) * 1.5)
  n_sd_capped <- sum(eta_sd > BYM2_ETA_SD_CAP)
  eta_sd_safe <- pmin(eta_sd, BYM2_ETA_SD_CAP)
  eta_safe <- pmax(pmin(eta, eta_max_tr), -20)

  set.seed(as.integer(seed))
  S <- BYM2_MC_SAMPLES
  eta_draw <- matrix(
    rnorm(length(te) * S, mean = rep(eta_safe, S), sd = rep(eta_sd_safe, S)),
    nrow = length(te), ncol = S
  )
  eta_draw <- pmax(pmin(eta_draw, eta_max_tr), -20)
  mu_draw <- exp(eta_draw)
  log_p0 <- -theta * log1p(mu_draw / theta)
  denom <- pmax(-expm1(log_p0), 1e-12)
  ey <- rowMeans(mu_draw / denom)

  if (any(!is.finite(ey)) || any(ey <= 0)) stop("Hasil E[Y | Y > 0] ZTNB-BYM2 tidak valid.")
  list(ey = ey, theta = theta, n_sd_capped = n_sd_capped,
       eta_mean = eta, eta_sd = eta_sd, model = m)
}

# ---- 6. Metrics and threshold ----------------------------------------------
best_f1_threshold <- function(y, p) {
  grid <- seq(0.05, 0.90, by = 0.005)
  f <- vapply(grid, function(t) {
    pr <- as.integer(p >= t)
    tp <- as.numeric(sum(pr == 1 & y == 1))
    fp <- as.numeric(sum(pr == 1 & y == 0))
    fn <- as.numeric(sum(pr == 0 & y == 1))
    if (tp == 0) return(0)
    precision <- tp / (tp + fp)
    recall <- tp / (tp + fn)
    2 * precision * recall / (precision + recall)
  }, numeric(1))
  grid[which.max(f)]
}

calc_class_metrics <- function(y, p, threshold) {
  pred <- as.integer(p >= threshold)
  tp <- as.numeric(sum(pred == 1 & y == 1)); tn <- as.numeric(sum(pred == 0 & y == 0))
  fp <- as.numeric(sum(pred == 1 & y == 0)); fn <- as.numeric(sum(pred == 0 & y == 1))
  precision <- if (tp + fp == 0) 0 else tp / (tp + fp)
  recall <- if (tp + fn == 0) 0 else tp / (tp + fn)
  f1 <- if (precision + recall == 0) 0 else 2 * precision * recall / (precision + recall)
  den <- sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
  mcc <- if (!is.finite(den) || den == 0) NA_real_ else (tp * tn - fp * fn) / den
  prauc <- if (length(unique(y)) < 2) NA_real_ else PRROC::pr.curve(p[y == 1], p[y == 0])$auc.integral
  rocauc <- if (length(unique(y)) < 2) NA_real_ else PRROC::roc.curve(p[y == 1], p[y == 0])$auc
  c(PR_AUC = prauc, ROC_AUC = rocauc, Brier = mean((p - y)^2),
    Accuracy = mean(pred == y), Precision = precision, Recall = recall, F1 = f1, MCC = mcc)
}

top10_capture <- function(y, score) {
  if (sum(y) == 0) return(NA_real_)
  ix <- order(score, decreasing = TRUE)
  sum(y[ix[seq_len(ceiling(0.1 * length(y)))]]) / sum(y)
}

calc_hurdle_metrics <- function(y, pi_hat, threshold, ey_hard, z, z_pred, ey_pos) {
  cm <- calc_class_metrics(z, pi_hat, threshold)
  err <- ey_hard - y
  rmse <- sqrt(mean(err^2))
  mae <- mean(abs(err))
  wmape <- (sum(abs(err)) / max(sum(y), 1)) * 100
  bias <- mean(err)
  sp <- suppressWarnings(cor(y, ey_hard, method = "spearman"))
  pr <- suppressWarnings(cor(y, ey_hard, method = "pearson"))
  top10 <- top10_capture(y, ey_hard)
  pos <- y > 0
  rmse_pos <- if (any(pos)) sqrt(mean((ey_hard[pos] - y[pos])^2)) else NA_real_
  mae_pos <- if (any(pos)) mean(abs(ey_hard[pos] - y[pos])) else NA_real_
  mape_pos <- if (any(pos)) mean(abs(ey_hard[pos] - y[pos]) / y[pos]) * 100 else NA_real_
  tp <- (z == 1L) & (z_pred == 1L)
  rmse_tp <- if (any(tp)) sqrt(mean((ey_pos[tp] - y[tp])^2)) else NA_real_
  mae_tp <- if (any(tp)) mean(abs(ey_pos[tp] - y[tp])) else NA_real_
  c(
    Threshold = threshold, cm,
    RMSE_All = rmse, MAE_All = mae, wMAPE_All = wmape, Bias = bias,
    Spearman_All = sp, Pearson_All = pr, Top10_Capture = top10,
    RMSE_Pos = rmse_pos, MAE_Pos = mae_pos, MAPE_Pos = mape_pos,
    RMSE_TP = rmse_tp, MAE_TP = mae_tp,
    Prop_Nol_Pred = mean(ey_hard == 0),
    Total_Obs = sum(y), Total_Pred = sum(ey_hard)
  )
}

# ---- 7. Outer CV: Stage 1 (3 models with Optuna tuning) --------------------
STAGE1_MODELS <- c("XGBoost", "FL_XGB_Fusion", "XGB_DualFocal")
pred_cv <- list()
fold_info <- list()

for (k in seq_len(N_OUTER)) {
  cat("\n========== STAGE 1 OUTER FOLD", k, "==========\n")
  tr <- which(d$fold != k)
  te <- which(d$fold == k)
  expected_cell_id <- as.character(d$cell_id[te])
  cache_file <- file.path(STAGE1_CKPT_DIR, paste0("fold_", k, ".rds"))

  if (file.exists(cache_file)) {
    cat("Memuat checkpoint Stage 1 fold", k, "\n")
    cached <- readRDS(cache_file)
    stopifnot(identical(as.integer(cached$fold), as.integer(k)),
              identical(as.character(cached$cell_id), expected_cell_id),
              nrow(cached$pred_fold) == length(te) * length(STAGE1_MODELS),
              setequal(unique(cached$pred_fold$model), STAGE1_MODELS))
    pred_fold <- cached$pred_fold
    info_fold <- cached$fold_info
  } else {
    t0 <- Sys.time()
    sc <- scale_train_test(d, tr, te)
    Xtr <- sc$train; Xte <- sc$test; ytr <- d$z[tr]

    inner_folds <- make_inner_folds(d$block_id[tr], ytr, N_INNER, SEED + k)
    cat("Menjalankan Optuna tuning (", N_TRIALS_CV, "trials) pada fold", k, "...\n")
    tuned <- tune_xgb_optuna(Xtr, ytr, inner_folds, n_trials = N_TRIALS_CV, seed = SEED + k)
    bp <- tuned$params
    nrounds <- tuned$nrounds
    cat(sprintf("  Optuna selesai: depth=%d, eta=%.4f, nrounds=%d, inner PR-AUC=%.4f\n",
                bp$max_depth, bp$eta, nrounds, tuned$best_aucpr))

    # Model 1: XGBoost (Optuna)
    m0 <- fit_warm_xgb(Xtr, ytr, bp, nrounds)
    p0 <- predict(m0, xgb.DMatrix(Xte))

    # Model 2: FL-XGB Fusion (Optuna params)
    inner_id <- integer(length(tr))
    for (j in seq_along(inner_folds)) inner_id[inner_folds[[j]]] <- j
    if (any(inner_id == 0L)) stop("Inner fold IDs tidak lengkap.")
    fl <- fl_xgb_predict(
      Xtr, ytr, Xte, inner_id,
      xgb_params = bp, nrounds = nrounds,
      epochs = FL_EPOCHS, batch_size = 128L, seed = SEED + 300L + k
    )

    # Model 3: XGB-DualFocal (Optuna params)
    m1 <- fit_dualfocal_xgb(
      Xtr, ytr, Xte, d$block_id[tr], bp, nrounds, SEED + 100L + k
    )

    base <- d[te, .(cell_id, fold, provinsi, lon, lat, Y, z)]
    pset <- list(
      XGBoost = p0,
      FL_XGB_Fusion = as.numeric(fl$p_fused),
      XGB_DualFocal = m1$p
    )
    pred_fold <- rbindlist(lapply(names(pset), function(nm) {
      cbind(copy(base), model = nm,
            pi = pmin(pmax(as.numeric(pset[[nm]]), 1e-6), 1 - 1e-6))
    }))

    info_fold <- data.table(
      fold = k, n_train = length(tr), n_test = length(te),
      xgb_eta = bp$eta, xgb_depth = bp$max_depth,
      xgb_min_child_weight = bp$min_child_weight,
      xgb_subsample = bp$subsample, xgb_colsample = bp$colsample_bytree,
      xgb_gamma = bp$gamma, xgb_alpha = bp$reg_alpha,
      xgb_lambda = bp$reg_lambda, xgb_max_delta_step = bp$max_delta_step,
      xgb_nrounds = nrounds, xgb_inner_aucpr = tuned$best_aucpr,
      FL_gate_mean_DNN = mean(fl$w_dnn),
      FL_temperature = as.numeric(fl$temperature),
      menit_stage1 = round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 2)
    )

    cache_tmp <- paste0(cache_file, ".tmp")
    saveRDS(list(fold = k, cell_id = expected_cell_id,
                 pred_fold = pred_fold, fold_info = info_fold), cache_tmp)
    if (!file.rename(cache_tmp, cache_file)) stop("Gagal simpan checkpoint Stage 1 fold ", k)
    cat("Checkpoint Stage 1 fold", k, "berhasil disimpan.\n")
  }

  pred_cv[[k]] <- pred_fold
  fold_info[[k]] <- info_fold
}

Pcv <- rbindlist(pred_cv)
fold_info_all <- rbindlist(fold_info)
fwrite(Pcv, file.path(OUT_DIR, "cv_probabilitas_stage1.csv"))
fwrite(fold_info_all, file.path(OUT_DIR, "cv_info_fold_stage1.csv"))

# Threshold OOF (4 fold lainnya) & Evaluasi Stage 1
thresh <- Pcv[, {
  other <- Pcv[model == .BY$model & fold != .BY$fold]
  .(threshold = best_f1_threshold(other$z, other$pi))
}, by = .(model, fold)]
Pcv <- merge(Pcv, thresh, by = c("model", "fold"), sort = FALSE)
Pcv[, z_pred := as.integer(pi >= threshold)]

class_metrics <- Pcv[, c(list(threshold = threshold[1]),
                         as.list(calc_class_metrics(z, pi, threshold[1]))),
                     by = .(model, fold)]
fwrite(class_metrics, file.path(OUT_DIR, "metrik_stage1_per_fold.csv"))

ringkasan_stage1 <- class_metrics[, .(
  threshold_mean = mean(threshold, na.rm = TRUE),
  PR_AUC_mean = mean(PR_AUC, na.rm = TRUE), PR_AUC_sd = sd(PR_AUC, na.rm = TRUE),
  ROC_AUC_mean = mean(ROC_AUC, na.rm = TRUE), ROC_AUC_sd = sd(ROC_AUC, na.rm = TRUE),
  Brier_mean = mean(Brier, na.rm = TRUE), Brier_sd = sd(Brier, na.rm = TRUE),
  Accuracy_mean = mean(Accuracy, na.rm = TRUE),
  Precision_mean = mean(Precision, na.rm = TRUE), Precision_sd = sd(Precision, na.rm = TRUE),
  Recall_mean = mean(Recall, na.rm = TRUE), Recall_sd = sd(Recall, na.rm = TRUE),
  F1_mean = mean(F1, na.rm = TRUE), F1_sd = sd(F1, na.rm = TRUE),
  MCC_mean = mean(MCC, na.rm = TRUE), MCC_sd = sd(MCC, na.rm = TRUE)
), by = model][order(-PR_AUC_mean)]
fwrite(ringkasan_stage1, file.path(OUT_DIR, "ringkasan_stage1.csv"))
cat("\n--- Ringkasan Stage 1 (Outer CV, Blok 1x1 deg + Optuna) ---\n")
print(ringkasan_stage1)

# ---- 8. Stage 2 CV and 6 complete configurations ---------------------------
PH_list <- list()
s2_info_list <- list()

for (k in seq_len(N_OUTER)) {
  cat("\n===== STAGE 2 OUTER FOLD", k, "=====\n")
  tr <- which(d$fold != k)
  te <- which(d$fold == k)
  expected_cell_id <- as.character(d$cell_id[te])
  cache_file <- file.path(STAGE2_CKPT_DIR, paste0("fold_", k, ".rds"))

  if (file.exists(cache_file)) {
    cat("Memuat checkpoint Stage 2 fold", k, "\n")
    cached <- readRDS(cache_file)
    stopifnot(identical(as.integer(cached$fold), as.integer(k)),
              identical(as.character(cached$cell_id), expected_cell_id),
              nrow(cached$PH_fold) == length(te) * length(STAGE1_MODELS) * 2L)
    PH_fold <- cached$PH_fold
    s2_info <- cached$s2_info
  } else {
    t0 <- Sys.time()
    sc <- scale_train_test(d, tr, te)
    dd <- copy(d)
    for (j in seq_along(X_NAMES)) {
      set(dd, j = X_NAMES[j], value = (dd[[X_NAMES[j]]] - sc$center[j]) / sc$scale[j])
    }

    cat("Menjalankan ZTNB fold", k, "...\n")
    count1 <- fit_ztnb(dd, tr, te)
    cat("Menjalankan ZTNB-BYM2 fold", k, "...\n")
    count2 <- fit_ztnb_bym2(dd, tr, te, seed = SEED + 500L + k)
    cat(sprintf("  ZTNB theta=%.3f | ZTNB-BYM2 theta=%.3f | sel eta_sd di-cap=%d\n",
                count1$theta, count2$theta, count2$n_sd_capped))

    base <- d[te, .(cell_id, fold, provinsi, lon, lat, Y, z)]
    PH_fold_list <- list()
    for (nm in STAGE1_MODELS) {
      q <- Pcv[fold == k & model == nm]
      idx <- match(base$cell_id, q$cell_id)
      if (anyNA(idx) || !identical(q$cell_id[idx], base$cell_id)) {
        stop("Ketidaksesuaian cell_id Stage 1 vs Stage 2 pada fold ", k, ", model ", nm)
      }
      q <- q[idx]

      PH_fold_list[[length(PH_fold_list) + 1L]] <- cbind(
        copy(base), model = paste0(nm, "_ZTNB"),
        pi = q$pi, threshold = q$threshold, EY_pos = count1$ey
      )
      PH_fold_list[[length(PH_fold_list) + 1L]] <- cbind(
        copy(base), model = paste0(nm, "_ZTNB_BYM2"),
        pi = q$pi, threshold = q$threshold, EY_pos = count2$ey
      )
    }
    PH_fold <- rbindlist(PH_fold_list)
    s2_info <- data.table(
      fold = k, theta_ztnb = count1$theta, theta_ztnb_bym2 = count2$theta,
      n_sd_capped_bym2 = count2$n_sd_capped,
      menit_stage2 = round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 2)
    )

    cache_tmp <- paste0(cache_file, ".tmp")
    saveRDS(list(fold = k, cell_id = expected_cell_id,
                 PH_fold = PH_fold, s2_info = s2_info), cache_tmp)
    if (!file.rename(cache_tmp, cache_file)) stop("Gagal simpan checkpoint Stage 2 fold ", k)
    cat("Checkpoint Stage 2 fold", k, "berhasil disimpan.\n")
  }

  PH_list[[k]] <- PH_fold
  s2_info_list[[k]] <- s2_info
}

PH <- rbindlist(PH_list)
PH[, `:=`(
  z_pred = as.integer(pi >= threshold),
  EY_hard = as.integer(pi >= threshold) * EY_pos
)]
fwrite(PH, file.path(OUT_DIR, "cv_prediksi_hard_gating_6model.csv"))
fwrite(rbindlist(s2_info_list), file.path(OUT_DIR, "cv_info_fold_stage2.csv"))

# Evaluasi lengkap 6 konfigurasi
hurdle_metrics_fold <- PH[, as.list(calc_hurdle_metrics(
  Y, pi, threshold[1], EY_hard, z, z_pred, EY_pos
)), by = .(model, fold)]
fwrite(hurdle_metrics_fold, file.path(OUT_DIR, "metrik_hurdle_per_fold_6model.csv"))

ringkasan_6model <- hurdle_metrics_fold[, .(
  PR_AUC_mean = mean(PR_AUC, na.rm = TRUE),
  ROC_AUC_mean = mean(ROC_AUC, na.rm = TRUE),
  F1_mean = mean(F1, na.rm = TRUE),
  MCC_mean = mean(MCC, na.rm = TRUE),
  RMSE_All_mean = mean(RMSE_All, na.rm = TRUE), RMSE_All_sd = sd(RMSE_All, na.rm = TRUE),
  MAE_All_mean = mean(MAE_All, na.rm = TRUE), MAE_All_sd = sd(MAE_All, na.rm = TRUE),
  wMAPE_All_mean = mean(wMAPE_All, na.rm = TRUE),
  Bias_mean = mean(Bias, na.rm = TRUE),
  Spearman_mean = mean(Spearman_All, na.rm = TRUE),
  Pearson_mean = mean(Pearson_All, na.rm = TRUE),
  Top10_Capture_mean = mean(Top10_Capture, na.rm = TRUE),
  RMSE_Pos_mean = mean(RMSE_Pos, na.rm = TRUE),
  MAE_Pos_mean = mean(MAE_Pos, na.rm = TRUE),
  MAPE_Pos_mean = mean(MAPE_Pos, na.rm = TRUE),
  RMSE_TP_mean = mean(RMSE_TP, na.rm = TRUE),
  MAE_TP_mean = mean(MAE_TP, na.rm = TRUE),
  Prop_Nol_Pred_mean = mean(Prop_Nol_Pred, na.rm = TRUE),
  Total_Obs = sum(Total_Obs, na.rm = TRUE),
  Total_Pred = sum(Total_Pred, na.rm = TRUE)
), by = model][order(RMSE_All_mean)]
fwrite(ringkasan_6model, file.path(OUT_DIR, "ringkasan_perbandingan_6model.csv"))

# Format publikasi "mean ± sd" seperti Analisis.R
eval_cols <- setdiff(names(hurdle_metrics_fold), c("model", "fold", "Total_Obs", "Total_Pred"))
eval_hard_cv <- hurdle_metrics_fold[, lapply(.SD, function(x) {
  sprintf("%.3f ± %.3f", mean(x, na.rm = TRUE), sd(x, na.rm = TRUE))
}), by = model, .SDcols = eval_cols][order(model)]
fwrite(eval_hard_cv, file.path(OUT_DIR, "eval_hurdle_hard_cv_6model.csv"))

cat("\n--- Ringkasan Perbandingan 6 Konfigurasi Hurdle v2 (Outer CV) ---\n")
print(ringkasan_6model[, .(model, PR_AUC_mean, ROC_AUC_mean, F1_mean,
                           RMSE_All_mean, MAE_All_mean, Spearman_mean, Top10_Capture_mean)])

# ---- 9. Final full-data models & diagnostics (from Analisis.R) -------------
sc_all <- scale_train_test(d, seq_len(nrow(d)), seq_len(nrow(d)))
Xall <- sc_all$train; yall <- d$z
folds_all <- split(seq_len(nrow(d)), d$fold)

cat("\nMenjalankan Optuna tuning final (", N_TRIALS_FINAL, "trials) pada seluruh data...\n")
tuned_all <- tune_xgb_optuna(Xall, yall, folds_all, n_trials = N_TRIALS_FINAL, seed = SEED + 999L)
fwrite(tuned_all$trials, file.path(OUT_DIR, "optuna_trials_akhir.csv"))
bp_all <- tuned_all$params
nrounds_all <- tuned_all$nrounds

final_xgb <- fit_warm_xgb(Xall, yall, bp_all, nrounds_all)
final_dual <- fit_dualfocal_xgb(Xall, yall, Xall, d$block_id, bp_all, nrounds_all, SEED + 1001L)
inner_id_all <- d$fold
final_fl <- fl_xgb_predict(
  Xall, yall, Xall, inner_id_all,
  xgb_params = bp_all, nrounds = nrounds_all,
  epochs = FL_EPOCHS, batch_size = 128L, seed = SEED + 1003L
)

# SHAP untuk XGBoost final (seperti Analisis.R)
sh <- predict(final_xgb, xgb.DMatrix(Xall), predcontrib = TRUE)
colnames(sh) <- c(X_NAMES, "BIAS")
shap_dt <- data.table(kovariat = X_NAMES,
                      mean_abs_shap = colMeans(abs(sh[, X_NAMES])))[order(-mean_abs_shap)]
fwrite(shap_dt, file.path(OUT_DIR, "shap_xgb.csv"))

# Refit Stage 2 pada seluruh sel positif
dd_all <- copy(d)
for (j in seq_along(X_NAMES)) {
  set(dd_all, j = X_NAMES[j], value = (dd_all[[X_NAMES[j]]] - sc_all$center[j]) / sc_all$scale[j])
}
pos_all <- which(dd_all$Y > 0)
final_ztnb <- glmmTMB(as.formula(paste("Y ~", form_x)),
  family = truncated_nbinom2(link = "log"), data = dd_all[pos_all])

FINAL_BYM2_CACHE <- file.path(OUT_DIR, "final_bym2_cache.rds")
if (file.exists(FINAL_BYM2_CACHE)) {
  cat("\nMemuat final ZTNB-BYM2 dari checkpoint...\n")
  final_bym2 <- readRDS(FINAL_BYM2_CACHE)
} else {
  cat("\nMenjalankan final ZTNB-BYM2 pada seluruh data...\n")
  final_bym2 <- fit_ztnb_bym2(dd_all, seq_len(nrow(dd_all)), seq_len(nrow(dd_all)),
                              seed = SEED + 9999L, compute_dic = TRUE)
  cache_tmp <- paste0(FINAL_BYM2_CACHE, ".tmp")
  saveRDS(final_bym2, cache_tmp)
  if (!file.rename(cache_tmp, FINAL_BYM2_CACHE)) stop("Gagal menyimpan checkpoint final ZTNB-BYM2.")
}

# Diagnostik IRR Stage 2 & Hyperparameter BYM2 (seperti Analisis.R)
tab_glm <- function(est, se, model_nm) {
  data.table(kovariat = names(est), model = model_nm,
             IRR = exp(est), bawah_95 = exp(est - 1.96 * se), atas_95 = exp(est + 1.96 * se))
}
tab_inla <- function(m, model_nm) {
  s <- m$summary.fixed
  data.table(kovariat = rownames(s), model = model_nm,
             IRR = exp(s$mean), bawah_95 = exp(s$`0.025quant`), atas_95 = exp(s$`0.975quant`))
}
b2 <- fixef(final_ztnb)$cond
koef_s2 <- rbind(
  tab_glm(b2, sqrt(diag(vcov(final_ztnb)$cond)), "ZTNB"),
  tab_inla(final_bym2$model, "ZTNB_BYM2")
)[kovariat != "(Intercept)"]
koef_s2[, signifikan := bawah_95 > 1 | atas_95 < 1]
fwrite(koef_s2, file.path(OUT_DIR, "koef_stage2.csv"))

hyp_bym2 <- data.table(
  bagian = "Stage 2 (ZTNB+BYM2)",
  param = rownames(final_bym2$model$summary.hyperpar),
  final_bym2$model$summary.hyperpar[, c(1, 3, 5)]
)
fwrite(hyp_bym2, file.path(OUT_DIR, "bym2_hyper.csv"))

# Prediksi akhir Hard Gating
p_final <- list(
  XGBoost = predict(final_xgb, xgb.DMatrix(Xall)),
  FL_XGB_Fusion = as.numeric(final_fl$p_fused),
  XGB_DualFocal = final_dual$p
)
th_final <- thresh[, .(threshold_final = mean(threshold)), by = model]
eta_nb <- as.numeric(predict(final_ztnb, newdata = dd_all, type = "link"))
theta_nb <- as.numeric(sigma(final_ztnb))
ey_nb <- calc_ztnb_ey(eta_nb, theta_nb, eta_max = log(max(dd_all$Y[pos_all]) * 1.5))
ey_bym2 <- final_bym2$ey

Pfinal <- d[, .(cell_id, provinsi, lon, lat, Y, z)]
for (nm in STAGE1_MODELS) {
  tt <- th_final[model == nm, threshold_final]
  pp <- pmin(pmax(p_final[[nm]], 1e-6), 1 - 1e-6)
  Pfinal[[paste0("pi_", nm)]] <- pp
  Pfinal[[paste0("zpred_", nm)]] <- as.integer(pp >= tt)
  Pfinal[[paste0("EY_", nm, "_ZTNB")]] <- as.integer(pp >= tt) * ey_nb
  Pfinal[[paste0("EY_", nm, "_ZTNB_BYM2")]] <- as.integer(pp >= tt) * ey_bym2
}
fwrite(Pfinal, file.path(OUT_DIR, "prediksi_akhir_hard_gating_6model.csv"))
saveRDS(list(final_xgb = final_xgb, tuned_all = tuned_all, final_fl = final_fl,
  final_dual = final_dual, final_ztnb = final_ztnb, final_bym2 = final_bym2$model,
  thresholds = th_final, scaling_center = sc_all$center, scaling_scale = sc_all$scale),
  file.path(OUT_DIR, "model_final_6model.rds"))

# ---- 10. Publication-quality maps (adopted from Analisis.R) ----------------
fmt_lon <- function(x) ifelse(x < 0, paste0(abs(x), "\u00B0W"), ifelse(x > 0, paste0(x, "\u00B0E"), "0\u00B0"))
fmt_lat <- function(y) ifelse(y < 0, paste0(abs(y), "\u00B0S"), ifelse(y > 0, paste0(y, "\u00B0N"), "0\u00B0"))

shp_candidates <- c(
  file.path(PROJECT_DIR, "BATAS PROVINSI DESEMBER 2019 DUKCAPIL", "BATAS_PROVINSI_DESEMBER_2019_DUKCAPIL.shp"),
  file.path(dirname(PROJECT_DIR), "BATAS_PROVINSI_DESEMBER_2019_DUKCAPIL.shp")
)
shp_path <- shp_candidates[file.exists(shp_candidates)][1L]
kal_union_na <- NULL
if (!is.na(shp_path) && file.exists(shp_path)) {
  kal_union_na <- tryCatch({
    shp_indo <- st_make_valid(st_read(shp_path, quiet = TRUE))
    if (is.na(st_crs(shp_indo))) st_crs(shp_indo) <- 4326
    shp_indo <- st_transform(shp_indo, 4326)
    kal_prov <- c("KALIMANTAN BARAT", "KALIMANTAN SELATAN", "KALIMANTAN TENGAH",
                  "KALIMANTAN TIMUR", "KALIMANTAN UTARA")
    ku <- st_make_valid(st_union(shp_indo[shp_indo$PROVINSI %in% kal_prov, ]))
    st_crs(ku) <- NA
    ku
  }, error = function(e) {
    message("Shapefile tidak dapat dibuka (", conditionMessage(e), "); memakai coord_quickmap().")
    NULL
  })
}

xr_grid <- range(Pfinal$lon, na.rm = TRUE) + c(-0.15, 0.15)
yr_grid <- range(Pfinal$lat, na.rm = TRUE) + c(-0.15, 0.15)
half <- 0.05 / 2

# Peta 1: Klasifikasi Biner Tahap 1 (3 Model)
bin_long <- melt(
  Pfinal[, .(cell_id, lon, lat, z, zpred_XGBoost, zpred_FL_XGB_Fusion, zpred_XGB_DualFocal)],
  id.vars = c("cell_id", "lon", "lat", "z"),
  measure.vars = c("zpred_XGBoost", "zpred_FL_XGB_Fusion", "zpred_XGB_DualFocal"),
  variable.name = "Model", value.name = "Pred_Biner"
)
bin_long[, `:=`(
  Model_Label = fcase(
    Model == "zpred_XGBoost", sprintf("XGBoost-Optuna (thresh = %.2f)", th_final[model == "XGBoost", threshold_final]),
    Model == "zpred_FL_XGB_Fusion", sprintf("FL-XGB Fusion (thresh = %.2f)", th_final[model == "FL_XGB_Fusion", threshold_final]),
    Model == "zpred_XGB_DualFocal", sprintf("XGB-DualFocal (thresh = %.2f)", th_final[model == "XGB_DualFocal", threshold_final])
  ),
  Status_Pred = factor(Pred_Biner, levels = c(0L, 1L),
                       labels = c("Tidak Terbakar (0)", "Terbakar (1)"))
)]

p_biner <- ggplot() +
  geom_tile(data = bin_long, aes(x = lon, y = lat, fill = Status_Pred),
            width = 0.05, height = 0.05) +
  scale_fill_manual(name = "Klasifikasi Tahap 1",
                    values = c("Tidak Terbakar (0)" = "#E5E7EB", "Terbakar (1)" = "#DC2626")) +
  facet_wrap(~ Model_Label, ncol = 3) +
  scale_x_continuous(labels = fmt_lon) +
  scale_y_continuous(labels = fmt_lat) +
  labs(title = "Hard Gating Tahap 1: Peta Klasifikasi Biner (3 Model)",
       subtitle = "Blok Spasial 1x1 derajat + Optuna Tuning",
       x = "Bujur", y = "Lintang") +
  theme_bw(base_size = 10) +
  theme(panel.background = element_rect(fill = "#EAF3FA", color = NA),
        panel.grid.minor = element_blank(),
        strip.text = element_text(face = "bold"),
        legend.position = "bottom")
p_biner <- if (!is.null(kal_union_na)) {
  p_biner + geom_sf(data = kal_union_na, fill = NA, color = "grey30", linewidth = 0.4) +
    coord_sf(xlim = xr_grid, ylim = yr_grid, expand = FALSE)
} else p_biner + coord_quickmap(xlim = xr_grid, ylim = yr_grid, expand = FALSE)
ggsave(file.path(OUT_DIR, "peta_klasifikasi_biner_tahap1_3model.png"), p_biner, width = 14, height = 5.5, dpi = 300)

# Peta 2: Prediksi Hard Gating (6 Konfigurasi)
long_pred <- melt(Pfinal,
  id.vars = c("cell_id", "lon", "lat", "provinsi", "Y", "z"),
  measure.vars = grep("^EY_", names(Pfinal), value = TRUE),
  variable.name = "Model", value.name = "EY")
long_pred[, `:=`(
  xmin = lon - half, xmax = lon + half, ymin = lat - half, ymax = lat + half,
  log1p_pred = log1p(pmax(EY, 0))
)]

p_6model <- ggplot() +
  theme_bw(base_size = 10) +
  theme(
    panel.background = element_rect(fill = "#EAF3FA", color = NA),
    panel.grid.major = element_line(color = "grey75", linetype = "dashed", linewidth = 0.3),
    panel.grid.minor = element_blank(),
    strip.background = element_rect(fill = "#f1f5f9", color = "grey70"),
    strip.text = element_text(face = "bold", size = 9.5),
    legend.position = "right"
  ) +
  geom_rect(data = long_pred,
            aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax, fill = log1p_pred),
            color = NA) +
  scale_fill_distiller(palette = "YlOrRd", direction = 1, name = "Hard-Gated E[Y]\n[log1p scale]") +
  facet_wrap(~ Model, ncol = 2) +
  scale_x_continuous(labels = fmt_lon) +
  scale_y_continuous(labels = fmt_lat) +
  labs(title = "Hard Gating: Prediksi Hotspot 6 Konfigurasi (v2 Optuna + Blok 1x1 deg)",
       subtitle = "E[Y]_hard = I(P(Y > 0) >= thresh) * E[Y | Y > 0]",
       x = "Longitude", y = "Latitude")
p_6model <- if (!is.null(kal_union_na)) {
  p_6model + geom_sf(data = kal_union_na, fill = NA, color = "#C00000", linewidth = 0.5) +
    coord_sf(xlim = xr_grid, ylim = yr_grid, expand = FALSE)
} else p_6model + coord_quickmap(xlim = xr_grid, ylim = yr_grid, expand = FALSE)
ggsave(file.path(OUT_DIR, "peta_prediksi_6model_hard.png"), p_6model, width = 14, height = 11, dpi = 250)

cat("\nSELESAI. Output v2: ", normalizePath(OUT_DIR, winslash = "/"), "\n")
