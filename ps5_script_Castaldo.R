# EC 422 Problem Set 5 - Enzo Castaldo
# Set your FRED key in the CONSOLE only (never in this file):
#   fredr_set_key("your key here")

library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)

# ============================================================
# Part 2 - Penalized Regression: Unemployment with 121 Predictors
# ============================================================

# ---- 2.1 The Data ----
fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()
y <- fm_u$y_next

train <- fm_u$date < as.Date("1979-12-01")                                       # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]

# 2.1b
mean(y_train)
mean(y_val)
# 2.1b ANSWER:
# 2.1b ANSWER: The mean of next month's change in unemployment is 0.0025
# percentage points in the training sample (1960-1979) and -0.005 in the
# validation sample (1980-1989). Both are very close to zero, so on average
# the unemployment rate barely changed from month to month. Multiplying by the
# number of months, unemployment rose about 0.6 points over 1960-1979 (236
# months x 0.0025) and fell about 0.6 points over 1980-1989 (120 months x
# -0.005). So the level ended each sample close to where it started, even
# though it rose and fell a lot in between (recessions vs. expansions).
# ---- 2.2 Choose lambda on a validation sample ----
grid <- 10^seq(2, -3, length.out = 60)
fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)
# 2.2 ANSWER:
# 2.2 ANSWER: The lasso chooses lambda = 0.0126 and ridge chooses lambda = 0.287.
# When lambda is very large, the penalty dominates: the lasso sets every
# parameter to zero (the flat part of the red line), and ridge shrinks them
# almost to zero, so both just forecast the training-sample mean and ignore
# all 121 predictors. That's too much bias (underfitting). When lambda is very
# small there is almost no penalty, so the model is close to OLS with 121
# predictors and only ~237 observations. It fits noise in the training data
# and forecasts poorly out of sample, which is too much variance
# (overfitting). The best lambda in the middle balances the two.

# ---- 2.3 Which variables does the lasso select? ----
first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)
kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))
kept
nrow(kept)
# 2.3 ANSWER:
## 2.3 ANSWER: The lasso keeps 19 of 121 series. The top five are USTPU (-),
# NDMANEMP (-), and IPMAT (-), which are employment and production growth
# (tcode 5); HOUSTW (-), log housing starts in the West (tcode 4); and
# CUSR0000SAS (+), the change in services CPI inflation (tcode 6). The
# negative signs make sense: a stronger economy means unemployment falls
# next month. The positive sign on services inflation is harder to explain
# and may be noise. UNRATE itself is not among the series kept.

# ---- 2.4 The horse race (slow: a few minutes) ----
origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]
e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results
length(origins)   # number of forecasts

saveRDS(list(e_ar = e_ar, e_ridge = e_ridge, e_lasso = e_lasso,
             n_kept = n_kept, dates = fm_u$date[origins],
             unrate_results = unrate_results),
        "results/unrate_race.rds")

## 2.4a ANSWER: There are 360 forecasts (Jan 1990 - Dec 2019).
#   Model  RMSE   MAE
#   AR(1)  0.152  0.116
#   Ridge  0.144  0.111
#   Lasso  0.136  0.107
# The lasso forecasts best on both RMSE and MAE, cutting RMSE by about 10.5%
# relative to the AR(1): (0.152 - 0.136) / 0.152.

# 2.4b
forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)
# 2.4b ANSWER: DM = 3.80, p-value = 0.0002. We reject equal accuracy. Since
# the AR(1) is listed first, the positive DM means the AR(1) has larger
# squared errors, so the lasso is significantly more accurate.


# 2.4c
tibble(date = fm_u$date[origins], n_kept = n_kept) |>
  ggplot(aes(date, n_kept)) +
  geom_line() +
  labs(title = "Number of Series Kept by the Lasso in Each Training Sample",
       x = "Forecast origin", y = "Series kept") +
  theme_minimal()

# 2.4c ANSWER: No. The lasso keeps between 15 and 24 series depending on the
# training sample. It jumps up to about 24 in the late 1990s, then drifts
# down to 15-17 after 2005. Small changes in the training data change which
# predictors are selected, so the lasso's choice of predictors is not very
# stable. And this plot only shows how many it keeps; the actual series
# chosen could change even more.

# ---- 2.5 Sparse vs. dense: housing starts (slow) ----
penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

pen_unrate <- penalized_race("UNRATE")   # should match 2.4
pen_houst  <- penalized_race("HOUST")
pen_unrate
pen_houst
saveRDS(bind_rows(pen_unrate, pen_houst), "results/penalized_races.rds")

# 2.5 ANSWER: UNRATE matches 2.4. For housing starts, the lasso (0.0761) is
# about the same as the AR(1) (0.0765), but ridge is much worse (0.102),
# about 33% higher RMSE. Housing starts is a sparse problem: this month's
# value is by far the best predictor and the other 120 add little. Ridge
# can't set parameters to zero, so it shrinks the key coefficient on this
# month's housing starts toward zero along with everything else, and it
# spreads weight over many useless predictors. The lasso and AR(1) can
# instead put nearly all the weight on that one predictor. Unemployment is
# more dense (many series each help a little), which is why ridge did
# better there.

# >>> COMMIT: "Part 2 penalized regression"

# ============================================================
# Part 3 - Trees, Forests, and Boosting: Peak Electricity Demand
# ============================================================

# ---- 3.1 The Data ----
elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,
            Temp = max(Temperature),
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),
         Lag1 = lag(Peak, 1),
         Lag7 = lag(Peak, 7),
         TempLag1 = lag(Temp, 1)) |>
  filter(!is.na(Lag7)) |>
  as_tibble()

# 3.1b
ggplot(elec, aes(Temp, Peak)) +
  geom_point(alpha = 0.5) +
  labs(title = "Daily Peak Electricity Demand vs. Max Temperature, Victoria",
       x = "Daily maximum temperature (C)", y = "Peak demand (GW)") +
  theme_minimal()
# 3.1b ANSWER: The relationship is U-shaped (nonlinear). Peak demand is
# lowest around 20-25C, rises on cold days (below ~15C) because of heating,
# and rises much more steeply on hot days (above ~30C) because of air
# conditioning, reaching over 9 GW above 40C. The hot side is steeper and
# more spread out than the cold side.

# ---- 3.2 Tune boosting on a validation sample ----
features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")
fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)
xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]
saveRDS(xgb_grid, "results/xgb_grid.rds")


# 3.2 ANSWER: The grid tries 12 combinations (3 depths x 2 learning rates x
# 2 numbers of trees). The best is depth = 2, eta = 0.3, rounds = 100, with
# a validation RMSE of 0.315. Shallow trees do better: depth 2 fills the top
# two spots, and depth 6 does worst (0.363-0.369). With only one year of
# training data, deeper trees overfit.

# ---- 3.3 The horse race ----
test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy(elec_fc)
saveRDS(elec_fc, "results/elec_fc.rds")
# 3.3a ANSWER:
#   Model      RMSE   MAE
#   boosting   0.318  0.217
#   quadratic  0.337  0.226
#   forest     0.339  0.226
#   linear     0.489  0.336
#   srw        0.862  0.497
# Ranking: boosting > quadratic regression > random forest > linear > SRW.
# In class, for total daily demand, the quadratic regression won (RMSE 7.90),
# just ahead of boosting (8.07), with the forest (9.67), linear (12.39), and
# SRW (24.52) behind. For peak demand, the top two switch places: boosting
# beats the quadratic regression, and the forest is now almost tied with it.
# The overall pattern is the same: the three models that capture the U-shaped
# temperature effect are close together and far ahead of the linear model
# and the seasonal random walk.

# 3.3b
max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |> filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))
# 3.3b ANSWER: The largest 2012-2013 peak was 8.90 GW. Five days in 2014 went
# above it, during the mid-January heat wave (Jan 14-17) and Jan 28, with
# actual peaks of 9.11-9.35 GW. The forest (7.67-8.08) and boosting
# (8.19-8.68) forecasts all fall below the 8.90 training max and underpredict
# by about 0.5-1.5 GW. The quadratic regression forecasts 9.22-10.9, so it
# can go above anything seen before; it overshoots some days but is much
# closer on average. This is because trees don't extrapolate: a tree's
# forecast is an average of training values, so it can never exceed the
# largest peak in the training sample. The quadratic can extend the
# temperature curve past the data. This matters to a grid operator because
# record peaks are exactly when blackouts happen. A model that always
# underpredicts on the hottest days would leave too little generating
# capacity on standby when it's needed most.

# ---- 3.4 Feature engineering: yesterday's temperature ----
features2 <- c(features, "TempLag1")
elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)
saveRDS(elec_fc2, "results/elec_fc2.rds")
# 3.4 ANSWER: Adding yesterday's temperature helps both models. The quadratic
# regression's RMSE falls from 0.337 to 0.272 (about 19%), and boosting's
# falls from 0.318 to 0.300 (about 6%). The quadratic regression with
# TempLag1 is now the best model overall, beating boosting with the same
# information. A better feature improved forecasts far more than switching
# to a fancier model did: in 3.3, boosting beat the quadratic regression by
# only about 6%, while the new feature cut the regression's RMSE by 19%.
# Building good features based on how the economy (or here, buildings and
# air conditioners) actually works can matter more than the choice of model.

# >>> COMMIT: "Part 3 electricity demand"

# ============================================================
# Part 4 - Forecasting Recessions at Short and Long Horizons
# ============================================================

# ---- 4.1 The Data (set key in Console first!) ----
ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")
rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)

# ---- 4.2 The horse race at horizon h (about a minute each) ----
rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS,
           dunemp = UNRATE - lag(UNRATE, 3),
           rec_h = lead(USREC, h)) |>
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                   probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}

set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")

# ---- 4.3 Brier scores and AUC ----
score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score(rec_fc_3)
score(rec_fc_12)
# 4.3a ANSWER: (tables above in script output)
# At h = 3 the unemployment change works best (Brier 0.0819, AUC 0.884); at
# h = 12 the term spread works best (Brier 0.0843, AUC 0.815). Neither beats
# the benchmark's Brier score at both horizons: the term spread loses at
# h = 3 and the unemployment change loses at h = 12. Rising unemployment
# means a recession is already starting, so it only helps short-run. An
# inverted yield curve signals tight policy that takes about a year to slow
# the economy, so it helps long-run.

# 4.3b ANSWER: The forest is worse than the logit with both predictors at
# both horizons, and worse than the benchmark at h = 12. With only about 10
# recessions in the sample, a flexible model has too few examples to learn
# from and overfits. The logit's simple S-shape needs far less data.

# ---- 4.4 A closer look at the short horizon ----
# 4.4a
rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()
# 4.4a ANSWER: The forecast mostly rises once a recession is already under
# way, or even after it ends (e.g., 1991, 2001, and 2020 spike after the
# shaded months). It gives little warning before recessions begin and stays
# around 0.05-0.20 beforehand. For a policymaker this means the forecast
# confirms a recession rather than predicting one, so by the time it signals,
# it's too late to act preventively. A policymaker would need a longer-lead
# indicator, like the term spread, to get ahead of recessions.

# 4.4b
roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))
# 4.4b ANSWER: The ROC curve bows well above the 45-degree line (AUC 0.88),
# so the forecasts rank recession months well. Calibration is mixed:
#   (0, 0.1]:   avg forecast 0.069 vs actual 0.004 -> too high
#   (0.1, 0.2]: 0.134 vs 0.118 -> about right
#   (0.2, 0.4]: 0.278 vs 0.447 -> too low
#   (0.4, 1]:   0.609 vs 0.417 -> too high
# So the forecasts are not well calibrated. They are too high in the lowest
# and highest groups and too low in the 0.2-0.4 group; only the 0.1-0.2
# group is close.
# 4.4c
rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))
# 4.4c ANSWER: TPR = 0.491: of the months that were actually followed by a
# recession three months later, the rule correctly warned about 49% of
# them, so the manufacturer would miss about half. FPR = 0.058: of the
# months not followed by a recession, the rule gave a false alarm about 6%
# of the time and the manufacturer would cut production for nothing. If a
# missed recession is much more costly than a false alarm, the manufacturer
# should LOWER the threshold. That catches more recessions (higher TPR) at
# the cost of more false alarms (higher FPR), which is worth it when misses
# are expensive.

# >>> COMMIT: "Part 4 recession forecasts"