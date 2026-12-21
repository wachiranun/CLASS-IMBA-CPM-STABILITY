# Publication figures in R/ggplot2, built from stored results (no recomputation).
#
# Version for the re-run with several development samples per size:
# 20 development samples at each size below the full cohort, 1 at the full
# cohort, 200 bootstrap replicates reported per sample.
#
# Reads (all paths relative to the repository root):
#   exports/replicate_long.csv
#       one row per family, pathway, size, subsample_id, replicate
#       columns: oob_auroc, optimism_auroc,
#                tp_005, fp_005, tn_005, fn_005,   (out-of-bag counts, threshold 0.05)
#                tp_010, fp_010, tn_010, fn_010,   (threshold 0.10)
#                tp_015, fp_015, tn_015, fn_015    (threshold 0.15)
#   exports/sample_level.csv
#       one row per family, pathway, size, subsample_id
#       columns: optcorr_auroc, oe_ratio, cal_slope, ici
#   exports/overlap_summary.csv
#       one row per size; columns: size, rho_bar (mean pairwise overlap)
#   exports/stability_individual.parquet   (or .csv)
#       one row per individual of every development sample
#       columns: family, pathway, size, subsample_id, prob_original, mape,
#                cii_005, cii_010, cii_015
#   exports/smd_long.csv
#       columns: family, pathway, size, subsample_id, predictor, smd
#   results_v6/{family}/{pathway}/n{size}/s{id}/probabilities.parquet
#       columns: prob_original, prob_1 ... prob_B (predictions for the
#       individuals of that development sample)
#   results_v6/dev_samples/dev_n{size}_s{id}.parquet        (outcome column day30)
# Writes: figures_R/*.png (300 dpi, 7.2 in wide = one page width)
#
# Summaries across development samples: mean, between-sample SD and 95% CI
# (t distribution, S - 1 df). Where samples share patients (rho_bar > 0) the
# SD is divided by sqrt(1 - rho_bar) and the standard error multiplied by
# sqrt(1 + (S - 1) * rho_bar), as in the statistical analysis plan.
# The full cohort has one sample: its estimate is shown with a 95% Monte Carlo
# interval (estimate +/- 1.96 * SD over replicates / sqrt(B)) and no SD.
#
# Packages: install.packages(c("arrow", "readr", "dplyr", "tidyr",
#                              "ggplot2", "purrr"))
#   conda: conda install -c conda-forge r-arrow r-readr r-dplyr r-tidyr \
#          r-ggplot2 r-purrr
#
# Environment overrides (useful for smoke tests):
#   IMBSTAB_RESULTS (default "results_v6")
#   IMBSTAB_EXPORTS (default "exports")
#   IMBSTAB_FIGURES (default "figures_R")
#   IMBSTAB_N_SAMPLES (default 20)
#   IMBSTAB_N_BOOT (default 200)
#
# Usage: Rscript analysis/make_figures.R [all|discrimination|classification|
#        calibration|stability|mape|cii|smd|supp|supp_calibration|
#        supp_stability|supp_mape|supp_cii|supp_cii_thresholds]
#        (run from the repository root)

suppressPackageStartupMessages({
  library(arrow)
  library(readr)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(purrr)
})

which_fig <- commandArgs(trailingOnly = TRUE)
if (length(which_fig) == 0) which_fig <- "all"
which_fig <- which_fig[1]

results_dir <- Sys.getenv("IMBSTAB_RESULTS", unset = "results_v6")
exports_dir <- Sys.getenv("IMBSTAB_EXPORTS", unset = "exports")
out_dir <- Sys.getenv("IMBSTAB_FIGURES", unset = "figures_R")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# --- Design constants (mirror imbstab/config.py) ---
FAMILIES <- c("lr", "rf", "mlp", "xgb")
FAMILY_LABELS <- c(lr = "Penalized LR", rf = "Random Forest",
                   mlp = "MLP", xgb = "XGBoost")
PATHWAYS <- c("original", "class_weight", "focal", "smotenc", "adasyn",
              "smoteenn", "smotetomek")
PATHWAY_LABELS <- c(original = "Original (no correction)",
                    class_weight = "Class weight", focal = "Focal loss",
                    smotenc = "SMOTENC",
                    adasyn = "ADASYN", smoteenn = "SMOTEENN",
                    smotetomek = "SMOTETomek")
PATHWAY_COLORS <- c(original = "#4C4C4C", class_weight = "#2E7D32",
                    focal = "#7B1FA2",
                    smotenc = "#BBE0EF", adasyn = "#161E54",
                    smoteenn = "#F16D34", smotetomek = "#FF986A")
# One marker shape per pathway, so the trend figures do not rely on colour
# alone (several pathway colours are close in greyscale).
PATHWAY_SHAPES <- c(original = 16, class_weight = 17, focal = 15,
                    smotenc = 18, adasyn = 4, smoteenn = 3, smotetomek = 8)
DATA_LEVEL <- c("smotenc", "adasyn", "smoteenn", "smotetomek")
CONTRAST_PATHWAYS <- c("original", "class_weight", "smotenc", "smoteenn")
# Family-specific extra rows appended after the shared contrast. focal is an
# XGB-only pathway, so it becomes a 5th row in the XGB grids rather than an
# all-"N/A" row in the other three families' figures.
EXTRA_CONTRAST_PATHWAYS <- list(xgb = c("focal"))
contrast_pathways <- function(family) {
  c(CONTRAST_PATHWAYS, EXTRA_CONTRAST_PATHWAYS[[family]])
}
SIZES <- c(500, 1000, 2000, 6000, 12000, 40830)
LANDMARK_SIZES <- c(500, 2000, 12000, 40830)
FULL_SIZE <- 40830
N_SAMPLES <- as.integer(Sys.getenv("IMBSTAB_N_SAMPLES", unset = "20"))
N_BOOT <- as.integer(Sys.getenv("IMBSTAB_N_BOOT", unset = "200"))
THRESHOLDS <- c(0.05, 0.10, 0.15)
MAIN_THRESHOLD <- 0.10
NA_CELLS <- list(c("mlp", "class_weight"),
                 c("lr", "focal"), c("rf", "focal"), c("mlp", "focal"))
N_PREDICTORS <- 8
EVENT_RATE <- 2851 / 40830
PREDICTOR_LABELS <- c(age = "Age", ste = "ST elevation on ECG",
                      htn = "Hypertension", sex = "Sex", hyp = "Hypotension",
                      hrt = "Tachycardia", pmi = "Previous MI",
                      sysbp = "Systolic blood pressure")

# Figure geometry. Every figure is 7.2 in wide (one page width) so that the
# text sizes below are the printed sizes: 9 pt titles and axis titles, 8 pt
# strips, legend and subtitle, 7 pt tick labels and in-panel numbers.
FIG_WIDTH <- 7.2
PANEL_IN <- 1.6           # panel side in the pathway-by-size grids
ANNOT_SIZE <- 7 / .pt
# Individuals drawn per panel in the MAPE and CII grids. The same number in
# every panel, so that point density is comparable between sample sizes.
POINTS_PER_PANEL <- 5000
# Calibration bins holding fewer patients than this are not drawn.
MIN_BIN_N <- 20
# Horizontal offset between pathways in the trend figures (ratio on the log
# sample-size axis), so that intervals of different pathways do not overprint.
DODGE <- 1.045

# Integer event count first: events are whole patients (n=500 -> 35 events
# -> EPP 4.375, matching imbstab/config.py)
epp <- function(n) round(n * EVENT_RATE) / N_PREDICTORS
size_tick <- function(n) sprintf("%d (%.1f)", as.integer(n), epp(n))
size_label <- function(n) {
  paste0("n = ", n, " (EPP ", sprintf("%.1f", epp(n)), ")\n",
         ifelse(n == FULL_SIZE, "1 sample (full cohort)",
                paste0(N_SAMPLES, " samples")))
}
thr_tag <- function(thr) sprintf("%03d", as.integer(round(thr * 100)))
is_na_cell <- function(family, pathway) {
  any(map_lgl(NA_CELLS, ~ .x[1] == family && .x[2] == pathway))
}
sample_ids <- function(size) {
  if (size == FULL_SIZE) 1L else seq_len(N_SAMPLES)
}
prob_file <- function(family, pathway, size, id) {
  file.path(results_dir, family, pathway, paste0("n", size), paste0("s", id),
            "probabilities.parquet")
}
outcome_file <- function(size, id) {
  file.path(results_dir, "dev_samples",
            paste0("dev_n", size, "_s", id, ".parquet"))
}

# Pathway sets for the per-family grids. "main" is the main-text contrast;
# "supp" is every pathway that applies to the family, in design order, with
# N/A pathways dropped as rows rather than drawn empty.
supp_pathways <- function(family) {
  PATHWAYS[!map_lgl(PATHWAYS, ~ is_na_cell(family, .x))]
}
set_pathways <- function(family, set) {
  switch(set, main = contrast_pathways(family), supp = supp_pathways(family))
}
fig_name <- function(kind, family, set) {
  paste0(if (set == "supp") "supp_", kind, "_", family)
}
set_title <- function(set) if (set == "supp") " (all pathways)" else ""

theme_pub <- theme_bw(base_size = 9) +
  theme(panel.grid.minor = element_blank(),
        strip.background = element_rect(fill = "grey95"),
        strip.text = element_text(size = 8),
        axis.title = element_text(size = 9),
        axis.text = element_text(size = 7),
        plot.title = element_text(size = 9),
        plot.subtitle = element_text(size = 8),
        legend.text = element_text(size = 8),
        legend.key = element_blank(),
        legend.margin = margin(0, 0, 0, 0),
        legend.box.spacing = unit(4, "pt"),
        legend.key.height = unit(10, "pt"),
        legend.position = "bottom")

save_fig <- function(plot, name, width, height) {
  ggsave(file.path(out_dir, paste0(name, ".png")), plot,
         width = width, height = height, dpi = 300, bg = "white")
  message("wrote ", name, ".png")
}

need_cols <- function(df, cols, file) {
  absent <- setdiff(cols, names(df))
  if (length(absent) > 0) {
    stop(file, " lacks column(s): ", paste(absent, collapse = ", "),
         call. = FALSE)
  }
  invisible(df)
}

# --- Summaries across development samples -----------------------------------
load_overlap <- function() {
  f <- file.path(exports_dir, "overlap_summary.csv")
  if (!file.exists(f)) {
    warning(f, " not found: intervals are drawn without the overlap ",
            "adjustment", call. = FALSE)
    return(tibble(size = numeric(), rho_bar = numeric()))
  }
  d <- read_csv(f, show_col_types = FALSE)
  need_cols(d, c("size", "rho_bar"), f)
  distinct(select(d, size, rho_bar))
}

# Monte Carlo standard error of a mean over bootstrap replicates
mcse <- function(x) {
  x <- x[!is.na(x)]
  if (length(x) < 2) NA_real_ else sd(x) / sqrt(length(x))
}
ratio <- function(a, b) ifelse(b > 0, a / b, NA_real_)

# Mean, between-sample SD and 95% CI over the development samples of one
# scenario. rho is the mean pairwise overlap of those samples (0 = disjoint).
across_samples <- function(x, rho = 0) {
  x <- x[!is.na(x)]
  s <- length(x)
  if (s < 2) {
    return(tibble(mean = if (s == 1) x else NA_real_, sd = NA_real_,
                  lo = NA_real_, hi = NA_real_, n_samples = s))
  }
  sd_adj <- sd(x) / sqrt(1 - rho)
  se <- sd_adj * sqrt((1 + (s - 1) * rho) / s)
  half <- qt(.975, s - 1) * se
  tibble(mean = mean(x), sd = sd_adj, lo = mean(x) - half,
         hi = mean(x) + half, n_samples = s)
}

# values: family, pathway, size, subsample_id, panel, value, mcse
# -> one row per family, pathway, size, panel with mean, sd, lo, hi.
summarise_samples <- function(values, overlap) {
  values <- values |>
    left_join(overlap, by = "size") |>
    mutate(rho_bar = coalesce(rho_bar, 0))
  multi <- values |>
    filter(size != FULL_SIZE) |>
    group_by(family, pathway, size, panel) |>
    summarise(across_samples(value, first(rho_bar)), .groups = "drop")
  full <- values |>
    filter(size == FULL_SIZE) |>
    group_by(family, pathway, size, panel) |>
    slice_min(subsample_id, n = 1, with_ties = FALSE) |>
    ungroup() |>
    transmute(family, pathway, size, panel, mean = value, sd = NA_real_,
              lo = value - 1.96 * mcse, hi = value + 1.96 * mcse,
              n_samples = 1L)
  bind_rows(multi, full)
}

# The first N_BOOT replicates of every development sample (the full cohort
# stores 500; the first 200 are the reported ones).
load_replicates <- function() {
  f <- file.path(exports_dir, "replicate_long.csv")
  d <- read_csv(f, show_col_types = FALSE)
  need_cols(d, c("family", "pathway", "size", "subsample_id", "replicate"), f)
  d |>
    group_by(family, pathway, size, subsample_id) |>
    filter(min_rank(replicate) <= N_BOOT) |>
    ungroup()
}

load_sample_level <- function() {
  f <- file.path(exports_dir, "sample_level.csv")
  if (!file.exists(f)) return(NULL)
  read_csv(f, show_col_types = FALSE)
}

# --- Trend figures: a measure against development sample size ---------------
plot_trend <- function(values, panel_labels, title, subtitle,
                       bounds = c(-Inf, Inf)) {
  overlap <- load_overlap()
  dodge_x <- function(size, pathway) {
    size * DODGE^(match(pathway, PATHWAYS) - (length(PATHWAYS) + 1) / 2)
  }
  decorate <- function(df) {
    df |>
      mutate(x = dodge_x(size, pathway),
             panel = factor(panel_labels[panel], levels = panel_labels),
             family_f = factor(FAMILY_LABELS[family], levels = FAMILY_LABELS),
             pathway = factor(pathway, levels = PATHWAYS))
  }
  summary <- decorate(summarise_samples(values, overlap)) |>
    mutate(lo = pmax(lo, bounds[1]), hi = pmin(hi, bounds[2]))
  dots <- decorate(filter(values, size != FULL_SIZE))
  present <- PATHWAYS[PATHWAYS %in% as.character(summary$pathway)]
  ggplot() +
    annotate("rect", xmin = FULL_SIZE / 1.35, xmax = FULL_SIZE * 1.35,
             ymin = -Inf, ymax = Inf, fill = "grey92") +
    geom_point(data = dots, aes(x, value, color = pathway),
               alpha = .25, size = .3, shape = 16, show.legend = FALSE) +
    geom_line(data = summary, aes(x, mean, color = pathway, group = pathway),
              linewidth = .35, show.legend = FALSE) +
    geom_linerange(data = summary,
                   aes(x, ymin = lo, ymax = hi, color = pathway),
                   linewidth = .4, na.rm = TRUE, show.legend = FALSE) +
    geom_point(data = summary, aes(x, mean, color = pathway, shape = pathway),
               size = 1.2, stroke = .5) +
    facet_grid(panel ~ family_f, scales = "free_y", switch = "y") +
    scale_x_log10(breaks = SIZES, labels = size_tick(SIZES)) +
    scale_color_manual(values = PATHWAY_COLORS, labels = PATHWAY_LABELS[present],
                       breaks = present, name = NULL) +
    scale_shape_manual(values = PATHWAY_SHAPES, labels = PATHWAY_LABELS[present],
                       breaks = present, name = NULL) +
    guides(color = guide_legend(nrow = 2, override.aes = list(size = 1.8))) +
    labs(x = "Development sample size (events per predictor)", y = NULL,
         title = title, subtitle = subtitle) +
    theme_pub +
    theme(axis.text.x = element_text(angle = 90, vjust = .5, hjust = 1),
          strip.placement = "outside",
          strip.background.y = element_blank(),
          strip.text.y.left = element_text(size = 9))
}

TREND_SUBTITLE <- paste0(
  "Symbols: mean over ", N_SAMPLES, " development samples; bars: 95% CI; ",
  "small dots: individual samples.\nShaded: full cohort (one sample; bar = ",
  "95% Monte Carlo interval over ", N_BOOT, " bootstrap replicates).")

# AUROC: out-of-bag (primary) and optimism-corrected (secondary)
fig_discrimination <- function() {
  reps <- load_replicates()
  need_cols(reps, c("oob_auroc", "optimism_auroc"),
            file.path(exports_dir, "replicate_long.csv"))
  per_sample <- reps |>
    group_by(family, pathway, size, subsample_id) |>
    summarise(oob = mean(oob_auroc, na.rm = TRUE),
              oob_mcse = mcse(oob_auroc),
              optimism_mcse = mcse(optimism_auroc), .groups = "drop")
  values <- per_sample |>
    transmute(family, pathway, size, subsample_id, panel = "oob",
              value = oob, mcse = oob_mcse)
  panel_labels <- c(oob = "Out-of-bag AUROC")
  sample_level <- load_sample_level()
  if (!is.null(sample_level) && "optcorr_auroc" %in% names(sample_level)) {
    corrected <- sample_level |>
      select(family, pathway, size, subsample_id, value = optcorr_auroc) |>
      inner_join(select(per_sample, family, pathway, size, subsample_id,
                        mcse = optimism_mcse),
                 by = c("family", "pathway", "size", "subsample_id")) |>
      mutate(panel = "optcorr")
    values <- bind_rows(values, corrected)
    panel_labels <- c(panel_labels, optcorr = "Optimism-corrected\nAUROC")
  } else {
    message("discrimination: sample_level.csv has no optcorr_auroc; ",
            "drawing out-of-bag AUROC only")
  }
  p <- plot_trend(values, panel_labels,
                  title = "Discrimination by development sample size",
                  subtitle = TREND_SUBTITLE, bounds = c(0, 1))
  save_fig(p, "discrimination_trends", FIG_WIDTH,
           1.9 * length(panel_labels) + 1.9)
}

classification_values <- function(reps) {
  map_dfr(THRESHOLDS, function(thr) {
    tag <- thr_tag(thr)
    cols <- paste0(c("tp_", "fp_", "tn_", "fn_"), tag)
    need_cols(reps, cols, file.path(exports_dir, "replicate_long.csv"))
    reps |>
      transmute(family, pathway, size, subsample_id,
                tp = .data[[cols[1]]], fp = .data[[cols[2]]],
                tn = .data[[cols[3]]], fn = .data[[cols[4]]]) |>
      group_by(family, pathway, size, subsample_id) |>
      summarise(
        sens_mcse = mcse(ratio(tp, tp + fn)),
        spec_mcse = mcse(ratio(tn, tn + fp)),
        ppv_mcse = mcse(ratio(tp, tp + fp)),
        npv_mcse = mcse(ratio(tn, tn + fn)),
        tp = sum(tp), fp = sum(fp), tn = sum(tn), fn = sum(fn),
        .groups = "drop") |>
      mutate(sens_value = ratio(tp, tp + fn), spec_value = ratio(tn, tn + fp),
             ppv_value = ratio(tp, tp + fp), npv_value = ratio(tn, tn + fn),
             threshold = thr) |>
      select(-tp, -fp, -tn, -fn) |>
      pivot_longer(cols = matches("^(sens|spec|ppv|npv)_(value|mcse)$"),
                   names_to = c("panel", ".value"), names_sep = "_")
  })
}

fig_classification <- function() {
  values <- classification_values(load_replicates()) |>
    mutate(value = 100 * value, mcse = 100 * mcse)
  panel_labels <- c(sens = "Sensitivity (%)", spec = "Specificity (%)",
                    ppv = "PPV (%)", npv = "NPV (%)")
  for (thr in THRESHOLDS) {
    p <- plot_trend(
      filter(values, threshold == thr), panel_labels,
      title = sprintf(paste0("Classification performance in out-of-bag ",
                             "patients at risk threshold %.2f"), thr),
      subtitle = TREND_SUBTITLE, bounds = c(0, 100))
    save_fig(p, paste0("classification_trends_t", thr_tag(thr)),
             FIG_WIDTH, 1.6 * length(panel_labels) + 1.9)
  }
}

# --- Per-sample probability loaders -----------------------------------------
load_outcome <- function(size, id) read_parquet(outcome_file(size, id))$day30

boot_columns <- function(col_names) {
  cols <- grep("^prob_\\d+$", col_names, value = TRUE)
  cols <- cols[order(as.integer(sub("prob_", "", cols)))]
  head(cols, N_BOOT)
}

available_ids <- function(family, pathway, size) {
  ids <- sample_ids(size)
  ids[file.exists(prob_file(family, pathway, size, ids))]
}

grid_cells <- function(family, pathways) {
  expand_grid(pathway = pathways, size = LANDMARK_SIZES) |>
    filter(!map_lgl(pathway, ~ is_na_cell(family, .x)))
}

grid_height <- function(pathways) PANEL_IN * length(pathways) + 1.5

missing_prob_cells <- function(family, cells) {
  cells |>
    mutate(found = map2_int(pathway, size,
                            ~ length(available_ids(family, .x, .y))),
           expected = map_int(size, ~ length(sample_ids(.x))))
}
report_missing <- function(status, family, what) {
  none <- filter(status, found == 0)
  part <- filter(status, found > 0, found < expected)
  if (nrow(none) > 0) {
    warning(what, " (", family, "): no results for ",
            paste0(family, "/", none$pathway, "/n", none$size,
                   collapse = ", "), call. = FALSE)
  }
  if (nrow(part) > 0) {
    warning(what, " (", family, "): incomplete cells ",
            paste0(family, "/", part$pathway, "/n", part$size, " (",
                   part$found, " of ", part$expected, " samples)",
                   collapse = ", "), call. = FALSE)
  }
  invisible(none)
}
missing_label <- function(missing, pathways, y = .5) {
  if (nrow(missing) == 0) return(NULL)
  geom_text(data = add_facet_cols(missing, pathways) |> mutate(x = .5, y = y),
            aes(x, y), label = "not available", size = ANNOT_SIZE,
            color = "grey40", inherit.aes = FALSE)
}

facet_pathway_size <- function() {
  facet_grid(pathway_f ~ size_f,
             labeller = labeller(pathway_f = label_wrap_gen(14),
                                 size_f = label_value))
}
add_facet_cols <- function(df, pathways) {
  pathway_levels <- PATHWAY_LABELS[pathways]
  df |>
    mutate(
      pathway_f = factor(PATHWAY_LABELS[pathway], levels = pathway_levels),
      size_f = factor(size_label(size),
                      levels = size_label(LANDMARK_SIZES))
    )
}
unit_scales <- function() {
  list(scale_x_continuous(breaks = c(0, .5, 1), labels = c("0", "0.5", "1")),
       scale_y_continuous(breaks = c(0, .5, 1), labels = c("0", "0.5", "1")))
}
mean_sd_text <- function(m, s, digits) {
  ifelse(is.na(s), sprintf("%.*f", digits, m),
         sprintf("%.*f (%.*f)", digits, m, digits, s))
}

# --- Calibration stability --------------------------------------------------
calibration_bins <- function(pred, outcome, n_bins = 10) {
  bin <- cut(pred, breaks = seq(0, 1, length.out = n_bins + 1),
             include.lowest = TRUE)
  tibble(pred = pred, outcome = outcome, bin = bin) |>
    group_by(bin) |>
    summarise(prob_pred = mean(pred), prob_true = mean(outcome), n = n(),
              .groups = "drop") |>
    drop_na() |>
    filter(n >= MIN_BIN_N)
}

calibration_labels <- function(family, pathways, overlap) {
  sample_level <- load_sample_level()
  wanted <- c("oe_ratio", "cal_slope", "ici")
  if (is.null(sample_level) || !all(wanted %in% names(sample_level))) {
    message("calibration: sample_level.csv lacks oe_ratio, cal_slope ",
            "or ici; panels are drawn without numbers")
    return(NULL)
  }
  sample_level |>
    filter(family == !!family, pathway %in% pathways,
           size %in% LANDMARK_SIZES) |>
    left_join(overlap, by = "size") |>
    mutate(rho_bar = coalesce(rho_bar, 0)) |>
    group_by(pathway, size) |>
    summarise(
      oe = exp(mean(log(oe_ratio))),
      oe_sd = across_samples(oe_ratio, first(rho_bar))$sd,
      slope = mean(cal_slope),
      slope_sd = across_samples(cal_slope, first(rho_bar))$sd,
      ici_m = mean(ici),
      ici_sd = across_samples(ici, first(rho_bar))$sd,
      .groups = "drop") |>
    mutate(label = paste0("O/E ", mean_sd_text(oe, oe_sd, 2),
                          "\nSlope ", mean_sd_text(slope, slope_sd, 2),
                          "\nICI ", mean_sd_text(ici_m, ici_sd, 3))) |>
    add_facet_cols(pathways)
}

fig_calibration <- function(family, set = "main", boots_per_sample = 10) {
  set.seed(1234)
  pathways <- set_pathways(family, set)
  cells <- grid_cells(family, pathways)
  status <- missing_prob_cells(family, cells)
  missing <- report_missing(status, family, "calibration")
  curves <- pmap_dfr(cells, function(pathway, size) {
    map_dfr(available_ids(family, pathway, size), function(id) {
      probs <- read_parquet(prob_file(family, pathway, size, id))
      y <- load_outcome(size, id)
      cols <- boot_columns(names(probs))
      if (size != FULL_SIZE) {
        cols <- sample(cols, min(boots_per_sample, length(cols)))
      }
      boots <- map_dfr(cols, function(col) {
        calibration_bins(probs[[col]], y) |> mutate(curve = col)
      })
      orig <- calibration_bins(probs$prob_original, y) |>
        mutate(curve = "original")
      bind_rows(boots, orig) |>
        mutate(pathway = pathway, size = size,
               curve_id = paste(id, curve))
    })
  })
  if (nrow(curves) == 0) {
    message("calibration (", family, "): no completed cells"); return()
  }
  curves <- add_facet_cols(curves, pathways) |>
    mutate(lw = ifelse(size == FULL_SIZE, .8, .4))
  labels <- calibration_labels(family, pathways, load_overlap())
  p <- ggplot() +
    geom_line(data = filter(curves, curve != "original"),
              aes(prob_pred, prob_true, group = curve_id, color = pathway),
              alpha = .15, linewidth = .25) +
    geom_line(data = filter(curves, curve == "original"),
              aes(prob_pred, prob_true, group = curve_id, color = pathway,
                  linewidth = lw), alpha = .85) +
    geom_abline(linetype = "dashed", color = "#D76C82", linewidth = .5) +
    missing_label(missing, pathways) +
    scale_color_manual(values = PATHWAY_COLORS, guide = "none") +
    scale_linewidth_identity() +
    unit_scales() +
    facet_pathway_size() +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    labs(x = "Predicted probability", y = "Actual probability",
         title = paste0("Calibration stability - ", FAMILY_LABELS[family],
                        set_title(set)),
         subtitle = paste0(
           "Bold: developed model of each development sample; light: ",
           "bootstrap models (", boots_per_sample, " per sample; all ",
           N_BOOT, " in the full cohort).\nNumbers: out-of-bag O/E ratio, ",
           "calibration slope and ICI, mean (between-sample SD).")) +
    theme_pub
  if (!is.null(labels)) {
    p <- p + geom_text(data = labels, aes(x = .03, y = .97, label = label),
                       hjust = 0, vjust = 1, size = ANNOT_SIZE,
                       lineheight = .95, inherit.aes = FALSE)
  }
  save_fig(p, fig_name("calibration", family, set), FIG_WIDTH,
           grid_height(pathways))
}

# --- Prediction stability ---------------------------------------------------
smooth_limits <- function(limits, span = .3) {
  if (n_distinct(round(limits$prob_original, 6)) < 10) return(tibble())
  ends <- quantile(limits$prob_original, c(.005, .995), names = FALSE)
  grid <- tibble(prob_original = seq(ends[1], ends[2], length.out = 100))
  smooth <- function(y) {
    fit <- tryCatch(
      suppressWarnings(loess(y ~ prob_original,
                             data = tibble(y = y, prob_original =
                                             limits$prob_original),
                             span = span, degree = 1)),
      error = function(e) NULL)
    if (is.null(fit)) return(rep(NA_real_, nrow(grid)))
    pmin(pmax(predict(fit, grid), 0), 1)
  }
  tibble(prob_original = grid$prob_original,
         lower = smooth(limits$lower), upper = smooth(limits$upper))
}

fig_stability <- function(family, set = "main", per_sample = 25,
                          band_per_sample = 250) {
  set.seed(1234)
  pathways <- set_pathways(family, set)
  cells <- grid_cells(family, pathways)
  status <- missing_prob_cells(family, cells)
  missing <- report_missing(status, family, "stability")
  parts <- pmap(cells, function(pathway, size) {
    ids <- available_ids(family, pathway, size)
    if (length(ids) == 0) return(NULL)
    k <- if (size == FULL_SIZE) N_SAMPLES else 1
    per_id <- map(ids, function(id) {
      probs <- read_parquet(prob_file(family, pathway, size, id))
      cols <- boot_columns(names(probs))
      rows <- sample(nrow(probs), min(nrow(probs), band_per_sample * k))
      mat <- as.matrix(probs[rows, cols])
      p0 <- probs$prob_original[rows]
      q <- apply(mat, 1, quantile, probs = c(.025, .975), names = FALSE)
      keep <- seq_len(min(length(rows), per_sample * k))
      list(
        limits = tibble(prob_original = p0, lower = q[1, ], upper = q[2, ]),
        scatter = tibble(prob_original = rep(p0[keep], times = length(cols)),
                         prob_boot = as.vector(mat[keep, , drop = FALSE])))
    })
    list(
      scatter = map_dfr(per_id, "scatter") |>
        mutate(pathway = pathway, size = size),
      band = smooth_limits(map_dfr(per_id, "limits")) |>
        mutate(pathway = pathway, size = size))
  })
  scatter <- map_dfr(parts, "scatter")
  bands <- map_dfr(parts, "band")
  if (nrow(scatter) == 0) {
    message("stability (", family, "): no completed cells"); return()
  }
  scatter <- add_facet_cols(scatter, pathways)
  bands <- add_facet_cols(bands, pathways)
  p <- ggplot() +
    geom_point(data = scatter, aes(prob_original, prob_boot, color = pathway),
               alpha = .04, size = .3, shape = 16) +
    geom_line(data = bands, aes(prob_original, lower), linetype = "dashed",
              linewidth = .35, na.rm = TRUE) +
    geom_line(data = bands, aes(prob_original, upper), linetype = "dashed",
              linewidth = .35, na.rm = TRUE) +
    geom_abline(linewidth = .3, color = "grey30") +
    missing_label(missing, pathways) +
    scale_color_manual(values = PATHWAY_COLORS, guide = "none") +
    unit_scales() +
    facet_pathway_size() +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    labs(x = "Estimated risk from developed model",
         y = "Estimated risk from bootstrap models",
         title = paste0("Prediction stability - ", FAMILY_LABELS[family],
                        set_title(set)),
         subtitle = paste0(
           "Points: ", per_sample * N_SAMPLES, " individuals per panel (",
           per_sample, " from each development sample) with their ", N_BOOT,
           " bootstrap predictions.\nDashed: smoothed 2.5th and 97.5th ",
           "percentiles of an individual's bootstrap predictions.")) +
    theme_pub
  save_fig(p, fig_name("stability", family, set), FIG_WIDTH,
           grid_height(pathways))
}

# --- MAPE and CII over individuals ------------------------------------------
individual_cache <- new.env()
load_individual <- function(family) {
  if (!is.null(individual_cache[[family]])) return(individual_cache[[family]])
  f_parquet <- file.path(exports_dir, "stability_individual.parquet")
  f_csv <- file.path(exports_dir, "stability_individual.csv")
  data <- if (file.exists(f_parquet)) {
    open_dataset(f_parquet) |>
      filter(family == !!family, size %in% LANDMARK_SIZES) |>
      collect()
  } else {
    read_csv(f_csv, show_col_types = FALSE) |>
      filter(family == !!family, size %in% LANDMARK_SIZES)
  }
  need_cols(data, c("pathway", "size", "subsample_id", "prob_original"),
            file.path(exports_dir, "stability_individual"))
  individual_cache[[family]] <- data
  data
}
thin_individuals <- function(data) {
  data |>
    mutate(quota = ifelse(size == FULL_SIZE, POINTS_PER_PANEL,
                          POINTS_PER_PANEL / N_SAMPLES)) |>
    group_by(pathway, size, subsample_id) |>
    filter(rank(runif(n()), ties.method = "first") <= quota) |>
    ungroup() |>
    select(-quota)
}
missing_individual_cells <- function(family, pathways, data) {
  anti_join(grid_cells(family, pathways), distinct(data, pathway, size),
            by = c("pathway", "size"))
}
report_missing_individual <- function(missing, family, what) {
  if (nrow(missing) > 0) {
    warning(what, " (", family, "): no results for ",
            paste0(family, "/", missing$pathway, "/n", missing$size,
                   collapse = ", "), call. = FALSE)
  }
}
individual_summary <- function(data, value, overlap) {
  data |>
    group_by(pathway, size, subsample_id) |>
    summarise(v = mean(.data[[value]]), .groups = "drop") |>
    left_join(overlap, by = "size") |>
    mutate(rho_bar = coalesce(rho_bar, 0)) |>
    group_by(pathway, size) |>
    summarise(across_samples(v, first(rho_bar)), .groups = "drop")
}

fig_mape <- function(family, set = "main") {
  set.seed(1234)
  pathways <- set_pathways(family, set)
  data <- load_individual(family) |> filter(pathway %in% pathways)
  if (nrow(data) == 0) {
    message("mape (", family, "): no data"); return()
  }
  need_cols(data, "mape", file.path(exports_dir, "stability_individual"))
  missing <- missing_individual_cells(family, pathways, data)
  report_missing_individual(missing, family, "mape")
  labels <- individual_summary(data, "mape", load_overlap()) |>
    mutate(label = paste0("mean ", mean_sd_text(mean, sd, 4))) |>
    add_facet_cols(pathways)
  shown <- add_facet_cols(thin_individuals(data), pathways)
  p <- ggplot(shown, aes(prob_original, mape, color = pathway)) +
    geom_point(alpha = .2, size = .3, shape = 16) +
    geom_text(data = labels, aes(x = .03, y = .485, label = label),
              hjust = 0, vjust = 1, size = ANNOT_SIZE, inherit.aes = FALSE) +
    missing_label(missing, pathways, y = .25) +
    scale_color_manual(values = PATHWAY_COLORS, guide = "none") +
    scale_x_continuous(breaks = c(0, .5, 1), labels = c("0", "0.5", "1")) +
    facet_pathway_size() +
    coord_cartesian(xlim = c(0, 1), ylim = c(0, .5)) +
    labs(x = "Estimated risk from developed model",
         y = "Mean absolute prediction error (MAPE)",
         title = paste0("MAPE over individuals - ", FAMILY_LABELS[family],
                        set_title(set)),
         subtitle = paste0(
           "Points: ", POINTS_PER_PANEL, " individuals per panel, drawn ",
           "equally from the development samples.\nNumbers: mean MAPE of a ",
           "development sample, mean (between-sample SD).")) +
    theme_pub
  save_fig(p, fig_name("mape", family, set), FIG_WIDTH, grid_height(pathways))
}

fig_cii <- function(family, set = "main", threshold = MAIN_THRESHOLD) {
  set.seed(1234)
  pathways <- set_pathways(family, set)
  cii_col <- paste0("cii_", thr_tag(threshold))
  data <- load_individual(family) |> filter(pathway %in% pathways)
  if (nrow(data) == 0) {
    message("cii (", family, "): no data"); return()
  }
  need_cols(data, cii_col, file.path(exports_dir, "stability_individual"))
  data <- data |>
    mutate(cii = .data[[cii_col]],
           high = as.numeric(prob_original >= threshold))
  missing <- missing_individual_cells(family, pathways, data)
  report_missing_individual(missing, family, "cii")
  overlap <- load_overlap()
  labels <- individual_summary(data, "cii", overlap) |>
    inner_join(individual_summary(data, "high", overlap) |>
                 select(pathway, size, high = mean),
               by = c("pathway", "size")) |>
    mutate(label = paste0("CII ", mean_sd_text(mean, sd, 3),
                          sprintf("\nat or above %.2f: %.0f%%", threshold,
                                  100 * high))) |>
    add_facet_cols(pathways)
  shown <- add_facet_cols(thin_individuals(data), pathways)
  p <- ggplot(shown, aes(prob_original, cii, color = pathway)) +
    geom_point(alpha = .25, size = .3, shape = 16) +
    geom_vline(xintercept = threshold, color = "#C2185B",
               linetype = "dotted", linewidth = .4) +
    geom_text(data = labels, aes(x = .97, y = .97, label = label),
              hjust = 1, vjust = 1, size = ANNOT_SIZE, lineheight = .95,
              inherit.aes = FALSE) +
    missing_label(missing, pathways) +
    scale_color_manual(values = PATHWAY_COLORS, guide = "none") +
    unit_scales() +
    facet_pathway_size() +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    labs(x = "Estimated risk from developed model",
         y = "Classification instability index (CII)",
         title = sprintf("Classification instability (threshold %.2f) - %s%s",
                         threshold, FAMILY_LABELS[family], set_title(set)),
         subtitle = paste0(
           "Points: ", POINTS_PER_PANEL, " individuals per panel, drawn ",
           "equally from the development samples; dotted line: threshold.\n",
           "Numbers: mean CII of a development sample, mean (between-sample ",
           "SD), and the percentage of individuals\nwhose risk from the ",
           "developed model is at or above the threshold.")
    ) +
    theme_pub
  name <- if (threshold == MAIN_THRESHOLD) {
    fig_name("cii", family, set)
  } else {
    paste0(if (set == "supp") "supp_", "cii_t", thr_tag(threshold), "_",
           family)
  }
  save_fig(p, name, FIG_WIDTH, grid_height(pathways))
}

# --- SMD comparisons --------------------------------------------------------
fig_smd <- function(reference_family = "lr") {
  f <- file.path(exports_dir, "smd_long.csv")
  data <- read_csv(f, show_col_types = FALSE) |>
    filter(family == reference_family)
  if (nrow(data) == 0) {
    message("smd: no data for reference family"); return()
  }
  if (!"subsample_id" %in% names(data)) data$subsample_id <- 1L
  values <- data |>
    group_by(family, pathway, size, subsample_id, panel = predictor) |>
    summarise(value = mean(smd), mcse = mcse(smd), .groups = "drop")
  summary <- summarise_samples(values, load_overlap()) |>
    mutate(
      Predictor = factor(PREDICTOR_LABELS[panel],
                         levels = rev(PREDICTOR_LABELS)),
      Method = factor(PATHWAY_LABELS[pathway],
                      levels = PATHWAY_LABELS[DATA_LEVEL]),
      size_f = factor(size_label(size), levels = size_label(SIZES))
    )
  p <- ggplot(summary, aes(mean, Predictor, color = Method, shape = Method)) +
    geom_vline(xintercept = .1, color = "grey60", linetype = "dashed",
               linewidth = .4) +
    geom_vline(xintercept = .2, color = "#C2185B", linetype = "dotted",
               linewidth = .4) +
    geom_linerange(aes(xmin = lo, xmax = hi),
                   position = position_dodge(width = .6), linewidth = .4,
                   na.rm = TRUE, show.legend = FALSE) +
    geom_point(position = position_dodge(width = .6), size = 1.1) +
    facet_wrap(~ size_f, ncol = 3) +
    scale_color_manual(values = unname(PATHWAY_COLORS[DATA_LEVEL]),
                       name = NULL) +
    scale_shape_manual(values = unname(PATHWAY_SHAPES[DATA_LEVEL]),
                       name = NULL) +
    labs(x = "Standardized mean difference (SMD) vs source sample", y = NULL,
         title = "Predictor balance after rebalancing",
         subtitle = paste0(
           "Mean over ", N_SAMPLES, " development samples with 95% CI; ",
           "full cohort: one sample with 95% Monte Carlo interval.")) +
    theme_pub
  save_fig(p, "smd_comparisons", FIG_WIDTH, 5.6)
}

# --- Prior-probability correction supplementary figures (§8.7) --------------
# Reads exports/sample_level_pc.csv, exports/replicate_pc_long.csv,
# exports/stability_individual_pc.parquet, and exports/pc_shifts.parquet
# (built offline by scripts/make_exports_pc.py from results_v6/).
# Shows ONLY the four data-level resampling pathways (SMOTENC, ADASYN,
# SMOTEENN, SMOTETomek); Original, Class weight, and Focal loss are excluded.
PC_PATHWAYS <- DATA_LEVEL
pc_pathways <- function(family) {
  PC_PATHWAYS[!map_lgl(PC_PATHWAYS, ~ is_na_cell(family, .x))]
}

apply_logit_shift <- function(p, shift, eps = 1e-6) {
  if (length(shift) == 0 || is.na(shift) || shift == 0) return(p)
  p_clip <- pmin(pmax(p, eps), 1 - eps)
  plogis(qlogis(p_clip) - shift)
}

load_pc_shifts <- function(family) {
  f <- file.path(exports_dir, "pc_shifts.parquet")
  if (!file.exists(f)) {
    stop(f, " not found: run `python scripts/make_exports_pc.py` first.",
         call. = FALSE)
  }
  d <- open_dataset(f) |>
    filter(family == !!family) |>
    collect()
  setNames(d$shift, paste(d$pathway, d$size, d$subsample_id, d$replicate,
                          sep = "_"))
}

load_sample_level_pc <- function() {
  f <- file.path(exports_dir, "sample_level_pc.csv")
  if (!file.exists(f)) return(NULL)
  read_csv(f, show_col_types = FALSE)
}

load_replicates_pc <- function() {
  f <- file.path(exports_dir, "replicate_pc_long.csv")
  d <- read_csv(f, show_col_types = FALSE)
  need_cols(d, c("family", "pathway", "size", "subsample_id", "replicate"), f)
  d |>
    group_by(family, pathway, size, subsample_id) |>
    filter(min_rank(replicate) <= N_BOOT) |>
    ungroup()
}

# Log-scale summary across samples for O/E ratio (geometric mean & 95% CI)
across_samples_log <- function(x, rho = 0) {
  x <- x[!is.na(x) & x > 0]
  s <- length(x)
  if (s < 2) {
    return(tibble(mean = if (s == 1) x else NA_real_, sd = NA_real_,
                  lo = NA_real_, hi = NA_real_, n_samples = s))
  }
  lx <- log(x)
  sd_adj <- sd(lx) / sqrt(1 - rho)
  se <- sd_adj * sqrt((1 + (s - 1) * rho) / s)
  half <- qt(.975, s - 1) * se
  tibble(mean = exp(mean(lx)), sd = sd_adj,
         lo = exp(mean(lx) - half), hi = exp(mean(lx) + half), n_samples = s)
}

PC_TREND_SUBTITLE <- paste0(
  "Four data-level resampling pathways after prior-probability correction ",
  "(Original, Class weight, Focal loss excluded).\nSymbols: mean over ",
  N_SAMPLES, " development samples; bars: 95% CI; shaded: full cohort (95% MCI).")

fig_pc_calibration_trends <- function() {
  sl <- load_sample_level_pc()
  if (is.null(sl)) {
    message("supp_pc_calibration_trends: sample_level_pc.csv not found"); return()
  }
  overlap <- load_overlap()
  panel_labels <- c(oe_ratio = "O/E ratio", cal_slope = "Calibration slope",
                    ici = "ICI")
  long <- sl |>
    filter(pathway %in% PC_PATHWAYS) |>
    select(family, pathway, size, subsample_id, oe_ratio, cal_slope, ici) |>
    pivot_longer(cols = c(oe_ratio, cal_slope, ici),
                 names_to = "panel", values_to = "value") |>
    left_join(overlap, by = "size") |>
    mutate(rho_bar = coalesce(rho_bar, 0))

  multi_lin <- long |>
    filter(size != FULL_SIZE, panel != "oe_ratio") |>
    group_by(family, pathway, size, panel) |>
    summarise(across_samples(value, first(rho_bar)), .groups = "drop")
  multi_oe <- long |>
    filter(size != FULL_SIZE, panel == "oe_ratio") |>
    group_by(family, pathway, size, panel) |>
    summarise(across_samples_log(value, first(rho_bar)), .groups = "drop")
  full <- long |>
    filter(size == FULL_SIZE) |>
    group_by(family, pathway, size, panel) |>
    slice_min(subsample_id, n = 1, with_ties = FALSE) |>
    ungroup() |>
    transmute(family, pathway, size, panel, mean = value, sd = NA_real_,
              lo = NA_real_, hi = NA_real_, n_samples = 1L)

  dodge_x <- function(size, pathway) {
    size * DODGE^(match(pathway, PATHWAYS) - (length(PATHWAYS) + 1) / 2)
  }
  decorate <- function(df) {
    df |>
      mutate(x = dodge_x(size, pathway),
             panel = factor(panel_labels[panel], levels = panel_labels),
             family_f = factor(FAMILY_LABELS[family], levels = FAMILY_LABELS),
             pathway = factor(pathway, levels = PATHWAYS))
  }
  summary <- decorate(bind_rows(multi_lin, multi_oe, full)) |>
    mutate(lo = ifelse(panel == "ICI", pmax(lo, 0), lo))
  dots <- decorate(filter(long, size != FULL_SIZE))
  ref_lines <- tibble(
    panel = factor(panel_labels[c("oe_ratio", "cal_slope", "ici")],
                   levels = panel_labels),
    yintercept = c(1, 1, 0)
  )
  present <- PC_PATHWAYS[PC_PATHWAYS %in% as.character(summary$pathway)]
  p <- ggplot() +
    annotate("rect", xmin = FULL_SIZE / 1.35, xmax = FULL_SIZE * 1.35,
             ymin = -Inf, ymax = Inf, fill = "grey92") +
    geom_hline(data = ref_lines, aes(yintercept = yintercept),
               linetype = "dashed", color = "#D76C82", linewidth = .4) +
    geom_point(data = dots, aes(x, value, color = pathway),
               alpha = .25, size = .3, shape = 16, show.legend = FALSE) +
    geom_line(data = summary, aes(x, mean, color = pathway, group = pathway),
              linewidth = .35, show.legend = FALSE) +
    geom_linerange(data = summary,
                   aes(x, ymin = lo, ymax = hi, color = pathway),
                   linewidth = .4, na.rm = TRUE, show.legend = FALSE) +
    geom_point(data = summary, aes(x, mean, color = pathway, shape = pathway),
               size = 1.2, stroke = .5) +
    facet_grid(panel ~ family_f, scales = "free_y", switch = "y") +
    scale_x_log10(breaks = SIZES, labels = size_tick(SIZES)) +
    scale_color_manual(values = PATHWAY_COLORS, labels = PATHWAY_LABELS[present],
                       breaks = present, name = NULL) +
    scale_shape_manual(values = PATHWAY_SHAPES, labels = PATHWAY_LABELS[present],
                       breaks = present, name = NULL) +
    guides(color = guide_legend(nrow = 2, override.aes = list(size = 1.8))) +
    labs(x = "Development sample size (events per predictor)", y = NULL,
         title = "Out-of-bag calibration after prior-probability correction",
         subtitle = PC_TREND_SUBTITLE) +
    theme_pub +
    theme(axis.text.x = element_text(angle = 90, vjust = .5, hjust = 1),
          strip.placement = "outside",
          strip.background.y = element_blank(),
          strip.text.y.left = element_text(size = 9))
  save_fig(p, "supp_pc_calibration_trends", FIG_WIDTH, 1.8 * 3 + 1.9)
}

fig_pc_classification <- function() {
  f <- file.path(exports_dir, "replicate_pc_long.csv")
  if (!file.exists(f)) {
    message("supp_pc_classification: replicate_pc_long.csv not found"); return()
  }
  values <- classification_values(load_replicates_pc()) |>
    filter(pathway %in% PC_PATHWAYS) |>
    mutate(value = 100 * value, mcse = 100 * mcse)
  panel_labels <- c(sens = "Sensitivity (%)", spec = "Specificity (%)",
                    ppv = "PPV (%)", npv = "NPV (%)")
  for (thr in THRESHOLDS) {
    p <- plot_trend(
      filter(values, threshold == thr), panel_labels,
      title = sprintf(
        "Out-of-bag classification after prior-probability correction (threshold %.2f)",
        thr),
      subtitle = paste0(
        "Landmark sizes; four data-level resampling pathways after prior-probability ",
        "correction (Original, Class weight, Focal excluded).\nSymbols: mean over ",
        N_SAMPLES, " development samples; bars: 95% CI; shaded: full cohort (95% MCI)."),
      bounds = c(0, 100)) +
      scale_x_log10(breaks = LANDMARK_SIZES, labels = size_tick(LANDMARK_SIZES))
    save_fig(p, paste0("supp_pc_classification_trends_t", thr_tag(thr)),
             FIG_WIDTH, 1.6 * length(panel_labels) + 1.9)
  }
}

calibration_pc_labels <- function(family, pathways, overlap) {
  sl <- load_sample_level_pc()
  wanted <- c("oe_ratio", "cal_slope", "ici")
  if (is.null(sl) || !all(wanted %in% names(sl))) return(NULL)
  sl |>
    filter(family == !!family, pathway %in% pathways,
           size %in% LANDMARK_SIZES) |>
    left_join(overlap, by = "size") |>
    mutate(rho_bar = coalesce(rho_bar, 0)) |>
    group_by(pathway, size) |>
    summarise(
      oe = exp(mean(log(oe_ratio))),
      oe_sd = across_samples(oe_ratio, first(rho_bar))$sd,
      slope = mean(cal_slope),
      slope_sd = across_samples(cal_slope, first(rho_bar))$sd,
      ici_m = mean(ici),
      ici_sd = across_samples(ici, first(rho_bar))$sd,
      .groups = "drop") |>
    mutate(label = paste0("O/E ", mean_sd_text(oe, oe_sd, 2),
                          "\nSlope ", mean_sd_text(slope, slope_sd, 2),
                          "\nICI ", mean_sd_text(ici_m, ici_sd, 3))) |>
    add_facet_cols(pathways)
}

fig_pc_calibration <- function(family, boots_per_sample = 10) {
  set.seed(1234)
  pathways <- pc_pathways(family)
  cells <- grid_cells(family, pathways)
  status <- missing_prob_cells(family, cells)
  missing <- report_missing(status, family, "supp_pc_calibration")
  shifts <- load_pc_shifts(family)
  curves <- pmap_dfr(cells, function(pathway, size) {
    map_dfr(available_ids(family, pathway, size), function(id) {
      probs <- read_parquet(prob_file(family, pathway, size, id))
      y <- load_outcome(size, id)
      cols <- boot_columns(names(probs))
      if (size != FULL_SIZE) {
        cols <- sample(cols, min(boots_per_sample, length(cols)))
      }
      boots <- map_dfr(cols, function(col) {
        rep_id <- as.integer(sub("prob_", "", col))
        sh <- unname(shifts[paste(pathway, size, id, rep_id, sep = "_")])
        p_pc <- apply_logit_shift(probs[[col]], sh)
        calibration_bins(p_pc, y) |> mutate(curve = col)
      })
      sh0 <- unname(shifts[paste(pathway, size, id, 0L, sep = "_")])
      p0_pc <- apply_logit_shift(probs$prob_original, sh0)
      orig <- calibration_bins(p0_pc, y) |> mutate(curve = "original")
      bind_rows(boots, orig) |>
        mutate(pathway = pathway, size = size, curve_id = paste(id, curve))
    })
  })
  if (nrow(curves) == 0) {
    message("supp_pc_calibration (", family, "): no completed cells"); return()
  }
  curves <- add_facet_cols(curves, pathways) |>
    mutate(lw = ifelse(size == FULL_SIZE, .8, .4))
  labels <- calibration_pc_labels(family, pathways, load_overlap())
  p <- ggplot() +
    geom_line(data = filter(curves, curve != "original"),
              aes(prob_pred, prob_true, group = curve_id, color = pathway),
              alpha = .15, linewidth = .25) +
    geom_line(data = filter(curves, curve == "original"),
              aes(prob_pred, prob_true, group = curve_id, color = pathway,
                  linewidth = lw), alpha = .85) +
    geom_abline(linetype = "dashed", color = "#D76C82", linewidth = .5) +
    missing_label(missing, pathways) +
    scale_color_manual(values = PATHWAY_COLORS, guide = "none") +
    scale_linewidth_identity() +
    unit_scales() +
    facet_pathway_size() +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    labs(x = "Prior-corrected predicted probability", y = "Actual probability",
         title = paste0("Calibration stability after prior-probability correction - ",
                        FAMILY_LABELS[family]),
         subtitle = paste0(
           "Four data-level pathways after prior correction (Original, Class weight, ",
           "Focal excluded). Bold: developed models; light: bootstrap models.\n",
           "Numbers: prior-corrected out-of-bag O/E ratio, calibration slope and ICI, ",
           "mean (between-sample SD).")) +
    theme_pub
  if (!is.null(labels)) {
    p <- p + geom_text(data = labels, aes(x = .03, y = .97, label = label),
                       hjust = 0, vjust = 1, size = ANNOT_SIZE,
                       lineheight = .95, inherit.aes = FALSE)
  }
  save_fig(p, paste0("supp_pc_calibration_", family), FIG_WIDTH,
           grid_height(pathways))
}

fig_pc_stability <- function(family, per_sample = 25, band_per_sample = 250) {
  set.seed(1234)
  pathways <- pc_pathways(family)
  cells <- grid_cells(family, pathways)
  status <- missing_prob_cells(family, cells)
  missing <- report_missing(status, family, "supp_pc_stability")
  shifts <- load_pc_shifts(family)
  parts <- pmap(cells, function(pathway, size) {
    ids <- available_ids(family, pathway, size)
    if (length(ids) == 0) return(NULL)
    k <- if (size == FULL_SIZE) N_SAMPLES else 1
    per_id <- map(ids, function(id) {
      probs <- read_parquet(prob_file(family, pathway, size, id))
      cols <- boot_columns(names(probs))
      rows <- sample(nrow(probs), min(nrow(probs), band_per_sample * k))
      sh0 <- unname(shifts[paste(pathway, size, id, 0L, sep = "_")])
      p0 <- apply_logit_shift(probs$prob_original[rows], sh0)
      mat <- as.matrix(probs[rows, cols])
      for (j in seq_along(cols)) {
        rep_id <- as.integer(sub("prob_", "", cols[j]))
        sh <- unname(shifts[paste(pathway, size, id, rep_id, sep = "_")])
        mat[, j] <- apply_logit_shift(mat[, j], sh)
      }
      q <- apply(mat, 1, quantile, probs = c(.025, .975), names = FALSE)
      keep <- seq_len(min(length(rows), per_sample * k))
      list(
        limits = tibble(prob_original = p0, lower = q[1, ], upper = q[2, ]),
        scatter = tibble(prob_original = rep(p0[keep], times = length(cols)),
                         prob_boot = as.vector(mat[keep, , drop = FALSE])))
    })
    list(
      scatter = map_dfr(per_id, "scatter") |>
        mutate(pathway = pathway, size = size),
      band = smooth_limits(map_dfr(per_id, "limits")) |>
        mutate(pathway = pathway, size = size))
  })
  scatter <- map_dfr(parts, "scatter")
  bands <- map_dfr(parts, "band")
  if (nrow(scatter) == 0) {
    message("supp_pc_stability (", family, "): no completed cells"); return()
  }
  scatter <- add_facet_cols(scatter, pathways)
  bands <- add_facet_cols(bands, pathways)
  p <- ggplot() +
    geom_point(data = scatter, aes(prob_original, prob_boot, color = pathway),
               alpha = .04, size = .3, shape = 16) +
    geom_line(data = bands, aes(prob_original, lower), linetype = "dashed",
              linewidth = .35, na.rm = TRUE) +
    geom_line(data = bands, aes(prob_original, upper), linetype = "dashed",
              linewidth = .35, na.rm = TRUE) +
    geom_abline(linewidth = .3, color = "grey30") +
    missing_label(missing, pathways) +
    scale_color_manual(values = PATHWAY_COLORS, guide = "none") +
    unit_scales() +
    facet_pathway_size() +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    labs(x = "Prior-corrected risk from developed model",
         y = "Prior-corrected risk from bootstrap models",
         title = paste0("Prediction stability after prior-probability correction - ",
                        FAMILY_LABELS[family]),
         subtitle = paste0(
           "Four data-level pathways after prior correction. Points: ",
           per_sample * N_SAMPLES, " individuals per panel with their ", N_BOOT,
           " bootstrap predictions.\nDashed: smoothed 2.5th and 97.5th ",
           "percentiles of an individual's prior-corrected bootstrap predictions.")) +
    theme_pub
  save_fig(p, paste0("supp_pc_stability_", family), FIG_WIDTH,
           grid_height(pathways))
}

individual_pc_cache <- new.env()
load_individual_pc <- function(family) {
  if (!is.null(individual_pc_cache[[family]])) return(individual_pc_cache[[family]])
  f_parquet <- file.path(exports_dir, "stability_individual_pc.parquet")
  if (!file.exists(f_parquet)) {
    stop(f_parquet, " not found: run `python scripts/make_exports_pc.py` first.",
         call. = FALSE)
  }
  data <- open_dataset(f_parquet) |>
    filter(family == !!family, size %in% LANDMARK_SIZES) |>
    collect()
  need_cols(data, c("pathway", "size", "subsample_id", "prob_original"),
            f_parquet)
  individual_pc_cache[[family]] <- data
  data
}

fig_pc_mape <- function(family) {
  set.seed(1234)
  pathways <- pc_pathways(family)
  data <- load_individual_pc(family) |> filter(pathway %in% pathways)
  if (nrow(data) == 0) {
    message("supp_pc_mape (", family, "): no data"); return()
  }
  need_cols(data, "mape", "stability_individual_pc.parquet")
  missing <- missing_individual_cells(family, pathways, data)
  report_missing_individual(missing, family, "supp_pc_mape")
  labels <- individual_summary(data, "mape", load_overlap()) |>
    mutate(label = paste0("mean ", mean_sd_text(mean, sd, 4))) |>
    add_facet_cols(pathways)
  shown <- add_facet_cols(thin_individuals(data), pathways)
  p <- ggplot(shown, aes(prob_original, mape, color = pathway)) +
    geom_point(alpha = .2, size = .3, shape = 16) +
    geom_text(data = labels, aes(x = .03, y = .485, label = label),
              hjust = 0, vjust = 1, size = ANNOT_SIZE, inherit.aes = FALSE) +
    missing_label(missing, pathways, y = .25) +
    scale_color_manual(values = PATHWAY_COLORS, guide = "none") +
    scale_x_continuous(breaks = c(0, .5, 1), labels = c("0", "0.5", "1")) +
    facet_pathway_size() +
    coord_cartesian(xlim = c(0, 1), ylim = c(0, .5)) +
    labs(x = "Prior-corrected risk from developed model",
         y = "Mean absolute prediction error (MAPE)",
         title = paste0("MAPE after prior-probability correction - ",
                        FAMILY_LABELS[family]),
         subtitle = paste0(
           "Four data-level pathways after prior correction. Points: ",
           POINTS_PER_PANEL, " individuals per panel.\nNumbers: mean MAPE of a ",
           "development sample, mean (between-sample SD).")) +
    theme_pub
  save_fig(p, paste0("supp_pc_mape_", family), FIG_WIDTH, grid_height(pathways))
}

fig_pc_cii <- function(family, threshold = MAIN_THRESHOLD) {
  set.seed(1234)
  pathways <- pc_pathways(family)
  cii_col <- paste0("cii_", thr_tag(threshold))
  data <- load_individual_pc(family) |> filter(pathway %in% pathways)
  if (nrow(data) == 0) {
    message("supp_pc_cii (", family, "): no data"); return()
  }
  need_cols(data, cii_col, "stability_individual_pc.parquet")
  data <- data |>
    mutate(cii = .data[[cii_col]],
           high = as.numeric(prob_original >= threshold))
  missing <- missing_individual_cells(family, pathways, data)
  report_missing_individual(missing, family, "supp_pc_cii")
  overlap <- load_overlap()
  labels <- individual_summary(data, "cii", overlap) |>
    inner_join(individual_summary(data, "high", overlap) |>
                 select(pathway, size, high = mean),
               by = c("pathway", "size")) |>
    mutate(label = paste0("CII ", mean_sd_text(mean, sd, 3),
                          sprintf("\nat or above %.2f: %.0f%%", threshold,
                                  100 * high))) |>
    add_facet_cols(pathways)
  shown <- add_facet_cols(thin_individuals(data), pathways)
  p <- ggplot(shown, aes(prob_original, cii, color = pathway)) +
    geom_point(alpha = .25, size = .3, shape = 16) +
    geom_vline(xintercept = threshold, color = "#C2185B",
               linetype = "dotted", linewidth = .4) +
    geom_text(data = labels, aes(x = .97, y = .97, label = label),
              hjust = 1, vjust = 1, size = ANNOT_SIZE, lineheight = .95,
              inherit.aes = FALSE) +
    missing_label(missing, pathways) +
    scale_color_manual(values = PATHWAY_COLORS, guide = "none") +
    unit_scales() +
    facet_pathway_size() +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    labs(x = "Prior-corrected risk from developed model",
         y = "Classification instability index (CII)",
         title = sprintf(
           "Classification instability after prior correction (threshold %.2f) - %s",
           threshold, FAMILY_LABELS[family]),
         subtitle = paste0(
           "Four data-level pathways after prior correction; dotted line: ",
           "threshold.\nNumbers: mean CII of a development sample, mean ",
           "(between-sample SD), and % at or above threshold.")) +
    theme_pub
  name <- if (threshold == MAIN_THRESHOLD) {
    paste0("supp_pc_cii_", family)
  } else {
    paste0("supp_pc_cii_t", thr_tag(threshold), "_", family)
  }
  save_fig(p, name, FIG_WIDTH, grid_height(pathways))
}

# --- Dispatch ---------------------------------------------------------------
run_main_all <- which_fig %in% c("all", "all_with_pc")
run_pc_all <- which_fig %in% c("supp_pc", "all_with_pc")

if (run_main_all || which_fig == "discrimination") fig_discrimination()
if (run_main_all || which_fig %in% c("supp", "classification")) fig_classification()
GRID_FIGURES <- list(calibration = fig_calibration, stability = fig_stability,
                     mape = fig_mape, cii = fig_cii)
for (fam in FAMILIES) {
  for (kind in names(GRID_FIGURES)) {
    if (run_main_all || which_fig == kind) GRID_FIGURES[[kind]](fam, "main")
    if (run_main_all || which_fig %in% c("supp", paste0("supp_", kind))) {
      GRID_FIGURES[[kind]](fam, "supp")
    }
  }
  if (run_main_all || which_fig %in% c("supp", "supp_cii_thresholds")) {
    for (thr in setdiff(THRESHOLDS, MAIN_THRESHOLD)) {
      fig_cii(fam, "main", threshold = thr)
    }
  }
  # Release per-family individual data cache so peak RAM stays bounded.
  if (exists(fam, envir = individual_cache, inherits = FALSE)) {
    rm(list = fam, envir = individual_cache)
    invisible(gc())
  }
}
if (run_main_all || which_fig == "smd") fig_smd()

# Prior-probability correction supplementary figures (28 PNGs)
if (run_pc_all || which_fig == "supp_pc_calibration_trends") {
  fig_pc_calibration_trends()
}
if (run_pc_all || which_fig == "supp_pc_classification") {
  fig_pc_classification()
}
for (fam in FAMILIES) {
  if (run_pc_all || which_fig == "supp_pc_calibration") fig_pc_calibration(fam)
  if (run_pc_all || which_fig == "supp_pc_stability") fig_pc_stability(fam)
  if (run_pc_all || which_fig == "supp_pc_mape") fig_pc_mape(fam)
  if (run_pc_all || which_fig == "supp_pc_cii") fig_pc_cii(fam, MAIN_THRESHOLD)
  if (run_pc_all || which_fig == "supp_pc_cii_thresholds") {
    for (thr in setdiff(THRESHOLDS, MAIN_THRESHOLD)) {
      fig_pc_cii(fam, threshold = thr)
    }
  }
  if (exists(fam, envir = individual_pc_cache, inherits = FALSE)) {
    rm(list = fam, envir = individual_pc_cache)
    invisible(gc())
  }
}
message("Done - figures in ", out_dir, "/")
