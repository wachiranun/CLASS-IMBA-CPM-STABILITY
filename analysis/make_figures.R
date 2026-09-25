# Publication figures in R/ggplot2, built from stored results (no recomputation).
#
# Reads:
#   exports/discrimination_long.csv   (scripts/make_exports.py)
#   exports/stability_individual.csv
#   exports/smd_long.csv
#   results/{family}/{pathway}/n{size}/probabilities.parquet   (via arrow)
#   results/dev_samples/dev_n{size}.parquet                    (outcomes)
# Writes: figures_R/*.png (300 dpi)
#
# Every sample-size label carries EPP (events per predictor).
#
# Packages: install.packages(c("arrow", "readr", "dplyr", "tidyr",
#                              "ggplot2", "ggh4x", "purrr"))
#   conda: conda install -c conda-forge r-arrow r-readr r-dplyr r-tidyr \
#          r-ggplot2 r-ggh4x r-purrr
#
# Usage: Rscript analysis/make_figures.R [all|discrimination|calibration|
#        stability|mape|cii|smd|supp|supp_calibration|supp_stability|
#        supp_mape|supp_cii]   (run from the repository root)
#
# The supp_* targets redraw the calibration/stability/MAPE/CII grids with every
# pathway that applies to the family (adding ADASYN and SMOTETomek to the
# main-text contrast) as figures_R/supp_{kind}_{family}.png. "supp" builds all
# four kinds; "all" includes them.

suppressPackageStartupMessages({
  library(arrow)
  library(readr)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(ggh4x)   # per-panel y scales in the discrimination figure
  library(purrr)
})

which_fig <- commandArgs(trailingOnly = TRUE)
if (length(which_fig) == 0) which_fig <- "all"

results_dir <- Sys.getenv("IMBSTAB_RESULTS", unset = "results")
out_dir <- "figures_R"
dir.create(out_dir, showWarnings = FALSE)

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
DATA_LEVEL <- c("smotenc", "adasyn", "smoteenn", "smotetomek")
CONTRAST_PATHWAYS <- c("original", "class_weight", "smotenc", "smoteenn")
# Family-specific extra rows appended after the shared contrast. focal is an
# XGB-only pathway, so it becomes a 5th row in the XGB grids rather than an
# all-"N/A" row in the other three families' figures.
EXTRA_CONTRAST_PATHWAYS <- list(xgb = c("focal"))
contrast_pathways <- function(family) {
  c(CONTRAST_PATHWAYS, EXTRA_CONTRAST_PATHWAYS[[family]])
}
# Panel side length in inches; figure height follows the row count so the
# 5-row XGB grids keep square panels instead of squashing them.
PANEL_IN <- 2.5
LANDMARK_SIZES <- c(500, 2000, 12000, 40830)
# X-axis tick thinning for the discrimination figure. On the log scale the
# seven sizes from 6000 up occupy the same axis width as the four below 3000,
# so labelling all eleven collides at the top end. These three are plotted and
# joined by the trend lines exactly like every other size; only their tick
# labels are suppressed.
UNLABELLED_SIZES <- c(8000, 16000, 32000)
NA_CELLS <- list(c("mlp", "class_weight"),
                 c("lr", "focal"), c("rf", "focal"), c("mlp", "focal"))
N_PREDICTORS <- 8
EVENT_RATE <- 2851 / 40830
THRESHOLD <- 0.10
PREDICTOR_LABELS <- c(age = "Age", ste = "ST elevation on ECG",
                      htn = "Hypertension", sex = "Sex", hyp = "Hypotension",
                      hrt = "Tachycardia", pmi = "Previous MI",
                      sysbp = "Systolic blood pressure")

# Integer event count first: events are whole patients (n=500 -> 35 events
# -> EPP 4.375, matching imbstab/config.py)
epp <- function(n) round(round(n * EVENT_RATE) / N_PREDICTORS, 3)
size_label <- function(n) paste0("n=", n, "\n(EPP ", epp(n), ")")
is_na_cell <- function(family, pathway) {
  any(map_lgl(NA_CELLS, ~ .x[1] == family && .x[2] == pathway))
}
cell_file <- function(family, pathway, size, file) {
  file.path(results_dir, family, pathway, paste0("n", size), file)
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
        legend.position = "bottom")

save_fig <- function(plot, name, width, height) {
  ggsave(file.path(out_dir, paste0(name, ".png")), plot,
         width = width, height = height, dpi = 300, bg = "white")
  message("wrote ", name, ".png")
}

# --- Figure 3 analogue: discrimination trends -------------------------------
fig_discrimination <- function() {
  data <- read_csv("exports/discrimination_long.csv", show_col_types = FALSE) |>
    filter(bootstrap_id >= 0)
  long <- data |>
    pivot_longer(
      cols = matches("^(apparent|test|optimism)_(roc_auc|auprc)$"),
      names_to = "panel", values_to = "value"
    ) |>
    # Centre and band: the mean over the bootstrap replicates with
    # the 2.5-97.5th percentile interval of the same replicates. The interval
    # is nonparametric, so on the AUROC/AUPRC panels it cannot leave [0, 1] the
    # way a mean +/- 1.96 SD band could, and it stays honest where the
    # small-n AUPRC distributions are skewed.
    group_by(family, pathway, size, panel) |>
    summarise(mean_est = mean(value),
              ci_lo = quantile(value, .025),
              ci_hi = quantile(value, .975), .groups = "drop") |>
    mutate(
      panel = factor(panel, levels = c(
        "apparent_roc_auc", "apparent_auprc", "test_roc_auc",
        "test_auprc", "optimism_roc_auc", "optimism_auprc"),
        labels = c("Apparent AUROC", "Apparent AUPRC",
                   "Test AUROC", "Test AUPRC",
                   "AUROC optimism", "AUPRC optimism")),
      family = factor(family, levels = FAMILIES, labels = FAMILY_LABELS),
      pathway = factor(pathway, levels = PATHWAYS)
    )
  sizes <- sort(unique(long$size))
  x_breaks <- setdiff(sizes, UNLABELLED_SIZES)

  # Shared y-limits per underlying quantity, common across ALL families and
  # pathways: AUROC panels (apparent+test) share one scale, AUPRC panels
  # share one, each optimism panel its own.
  # facet_grid frees y by row only, so per-column scales need ggh4x:
  # independent panels pinned to the group limits via formula scales.
  # Limits follow the 95% band, so nothing is clipped at the panel edge.
  panel_group <- c("Apparent AUROC"  = "auroc",
                   "Test AUROC"      = "auroc",
                   "Apparent AUPRC"  = "auprc",
                   "Test AUPRC"      = "auprc",
                   "AUROC optimism"  = "opt_auroc",
                   "AUPRC optimism"  = "opt_auprc")
  lims <- long |>
    mutate(group = panel_group[as.character(panel)]) |>
    group_by(group) |>
    summarise(lo = min(ci_lo), hi = max(ci_hi), .groups = "drop") |>
    mutate(pad = pmax(.05 * (hi - lo), .005), lo = lo - pad, hi = hi + pad)
  scale_for <- function(lab) {
    r <- filter(lims, group == panel_group[[lab]])
    scale_y_continuous(limits = c(r$lo, r$hi))
  }
  # formula scales: panel value on the left, pinned scale on the right
  panel_scales <- lapply(levels(long$panel), function(lab) {
    rlang::new_formula(bquote(panel == .(lab)), scale_for(lab))
  })

  p <- ggplot(long, aes(size, mean_est, color = pathway, fill = pathway)) +
    geom_ribbon(aes(ymin = ci_lo, ymax = ci_hi), alpha = .15, color = NA) +
    geom_line(linewidth = .5) +
    geom_point(size = .8) +
    facet_grid2(family ~ panel, scales = "free_y", independent = "y",
                axes = "all", remove_labels = "x") +
    facetted_pos_scales(y = panel_scales) +
    scale_x_log10(breaks = x_breaks, labels = size_label(x_breaks)) +
    scale_color_manual(values = PATHWAY_COLORS, labels = PATHWAY_LABELS,
                       name = NULL) +
    scale_fill_manual(values = PATHWAY_COLORS, labels = PATHWAY_LABELS,
                      name = NULL) +
    labs(x = "Sample size (EPP)", y = NULL,
         title = "Discrimination performance (mean with 95% CI band)") +
    theme_pub +
    theme(axis.text.x = element_text(angle = 90, vjust = .5, size = 5))
  save_fig(p, "discrimination_trends", 22, 10)
}

# --- Per-cell probability loader --------------------------------------------
load_cell_probs <- function(family, pathway, size) {
  f <- cell_file(family, pathway, size, "probabilities.parquet")
  if (!file.exists(f)) return(NULL)
  read_parquet(f)
}

load_outcome <- function(size) {
  read_parquet(file.path(results_dir, "dev_samples",
                         paste0("dev_n", size, ".parquet")))$day30
}

# N/A cells are excluded here so they are never reported as missing results.
grid_cells <- function(family, pathways) {
  expand_grid(pathway = pathways, size = LANDMARK_SIZES) |>
    filter(!map_lgl(pathway, ~ is_na_cell(family, .x)))
}

# Figure height for a pathway-row grid (width stays PANEL_IN * 4 columns of
# landmark sizes).
grid_height <- function(pathways) PANEL_IN * length(pathways)

# Grid cells that should have results but do not (e.g. an OOM-killed run).
# Each one is named in a warning and labelled in its panel, so a blank panel
# is never mistaken for a result.
report_missing <- function(missing, family, what) {
  if (nrow(missing) == 0) return(invisible())
  warning(what, " (", family, "): no results for ",
          paste0(family, "/", missing$pathway, "/n", missing$size,
                 collapse = ", "), call. = FALSE)
}
missing_label <- function(missing, pathways, y = .5) {
  if (nrow(missing) == 0) return(NULL)
  geom_text(data = add_facet_cols(missing, pathways) |> mutate(x = .5, y = y),
            aes(x, y), label = "not available", size = 2.4,
            color = "grey40", inherit.aes = FALSE)
}
missing_prob_cells <- function(family, cells) {
  filter(cells, !file.exists(cell_file(family, pathway, size,
                                       "probabilities.parquet")))
}

# Shared facet scaffolding: pathway rows x size columns, EPP in labels
facet_pathway_size <- function() {
  facet_grid(
    pathway_f ~ size_f,
    labeller = labeller(pathway_f = label_value, size_f = label_value)
  )
}
add_facet_cols <- function(df, pathways) {
  # Resolve the row order *before* entering the data mask: some of these
  # frames (stability_individual) carry their own `family` column, which
  # would otherwise shadow a family argument inside mutate().
  pathway_levels <- PATHWAY_LABELS[pathways]
  df |>
    mutate(
      pathway_f = factor(PATHWAY_LABELS[pathway], levels = pathway_levels),
      size_f = factor(size_label(size),
                      levels = size_label(LANDMARK_SIZES))
    )
}

# --- Figure 4 analogue: calibration stability -------------------------------
calibration_bins <- function(pred, outcome, n_bins = 10) {
  bin <- cut(pred, breaks = seq(0, 1, length.out = n_bins + 1),
             include.lowest = TRUE)
  tibble(pred = pred, outcome = outcome, bin = bin) |>
    group_by(bin) |>
    summarise(prob_pred = mean(pred), prob_true = mean(outcome),
              .groups = "drop") |>
    drop_na()
}

fig_calibration <- function(family, set = "main") {
  pathways <- set_pathways(family, set)
  cells <- grid_cells(family, pathways)
  missing <- missing_prob_cells(family, cells)
  report_missing(missing, family, "calibration")
  curves <- pmap_dfr(cells, function(pathway, size) {
    if (is_na_cell(family, pathway)) return(tibble())
    probs <- load_cell_probs(family, pathway, size)
    if (is.null(probs)) return(tibble())
    y <- load_outcome(size)
    boot_cols <- grep("^prob_\\d+$", names(probs), value = TRUE)
    boots <- map_dfr(boot_cols, function(col) {
      calibration_bins(probs[[col]], y) |> mutate(curve = col)
    })
    orig <- calibration_bins(probs$prob_original, y) |>
      mutate(curve = "original")
    bind_rows(boots, orig) |> mutate(pathway = pathway, size = size)
  })
  if (nrow(curves) == 0) {
    message("calibration (", family, "): no completed cells"); return()
  }
  curves <- add_facet_cols(curves, pathways)
  p <- ggplot() +
    geom_line(data = filter(curves, curve != "original"),
              aes(prob_pred, prob_true, group = curve, color = pathway),
              alpha = .15, linewidth = .25) +
    geom_line(data = filter(curves, curve == "original"),
              aes(prob_pred, prob_true, color = pathway),
              linewidth = .8) +
    geom_abline(linetype = "dashed", color = "#D76C82", linewidth = .5) +
    missing_label(missing, pathways) +
    scale_color_manual(values = PATHWAY_COLORS, guide = "none") +
    facet_pathway_size() +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    labs(x = "Predicted probability", y = "Actual probability",
         title = paste0("Calibration stability - ", FAMILY_LABELS[family],
                        set_title(set)),
         subtitle = "Bold: developed model; light: 500 bootstrap models") +
    theme_pub
  save_fig(p, fig_name("calibration", family, set), 10, grid_height(pathways))
}

# --- Figure 5 analogue: prediction stability --------------------------------
fig_stability <- function(family, set = "main", max_points = 500) {
  set.seed(1234)
  pathways <- set_pathways(family, set)
  cells <- grid_cells(family, pathways)
  missing <- missing_prob_cells(family, cells)
  report_missing(missing, family, "stability")
  pts <- pmap_dfr(cells, function(pathway, size) {
    if (is_na_cell(family, pathway)) return(tibble())
    probs <- load_cell_probs(family, pathway, size)
    if (is.null(probs)) return(tibble())
    if (nrow(probs) > max_points) {
      probs <- probs[sample(nrow(probs), max_points), ]
    }
    boot_cols <- grep("^prob_\\d+$", names(probs), value = TRUE)
    boot_mat <- as.matrix(probs[boot_cols])
    tibble(
      prob_original = probs$prob_original,
      lower = apply(boot_mat, 1, quantile, .025),
      upper = apply(boot_mat, 1, quantile, .975),
      pathway = pathway, size = size,
      boot = asplit(boot_mat, 1)
    )
  })
  if (nrow(pts) == 0) {
    message("stability (", family, "): no completed cells"); return()
  }
  scatter <- pts |>
    select(prob_original, pathway, size, boot) |>
    mutate(boot = map(boot, as.numeric)) |>
    unnest(boot) |>
    rename(prob_boot = boot)
  bands <- pts |> select(-boot) |> add_facet_cols(pathways)
  scatter <- add_facet_cols(scatter, pathways)
  p <- ggplot() +
    geom_point(data = scatter, aes(prob_original, prob_boot, color = pathway),
               alpha = .04, size = .3, shape = 16) +
    geom_line(data = arrange(bands, prob_original),
              aes(prob_original, lower, color = pathway), linetype = "dashed",
              linewidth = .4) +
    geom_line(data = arrange(bands, prob_original),
              aes(prob_original, upper, color = pathway), linetype = "dashed",
              linewidth = .4) +
    geom_abline(linewidth = .4) +
    missing_label(missing, pathways) +
    scale_color_manual(values = PATHWAY_COLORS, guide = "none") +
    facet_pathway_size() +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    labs(x = "Estimated risk from developed model",
         y = "Estimated risk from bootstrap models",
         title = paste0("Prediction stability - ", FAMILY_LABELS[family],
                        set_title(set))) +
    theme_pub
  save_fig(p, fig_name("stability", family, set), 10, grid_height(pathways))
}

# --- Appendix figures: MAPE and CII -----------------------------------------
load_stability_individual <- function(family, pathways) {
  # Same data-mask caution as add_facet_cols: this frame has a `family`
  # column, so the family is injected with !! rather than masked.
  read_csv("exports/stability_individual.csv", show_col_types = FALSE) |>
    filter(family == !!family, pathway %in% pathways,
           size %in% LANDMARK_SIZES) |>
    add_facet_cols(pathways)
}
missing_individual_cells <- function(family, pathways, data) {
  anti_join(grid_cells(family, pathways), distinct(data, pathway, size),
            by = c("pathway", "size"))
}

fig_mape <- function(family, set = "main") {
  pathways <- set_pathways(family, set)
  data <- load_stability_individual(family, pathways)
  if (nrow(data) == 0) {
    message("mape (", family, "): no data"); return()
  }
  missing <- missing_individual_cells(family, pathways, data)
  report_missing(missing, family, "mape")
  labels <- data |>
    group_by(pathway_f, size_f) |>
    summarise(label = sprintf("mean=%.4f", mean(mape)), .groups = "drop")
  p <- ggplot(data, aes(prob_original, mape, color = pathway)) +
    geom_point(alpha = .3, size = .3, shape = 16) +
    geom_text(data = labels, aes(x = .02, y = .48, label = label),
              hjust = 0, size = 2.4, inherit.aes = FALSE) +
    missing_label(missing, pathways, y = .25) +
    scale_color_manual(values = PATHWAY_COLORS, guide = "none") +
    facet_pathway_size() +
    coord_cartesian(xlim = c(0, 1), ylim = c(0, .5)) +
    labs(x = "Estimated risk from developed model",
         y = "Mean absolute prediction error (MAPE)",
         title = paste0("MAPE over individuals - ", FAMILY_LABELS[family],
                        set_title(set))) +
    theme_pub
  save_fig(p, fig_name("mape", family, set), 10, grid_height(pathways))
}

fig_cii <- function(family, set = "main") {
  pathways <- set_pathways(family, set)
  data <- load_stability_individual(family, pathways)
  if (nrow(data) == 0) {
    message("cii (", family, "): no data"); return()
  }
  missing <- missing_individual_cells(family, pathways, data)
  report_missing(missing, family, "cii")
  p <- ggplot(data, aes(prob_original, cii, color = pathway)) +
    geom_point(alpha = .4, size = .4, shape = 16) +
    geom_vline(xintercept = THRESHOLD, color = "salmon",
               linetype = "dotted", linewidth = .4) +
    missing_label(missing, pathways) +
    scale_color_manual(values = PATHWAY_COLORS, guide = "none") +
    facet_pathway_size() +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    labs(x = "Estimated risk from developed model",
         y = "Classification instability index (CII)",
         title = paste0("Classification instability (threshold ", THRESHOLD,
                        ") - ", FAMILY_LABELS[family], set_title(set))) +
    theme_pub
  save_fig(p, fig_name("cii", family, set), 10, grid_height(pathways))
}

# --- Figure 2 analogue: SMD comparisons -------------------------------------
fig_smd <- function(reference_family = "lr") {
  data <- read_csv("exports/smd_long.csv", show_col_types = FALSE) |>
    filter(family == reference_family)
  if (nrow(data) == 0) {
    message("smd: no data for reference family"); return()
  }
  summary <- data |>
    group_by(size, pathway, predictor) |>
    summarise(mean = mean(smd), sem = sd(smd) / sqrt(n()), .groups = "drop") |>
    mutate(
      lci = mean - 1.96 * sem, uci = mean + 1.96 * sem,
      Predictor = factor(PREDICTOR_LABELS[predictor],
                         levels = rev(PREDICTOR_LABELS)),
      Method = factor(PATHWAY_LABELS[pathway],
                      levels = PATHWAY_LABELS[DATA_LEVEL]),
      size_f = factor(size_label(size),
                      levels = size_label(sort(unique(size))))
    )
  p <- ggplot(summary,
              aes(mean, Predictor, color = Method)) +
    geom_vline(xintercept = .1, color = "grey60", linetype = "dashed",
               linewidth = .4) +
    geom_vline(xintercept = .2, color = "salmon", linetype = "dotted",
               linewidth = .4) +
    geom_pointrange(aes(xmin = lci, xmax = uci),
                    position = position_dodge(width = .6), size = .25) +
    facet_wrap(~ size_f, ncol = 4) +
    scale_color_manual(values = unname(PATHWAY_COLORS[DATA_LEVEL]),
                       name = "Rebalancing method") +
    labs(x = "Standardized mean difference (SMD)", y = NULL,
         title = "Mean SMD with 95% CI (500 bootstraps) vs source sample") +
    theme_pub
  save_fig(p, "smd_comparisons", 13, 8)
}

# --- Dispatch ---------------------------------------------------------------
if (which_fig %in% c("all", "discrimination")) fig_discrimination()
GRID_FIGURES <- list(calibration = fig_calibration, stability = fig_stability,
                     mape = fig_mape, cii = fig_cii)
for (fam in FAMILIES) {
  for (kind in names(GRID_FIGURES)) {
    if (which_fig %in% c("all", kind)) GRID_FIGURES[[kind]](fam, "main")
    if (which_fig %in% c("all", "supp", paste0("supp_", kind))) {
      GRID_FIGURES[[kind]](fam, "supp")
    }
  }
}
if (which_fig %in% c("all", "smd")) fig_smd()
message("Done - figures in ", out_dir, "/")
