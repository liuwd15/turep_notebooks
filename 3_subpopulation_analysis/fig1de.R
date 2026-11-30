#!/usr/bin/env Rscript
#
# Revised Fig. 1c-e for the Turep manuscript revision.
#
# Based on turep_notebooks/3_subpopulation_analysis/subpopulation_analysis.ipynb (read-only),
# with the changes requested in figure_suggested_changes.md:
#
#   1d (R3 minor 2) - Ro/e heatmap cells annotated with their numeric values; cells with
#                     Ro/e > 1 (the enrichment criterion in the Methods) marked in bold.
#   1e (R1 minor 1) - reactive and non-reactive drawn as two adjacent, colour-coded
#                     distributions per cancer type rather than as separate "HNSC R" /
#                     "HNSC NR" rows, so the comparison is direct. R/NR spelled out in the
#                     legend. Per-cancer Mann-Whitney tests (BH-corrected) annotated.
#
# Colours for reactive/non-reactive are shared with Figs. 4 and 5 (cross-cutting note in
# figure_suggested_changes.md) and are colour-blind safe.
#
# Usage:  Rscript script/fig1cde.R
# Inputs: csv/merged_adata_obs.csv, csv/reactive_subpopulation.csv, csv/figure_statistics.csv
# Output: plot/fig1c_*.pdf, plot/fig1d_*.pdf, plot/fig1e_*.pdf (+ .png previews)

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(cowplot)
  library(RColorBrewer)
  library(patchwork)
  library(tibble)
  library(reshape2)
  library(ComplexHeatmap)
  library(circlize)
  library(grid)
  library(tidyr)
})

set.seed(1)

PLOT_DIR <- "plot"
CSV_DIR <- "csv"
dir.create(PLOT_DIR, showWarnings = FALSE)

# Colour-blind safe pair, to be reused in Figs. 4 and 5.
# NR = grey-blue, R = vermillion (Okabe-Ito).
COL_REACTIVITY <- c("NR" = "#56B4E9", "R" = "#D55E00")
LAB_REACTIVITY <- c("NR" = "NR (non-tumor-reactive)", "R" = "R (tumor-reactive)")

CANCER_COLS <- brewer.pal(9, "Set1")[c(1:6, 8)]

message("Reading data ...")
obs <- read.csv(file.path(CSV_DIR, "merged_adata_obs.csv"))
df_counts <- read.csv(file.path(CSV_DIR, "reactive_subpopulation.csv"))

cancers <- sort(unique(obs$cancer))
names(CANCER_COLS) <- cancers


# ---------------------------------------------------------------------------
# Fig. 1d - Ro/e barplot, R vs NR per subtype, faceted by cancer (R3 minor 2)
# ---------------------------------------------------------------------------
# Changed from the original heatmap to a barplot at the user's request: x = cell subtype,
# y = Ro/e, fill = reactivity, one facet row per cancer type. Significance is a Fisher
# exact test per cancer x subtype, asking whether tumour-reactive cells are over- or
# under-represented in that subtype relative to all other subtypes of the same cancer.
message("Fig. 1d ...")

# Ro/e is computed exactly as in the original notebook: observed / chi-square expected,
# over the cancer_reactivity x subtype contingency table.
ct <- df_counts %>%
  mutate(cr = paste(cancer, reactive, sep = "_")) %>%
  dcast(cr ~ cell_subtype_3, value.var = "count") %>%
  column_to_rownames("cr")

chisq_result <- suppressWarnings(chisq.test(ct))
roe <- as.matrix(ct / chisq_result$expected)

roe_df <- melt(roe, varnames = c("cr", "cell_subtype_3"), value.name = "roe") %>%
  mutate(
    cancer = sub("_(R|NR)$", "", cr),
    reactive = sub("^.*_", "", cr)
  ) %>%
  left_join(df_counts, by = c("cancer", "cell_subtype_3", "reactive")) %>%
  rename(n_cells = count)

# Fisher exact test: within each cancer, is this subtype enriched for R relative to NR,
# compared with all other subtypes of that cancer? BH-corrected within each cancer.
fisher_res <- df_counts %>%
  group_by(cancer) %>%
  group_modify(function(dat, key) {
    totals <- dat %>% group_by(reactive) %>% summarise(total = sum(count), .groups = "drop")
    total_R <- totals$total[totals$reactive == "R"]
    total_NR <- totals$total[totals$reactive == "NR"]

    dat %>%
      group_by(cell_subtype_3) %>%
      group_modify(function(sub, skey) {
        n_R <- sum(sub$count[sub$reactive == "R"])
        n_NR <- sum(sub$count[sub$reactive == "NR"])
        # Not testable when the cancer has essentially no reactive cells (BRCA) or the
        # subtype is empty.
        if (length(total_R) == 0 || total_R < 2 || (n_R + n_NR) == 0) {
          return(tibble(n_R = n_R, n_NR = n_NR, pvalue = NA_real_))
        }
        m <- matrix(c(n_R, n_NR, total_R - n_R, total_NR - n_NR), nrow = 2)
        tibble(n_R = n_R, n_NR = n_NR, pvalue = fisher.test(m)$p.value)
      }) %>%
      ungroup()
  }) %>%
  ungroup() %>%
  group_by(cancer) %>%
  mutate(p_adj = p.adjust(pvalue, method = "BH")) %>%
  ungroup()

# Significance stars, the convention already used in Figs. 4 and 5 legends.
# Legend for the significance stars, shown as a subtitle so the convention is on the
# panel itself rather than only in the figure legend text.
SIG_KEY <- paste0(
  "Benjamini-Hochberg adjusted P:  * < 0.05    ** < 0.01    *** < 0.001    **** < 0.0001"
)

stars <- function(p) {
  ifelse(is.na(p), "",
    ifelse(p < 1e-4, "****",
      ifelse(p < 1e-3, "***",
        ifelse(p < 1e-2, "**",
          ifelse(p < 0.05, "*", "ns")))))
}
fisher_res$label <- stars(fisher_res$p_adj)

write.csv(fisher_res, file.path(CSV_DIR, "fig1d_fisher_tests.csv"), row.names = FALSE)

# Order subtypes consistently across both panels: by overall abundance.
roe_df$cell_subtype_3 <- factor(roe_df$cell_subtype_3, levels = subtype_order)
roe_df$reactive <- factor(roe_df$reactive, levels = c("NR", "R"))

# Ro/e is a ratio centred on 1 and ranges here from 0 to ~24, so a linear axis either
# clips the large values or flattens everything else. Plot log2(Ro/e) instead: depletion
# and enrichment become symmetric about 0 and nothing needs to be capped. Ro/e = 0
# (subtype entirely absent for that reactivity) has no logarithm and is drawn as a gap,
# which is the honest representation of "no cells observed".
roe_df <- roe_df %>%
  mutate(log2_roe = ifelse(roe > 0, log2(roe), NA_real_))

y_lim <- max(abs(roe_df$log2_roe), na.rm = TRUE)

# Stars sit at one shared height per cancer facet, just above the tallest bar in that
# facet, so they read as a row and are directly comparable across subtypes.
star_y_d <- roe_df %>%
  group_by(cancer) %>%
  summarise(y = suppressWarnings(max(log2_roe, na.rm = TRUE)), .groups = "drop") %>%
  mutate(y = ifelse(is.finite(y), pmax(y, 0) + 0.45, 0.45))

sig_pos <- fisher_res %>%
  filter(label != "", label != "ns") %>%
  left_join(star_y_d, by = "cancer") %>%
  mutate(cell_subtype_3 = factor(cell_subtype_3, levels = subtype_order))

p1d <- ggplot(roe_df, aes(x = cell_subtype_3, y = log2_roe, fill = reactive)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.75,
           colour = "black", linewidth = 0.15) +
  geom_hline(yintercept = 0, colour = "grey30", linewidth = 0.3) +
  geom_text(
    data = sig_pos, aes(x = cell_subtype_3, y = y, label = label),#signif(p_adj,2)
    inherit.aes = FALSE, size = 2.5, vjust = 0
  ) +
  facet_wrap(~cancer, ncol = 1, strip.position = "right", scales = "fixed") +
  scale_fill_manual(values = COL_REACTIVITY, labels = LAB_REACTIVITY, name = NULL) +
  scale_y_continuous( breaks = seq(-6, 6, by = 3)) +
  coord_cartesian(ylim = c(-y_lim * 1.05, y_lim * 1.05)) +
  theme_cowplot(font_size = 11) +
  theme(
    legend.position = "top",
    axis.text.x = element_text(angle = 45, hjust = 1, size = 11),
    strip.background = element_blank(),
    strip.text.y.right = element_text(angle = 0, face = "bold", size = 11),
    panel.spacing = unit(0.35, "lines")
  ) +
  labs(
    x = NULL, y = "Log2(Ro/e)",
    subtitle = paste0(
      "Fisher exact test, ",
      SIG_KEY
    )
  ) +
  theme(plot.subtitle = element_text(size = 9, colour = "grey25", lineheight = 1.2))

ggsave(file.path(PLOT_DIR, "fig1d_roe_barplot.pdf"), p1d, width = 7, height = 7)
ggsave(file.path(PLOT_DIR, "fig1d_roe_barplot.png"), p1d, width = 7, height = 7, dpi = 300)

roe_df %>%
  select(cancer, cell_subtype_3, reactive, roe, log2_roe, n_cells) %>%
  left_join(fisher_res %>% select(cancer, cell_subtype_3, n_R, n_NR, pvalue, p_adj),
            by = c("cancer", "cell_subtype_3")) %>%
  arrange(cancer, cell_subtype_3, reactive) %>%
  write.csv(file.path(CSV_DIR, "fig1d_source_data.csv"), row.names = FALSE)

# ---------------------------------------------------------------------------
# Fig. 1e - clone size, R vs NR per subtype, faceted by cancer (R1 minor 1)
# ---------------------------------------------------------------------------
message("Fig. 1e ...")

obs$cell_subtype_3 <- factor(obs$cell_subtype_3, levels = subtype_order)
obs$reactive <- factor(obs$reactive, levels = c("NR", "R"))
obs$log10_clone_size <- log10(obs$clone_size)

# Wilcoxon rank-sum per cancer x subtype, BH-corrected within cancer. Requires at least
# MIN_PER_GROUP cells in both classes, otherwise the test is not meaningful.
MIN_PER_GROUP <- 3

wilcox_res <- obs %>%
  group_by(cancer, cell_subtype_3) %>%
  group_modify(function(dat, key) {
    x <- dat$log10_clone_size[dat$reactive == "R"]
    y <- dat$log10_clone_size[dat$reactive == "NR"]
    if (length(x) < MIN_PER_GROUP || length(y) < MIN_PER_GROUP) {
      return(tibble(n_R = length(x), n_NR = length(y), pvalue = NA_real_,
                    median_R = suppressWarnings(median(x)),
                    median_NR = suppressWarnings(median(y))))
    }
    tibble(
      n_R = length(x), n_NR = length(y),
      pvalue = suppressWarnings(wilcox.test(x, y)$p.value),
      median_R = median(x), median_NR = median(y)
    )
  }) %>%
  ungroup() %>%
  group_by(cancer) %>%
  mutate(p_adj = p.adjust(pvalue, method = "BH")) %>%
  ungroup()

wilcox_res$label <- stars(wilcox_res$p_adj)
write.csv(wilcox_res, file.path(CSV_DIR, "fig1e_wilcoxon_tests.csv"), row.names = FALSE)

# Clip the display range: a few very large clones stretch the axis and leave the panel
# empty. Boxes and whiskers are computed on the full data.
y_upper <- ceiling(quantile(obs$log10_clone_size, 0.999, na.rm = TRUE) * 2) / 2

# Stars sit at one shared height per cancer facet, just above the tallest whisker in that
# facet, so they read as a row and are directly comparable across subtypes.
whisker_top <- function(v) {
  q <- quantile(v, c(0.25, 0.75), na.rm = TRUE)
  min(max(v, na.rm = TRUE), q[2] + 1.5 * (q[2] - q[1]))
}

star_y_e <- obs %>%
  group_by(cancer, cell_subtype_3, reactive) %>%
  summarise(top = whisker_top(log10_clone_size), .groups = "drop") %>%
  group_by(cancer) %>%
  summarise(y = max(top, na.rm = TRUE) + 0.18, .groups = "drop")

sig_pos_e <- wilcox_res %>%
  filter(label != "", label != "ns") %>%
  left_join(star_y_e, by = "cancer") %>%
  mutate(cell_subtype_3 = factor(cell_subtype_3, levels = subtype_order))

p1e <- ggplot(obs, aes(x = cell_subtype_3, y = log10_clone_size, fill = reactive)) +
  geom_boxplot(
    position = position_dodge2(width = 0.8, preserve="single"), width = 0.7,
    linewidth = 0.2, outlier.size = 0.1, outlier.alpha = 0.2
  ) +
  geom_text(
    data = sig_pos_e, aes(x = cell_subtype_3, y = y, label = label),
    inherit.aes = FALSE, size = 2.5, vjust = 0
  ) +
  facet_wrap(~cancer, ncol = 1, strip.position = "right", scales = "fixed") +
  scale_fill_manual(values = COL_REACTIVITY, labels = LAB_REACTIVITY, name = NULL) +
  coord_cartesian(ylim = c(0, y_upper * 1.15)) +
  theme_cowplot(font_size = 11) +
  theme(
    legend.position = "top",
    axis.text.x = element_text(angle = 45, hjust = 1, size = 11),
    strip.background = element_blank(),
    strip.text.y.right = element_text(angle = 0, face = "bold", size = 11),
    panel.spacing = unit(0.35, "lines")
  ) +
  labs(
    x = NULL, y = "Log10(clone size)",
    subtitle = paste0(
      "Wilcoxon rank-sum test, ",
      SIG_KEY
    )
  ) +
  theme(plot.subtitle = element_text(size = 9, colour = "grey25", lineheight = 1.2))

ggsave(file.path(PLOT_DIR, "fig1e_clone_size.pdf"), p1e, width = 7, height = 7)
ggsave(file.path(PLOT_DIR, "fig1e_clone_size.png"), p1e, width = 7, height = 7, dpi = 300)

obs %>%
  group_by(cancer, cell_subtype_3, reactive) %>%
  summarise(
    n_cells = n(),
    median_clone_size = median(clone_size),
    q25 = quantile(clone_size, 0.25),
    q75 = quantile(clone_size, 0.75),
    .groups = "drop"
  ) %>%
  left_join(wilcox_res %>% select(cancer, cell_subtype_3, pvalue, p_adj),
            by = c("cancer", "cell_subtype_3")) %>%
  write.csv(file.path(CSV_DIR, "fig1e_source_data.csv"), row.names = FALSE)

message("Done. Wrote to ", PLOT_DIR, "/fig1{d,e}_*.pdf and matching .png previews.")
