#!/usr/bin/env Rscript
# Native R dual-stack companion: limma (paired/unpaired + BH-FDR) + GSVA/ssGSEA + sessionInfo JSON

suppressPackageStartupMessages({
  library(jsonlite)
  library(limma)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: Rscript run_limma_gsva.R <config.json>")
}

cfg <- fromJSON(args[1], simplifyVector = FALSE)
expr_df <- read.csv(cfg$expr_csv, row.names = 1, check.names = FALSE)
meta_df <- read.csv(cfg$meta_csv, stringsAsFactors = FALSE, check.names = FALSE)
out_dir <- cfg$out_dir
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# Align sample columns
sample_col <- colnames(meta_df)[1]
if ("sample_id" %in% colnames(meta_df)) sample_col <- "sample_id"
common_samples <- intersect(colnames(expr_df), as.character(meta_df[[sample_col]]))
if (length(common_samples) < 4) {
  stop("Need at least 4 overlapping samples between expression matrix and metadata.")
}

expr_mat <- as.matrix(expr_df[, common_samples, drop = FALSE])
storage.mode(expr_mat) <- "numeric"
meta_sub <- meta_df[match(common_samples, as.character(meta_df[[sample_col]])), , drop = FALSE]

grp_raw <- as.character(meta_sub[[cfg$group_col]])
keep <- grp_raw %in% c(as.character(cfg$ctrl_label), as.character(cfg$case_label))
expr_mat <- expr_mat[, keep, drop = FALSE]
meta_sub <- meta_sub[keep, , drop = FALSE]

grp <- factor(as.character(meta_sub[[cfg$group_col]]),
              levels = c(as.character(cfg$ctrl_label), as.character(cfg$case_label)))

pair_col <- as.character(cfg$pair_col)
if (nzchar(pair_col) && pair_col %in% colnames(meta_sub)) {
  pid <- factor(as.character(meta_sub[[pair_col]]))
  design <- model.matrix(~ pid + grp)
} else {
  design <- model.matrix(~ grp)
}

fit <- lmFit(expr_mat, design)
fit <- eBayes(fit)
coef_name <- colnames(design)[ncol(design)]
tt <- topTable(fit, coef = coef_name, number = Inf, sort.by = "P")
tt$gene <- rownames(tt)
tt <- tt[, c("gene", setdiff(colnames(tt), "gene"))]
write.csv(tt, file.path(out_dir, "r_limma_results.csv"), row.names = FALSE)

# Optional GSVA / ssGSEA if gene_sets provided and GSVA installed
gsva_used <- FALSE
if (length(cfg$gene_sets) > 0 && requireNamespace("GSVA", quietly = TRUE)) {
  gs_list <- lapply(cfg$gene_sets, function(v) unique(as.character(unlist(v))))
  gs_list <- gs_list[sapply(gs_list, function(g) sum(g %in% rownames(expr_mat)) >= 3)]
  if (length(gs_list) > 0) {
    gsva_res <- tryCatch({
      # Bioconductor >= 3.19 / GSVA >= 1.52 param API
      if (exists("ssgseaParam", where = asNamespace("GSVA"), mode = "function")) {
        param <- GSVA::ssgseaParam(expr_mat, gs_list)
        GSVA::gsva(param, verbose = FALSE)
      } else {
        GSVA::gsva(expr_mat, gs_list, method = "ssgsea", verbose = FALSE)
      }
    }, error = function(e) {
      message("GSVA skipped: ", conditionMessage(e))
      NULL
    })
    if (!is.null(gsva_res)) {
      write.csv(gsva_res, file.path(out_dir, "r_gsva_scores.csv"), row.names = TRUE)
      gsva_used <- TRUE
    }
  }
}

pkgs_info <- list(
  limma = as.character(packageVersion("limma")),
  jsonlite = as.character(packageVersion("jsonlite"))
)
if (gsva_used) {
  pkgs_info$GSVA <- as.character(packageVersion("GSVA"))
}

sess <- list(
  r_version = R.version.string,
  platform = R.version$platform,
  packages = pkgs_info,
  n_samples = ncol(expr_mat),
  n_genes = nrow(expr_mat),
  paired = nzchar(pair_col) && pair_col %in% colnames(meta_sub),
  gsva_completed = gsva_used
)
writeLines(toJSON(sess, auto_unbox = TRUE, pretty = TRUE),
           file.path(out_dir, "r_session_info.json"))
cat("OK: R limma/GSVA finished.\n")
