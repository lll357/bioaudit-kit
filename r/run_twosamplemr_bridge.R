#!/usr/bin/env Rscript
# Native R TwoSampleMR companion bridge (gracefully directs caller to bioaudit.mendelian if TwoSampleMR is absent)

suppressPackageStartupMessages({
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: Rscript run_twosamplemr_bridge.R <config.json>")
}
cfg <- fromJSON(args[1], simplifyVector = TRUE)
out_dir <- cfg$out_dir
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

if (!requireNamespace("TwoSampleMR", quietly = TRUE)) {
  status <- list(
    available = FALSE,
    message = "TwoSampleMR is not installed in R; use bioaudit.mendelian.run_two_sample_mr (exact Python IVW/Egger/Weighted-Median engine)."
  )
  writeLines(toJSON(status, auto_unbox = TRUE, pretty = TRUE),
             file.path(out_dir, "r_mr_status.json"))
  quit(status = 0)
}

harm_df <- read.csv(cfg$harmonized_csv, stringsAsFactors = FALSE)
# Expected columns: SNP, beta.exposure, se.exposure, beta.outcome, se.outcome, mr_keep
harm_df$mr_keep <- TRUE
harm_df$id.exposure <- cfg$exposure_name
harm_df$id.outcome <- cfg$outcome_name
harm_df$exposure <- cfg$exposure_name
harm_df$outcome <- cfg$outcome_name

res <- TwoSampleMR::mr(harm_df, method_list = c("mr_ivw", "mr_egger_regression", "mr_weighted_median"))
het <- TwoSampleMR::mr_heterogeneity(harm_df)
pleio <- TwoSampleMR::mr_pleiotropy_test(harm_df)
loo <- TwoSampleMR::mr_leaveoneout(harm_df)

write.csv(res, file.path(out_dir, "r_mr_results.csv"), row.names = FALSE)
write.csv(het, file.path(out_dir, "r_mr_heterogeneity.csv"), row.names = FALSE)
write.csv(pleio, file.path(out_dir, "r_mr_pleiotropy.csv"), row.names = FALSE)
write.csv(loo, file.path(out_dir, "r_mr_loo.csv"), row.names = FALSE)
cat("OK: Native R TwoSampleMR completed.\n")
