#!/usr/bin/env Rscript
# Native R oncoPredict bridge (checks installed oncoPredict; otherwise directs caller to Python Ridge engine)

suppressPackageStartupMessages({
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: Rscript run_oncopredict_bridge.R <config.json>")
}
cfg <- fromJSON(args[1], simplifyVector = TRUE)
out_dir <- cfg$out_dir
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

if (!requireNamespace("oncoPredict", quietly = TRUE)) {
  status <- list(
    available = FALSE,
    message = "oncoPredict not installed in R; use bioaudit.tme_drug.predict_drug_sensitivity_ridge (Python Geeleher/Ridge equivalent)."
  )
  writeLines(toJSON(status, auto_unbox = TRUE, pretty = TRUE),
             file.path(out_dir, "r_oncopredict_status.json"))
  quit(status = 0)
}

train_expr <- as.matrix(read.csv(cfg$train_expr_csv, row.names = 1, check.names = FALSE))
train_ptype <- as.matrix(read.csv(cfg$train_ic50_csv, row.names = 1, check.names = FALSE))
test_expr <- as.matrix(read.csv(cfg$test_expr_csv, row.names = 1, check.names = FALSE))

old_wd <- getwd()
setwd(out_dir)
oncoPredict::calcPhenotype(
  trainingExprData = train_expr,
  trainingPtype = train_ptype,
  testExprData = test_expr,
  batchCorrect = "eb",
  powerTransformPhenotype = FALSE,
  removeLowVaryingGenes = 0.2,
  minNumSamples = 10,
  printOutput = FALSE
)
setwd(old_wd)
cat("OK: R oncoPredict completed.\n")
