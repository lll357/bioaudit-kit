#!/usr/bin/env Rscript
# Native R single-cell bridge: Seurat QC/FindMarkers + optional CellChat communication

suppressPackageStartupMessages({
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: Rscript run_seurat_cellchat.R <config.json>")
}

cfg <- fromJSON(args[1], simplifyVector = TRUE)
out_dir <- cfg$out_dir
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

has_seurat <- requireNamespace("Seurat", quietly = TRUE)
has_cellchat <- requireNamespace("CellChat", quietly = TRUE)

if (!has_seurat) {
  stop("Seurat is not installed in this R environment.")
}

expr_mat <- as.matrix(read.csv(cfg$expr_csv, row.names = 1, check.names = FALSE))
meta_df <- read.csv(cfg$meta_csv, row.names = 1, stringsAsFactors = FALSE, check.names = FALSE)

obj <- Seurat::CreateSeuratObject(counts = expr_mat, meta.data = meta_df)
obj <- Seurat::NormalizeData(obj, verbose = FALSE)
Seurat::Idents(obj) <- obj@meta.data[[cfg$celltype_col]]
markers <- Seurat::FindAllMarkers(obj, only.pos = TRUE, min.pct = 0.1, logfc.threshold = 0.25, verbose = FALSE)
write.csv(markers, file.path(out_dir, "r_seurat_markers.csv"), row.names = FALSE)

cellchat_ran <- FALSE
if (has_cellchat && isTRUE(cfg$run_cellchat)) {
  tryCatch({
    data_in <- Seurat::GetAssayData(obj, layer = "data")
    cc <- CellChat::createCellChat(object = data_in, meta = obj@meta.data, group.by = cfg$celltype_col)
    cc@DB <- CellChat::CellChatDB.human
    cc <- CellChat::subsetData(cc)
    cc <- CellChat::identifyOverExpressedGenes(cc)
    cc <- CellChat::identifyOverExpressedInteractions(cc)
    cc <- CellChat::computeCommunProb(cc, population.size = TRUE)
    cc <- CellChat::filterCommunication(cc, min.cells = 10)
    net_df <- CellChat::subsetCommunication(cc)
    write.csv(net_df, file.path(out_dir, "r_cellchat_net.csv"), row.names = FALSE)
    cellchat_ran <- TRUE
  }, error = function(e) {
    message("CellChat skipped: ", conditionMessage(e))
  })
}

sess <- list(
  r_version = R.version.string,
  Seurat = as.character(packageVersion("Seurat")),
  CellChat_installed = has_cellchat,
  CellChat_ran = cellchat_ran
)
writeLines(toJSON(sess, auto_unbox = TRUE, pretty = TRUE),
           file.path(out_dir, "r_scrna_session.json"))
cat("OK: R Seurat/CellChat bridge finished.\n")
