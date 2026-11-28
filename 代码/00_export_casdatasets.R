# 00_export_casdatasets.R
# Unified data export script for independent reviewers & replication:
# Exports French (freMTPL2freq, freMTPL2sev) and Belgian (beMTPL97) datasets
# from the open-source CASdatasets R package into 论文资料/01_数据/.
#
# Usage (from repository root):
#   Rscript 代码/00_export_casdatasets.R [optional_path_to_CASdatasets_data_dir]

args <- commandArgs(trailingOnly = TRUE)
out_dir <- file.path("论文资料", "01_数据")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

export_from_dir <- function(rda_dir) {
  targets <- list(
    list(rda = "freMTPL2freq.rda", obj = "freMTPL2freq", csv = "freMTPL2freq.csv"),
    list(rda = "freMTPL2sev.rda",  obj = "freMTPL2sev",  csv = "freMTPL2sev.csv"),
    list(rda = "beMTPL97.rda",     obj = "beMTPL97",     csv = "beMTPL97.csv")
  )
  for (t in targets) {
    f <- file.path(rda_dir, t$rda)
    if (!file.exists(f)) stop(paste("Missing RDA file:", f))
    e <- new.env()
    load(f, envir = e)
    df <- e[[t$obj]]
    dst <- file.path(out_dir, t$csv)
    write.csv(df, dst, row.names = FALSE, fileEncoding = "UTF-8")
    cat(sprintf("[OK] %s -> %s (%d rows x %d cols)\n", t$rda, dst, nrow(df), ncol(df)))
  }
}

if (length(args) >= 1 && dir.exists(args[1])) {
  cat("Exporting from local CASdatasets data directory:", args[1], "\n")
  export_from_dir(args[1])
} else {
  if (!requireNamespace("CASdatasets", quietly = TRUE)) {
    cat("Installing CASdatasets from official repository...\n")
    install.packages("CASdatasets", repos = "https://cas.uqam.ca/pub/", type = "source")
  }
  library(CASdatasets)
  for (nm in c("freMTPL2freq", "freMTPL2sev", "beMTPL97")) {
    data(list = nm, package = "CASdatasets", envir = environment())
    df <- get(nm, envir = environment())
    dst <- file.path(out_dir, paste0(nm, ".csv"))
    write.csv(df, dst, row.names = FALSE, fileEncoding = "UTF-8")
    cat(sprintf("[OK] CASdatasets::%s -> %s (%d rows x %d cols)\n", nm, dst, nrow(df), ncol(df)))
  }
}
cat("All three benchmark CSV files exported successfully.\n")
