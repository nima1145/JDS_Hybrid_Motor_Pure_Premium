# convert_beMTPL97.R
# 从本地 CASdatasets 导出比利时车险数据 beMTPL97.rda 为 UTF-8 CSV
# 用法：先将 beMTPL97.rda 放于 ASCII 临时路径或英文路径下运行，避免 Windows R 中文路径编码问题

args <- commandArgs(trailingOnly = TRUE)
rda_path <- if (length(args) >= 1) args[1] else "论文资料/01_数据/beMTPL97.rda"
out_csv  <- if (length(args) >= 2) args[2] else "论文资料/01_数据/beMTPL97.csv"

e <- new.env()
load(rda_path, envir = e)
df <- e[["beMTPL97"]]
write.csv(df, out_csv, row.names = FALSE, fileEncoding = "UTF-8")
cat(sprintf("Exported beMTPL97: %d rows x %d cols -> %s (%d bytes)\n",
            nrow(df), ncol(df), out_csv, file.size(out_csv)))
