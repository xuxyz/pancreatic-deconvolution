library(SimBu)
library(Matrix)
library(SummarizedExperiment)
root <- normalizePath(commandArgs(trailingOnly=TRUE)[1])
base <- file.path(root,"results/full/simbu")
types <- c("alpha","beta","delta","gamma","ductal")
for (donor in paste0("human",1:4)) {
  x <- readMM(file.path(base,paste0(donor,"_counts.mtx")))
  rownames(x) <- readLines(file.path(base,paste0(donor,"_genes.txt")))
  annotation <- read.csv(file.path(base,paste0(donor,"_cells.csv")))
  colnames(x) <- annotation$ID
  ds <- dataset(annotation=annotation,count_matrix=x,name=donor,filter_genes=FALSE)
  set.seed(4762)
  fractions <- matrix(rexp(8*5),nrow=8,ncol=5)
  fractions <- fractions/rowSums(fractions)
  fractions <- as.data.frame(fractions);colnames(fractions)<-types
  for (arm in c("unscaled","beta_rna_x2")) {
    target <- file.path(base,paste0(donor,"_",arm,"_bulk.csv"))
    if(file.exists(target))next
    sim <- simulate_bulk(data=ds,scenario="custom",custom_scenario_data=fractions,
                         scaling_factor=if(arm=="unscaled")"NONE" else "custom",
                         custom_scaling_vector=c(alpha=1,beta=2,delta=1,gamma=1,ductal=1),
                         scaling_factor_single_cell=FALSE,ncells=100,nsamples=8,
                         norm_counts=FALSE,remove_bias_in_counts=FALSE,seed=4762,run_parallel=FALSE,
                         BPPARAM=BiocParallel::SerialParam())
    counts <- assays(sim$bulk)[["bulk_counts"]]
    tags <- counts[paste0("MASS_TAG_",types),,drop=FALSE]
    real <- counts[!grepl("^MASS_TAG_",rownames(counts)),,drop=FALSE]
    stopifnot(max(abs(colSums(tags)-colSums(real)))<1e-6)
    write.csv(as.matrix(real),target)
    write.csv(as.matrix(tags/rep(colSums(tags),each=5)),file.path(base,paste0(donor,"_",arm,"_rna_truth.csv")))
    write.csv(sim$cell_fractions,file.path(base,paste0(donor,"_",arm,"_cell_fractions.csv")))
    cat("Completed SimBu",donor,arm,"\n")
  }
}
writeLines(capture.output(sessionInfo()),file.path(base,"session_info.txt"))
