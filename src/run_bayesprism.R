library(BayesPrism)
args <- commandArgs(trailingOnly=TRUE)
options(warn=1)
root <- normalizePath(args[1])
base <- file.path(root,"results/full/r_comparisons")
groups <- read.csv(file.path(base,"groups.csv"))
for (grp in groups$group) {
  audit <- length(args)>1
  if(audit && grp != args[2])next
  folder <- file.path(base,grp)
  if(file.exists(file.path(folder,"theta_final.csv")) && !audit) next
  ref <- as.matrix(read.csv(file.path(folder,"reference.csv"),row.names=1,check.names=FALSE))
  mix <- as.matrix(read.csv(file.path(folder,"mixtures.csv"),row.names=1,check.names=FALSE))
  # GEP input: preserve the exact smoothed donor-balanced reference of other methods.
  prism <- new.prism(reference=ref,input.type="GEP",cell.type.labels=rownames(ref),
                     cell.state.labels=rownames(ref),key=NULL,mixture=mix,
                     outlier.cut=1,outlier.fraction=1,pseudo.min=1e-8)
  stopifnot(ncol(prism@mixture)==ncol(mix))
  result <- run.prism(prism,n.cores=2,update.gibbs=TRUE,
                      gibbs.control=list(chain.length=1000,burn.in=500,thinning=2,seed=4762,alpha=1))
  write.csv(get.fraction(result,which.theta="first",state.or.type="type"),file.path(folder,"theta_first.csv"))
  write.csv(get.fraction(result,which.theta="final",state.or.type="type"),file.path(folder,"theta_final.csv"))
  saveRDS(result,file.path(folder,"bayesprism.rds"))
  cat("Finished BayesPrism",grp,"\n")
}
writeLines(capture.output(sessionInfo()),file.path(base,"session_info.txt"))
