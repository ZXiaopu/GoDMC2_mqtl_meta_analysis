library(dplyr)
library(tidyr)
library(purrr)
library(readr)
library(data.table)

cohort_list <- fread("module_04_cohort_list_26cohorts", header=F)

cpg_files <- paste0("../../03results/", cohort_list$V1, "_03/03/methylation_summary.RData")
load_cpg <- function(x){
    load(x)
    df <- meth_summary %>% mutate(filename=x)
    return(df)
}

cpg_df <- map_df(cpg_files, function(x) load_cpg(x))
n_cohort <- cpg_df %>% group_by(cpg) %>% tally()
cpg_remove1 <- n_cohort %>% filter(n<3)

genotype_files <- paste0("../../02results/", cohort_list$V1, "_02/02/data.allele_codes.gz")
genotype_df <- map_df(genotype_files, function(x) read_delim(x) %>% mutate(filename=x))

n_cohort1 <- genotype_df %>% group_by(SNP) %>% tally()
snp_remove1 <- n_cohort1 %>% filter(n<3)

write.table(cpg_remove1, "CpG_remove_cohort_less_than_3.csv", col=T, row=F, sep="\t", quote=F)
write.table(snp_remove1, "SNP_remove_cohort_less_than_3.csv", col=T, row=F, sep="\t", quote=F)
