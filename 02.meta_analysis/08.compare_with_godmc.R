library(readr)
library(dplyr)
library(tidyr)
library(meffil)

args <- commandArgs(T)
start_chunk <- args[1]
end_chunk <- agrs[2]

cpgname <- list()
for (cpg_chunk in c(start_chunk:end_chunk)){
	cpgname[[cpg_chunk]] <- read_delim(paste0("InputData/DNAm/allCpGs_chunk", cpg_chunk), delim="\t")
}
cpglist <- bind_rows(cpgname)

annots450k <- meffil.get.features("450k")
retained_cpg <- annots450k %>% filter(epic==TRUE & epic2==TRUE) %>% filter(name %in% cpglist$ID)

godmc_title <- read_delim("GoDMC1/title")
godmc1 <- read_delim("GoDMC1/assoc_meta_all_clumped_cpgs_450k_epic_epic2.csv", col_names=colnames(godmc_title))
godmc1 <- godmc1[grep("SNP", godmc1$snp),]
godmc1 <- godmc1 %>% mutate(SNP = gsub("chr","",gsub(":SNP","",snp)))
godmc1$A1 <- godmc1$allele1
godmc1$A2 <- godmc1$allele2
godmc1$A1[godmc1$allele1 > godmc1$allele2] <- godmc1$allele2[godmc1$allele1 > godmc1$allele2] 
godmc1$A2[godmc1$allele1 > godmc1$allele2] <- godmc1$allele1[godmc1$allele1 > godmc1$allele2]
godmc1$beta_a1[godmc1$allele1 != godmc1$A1] <- -1 * godmc1$beta_a1[godmc1$allele1 != godmc1$A1] # assign allele with lower alphabetical order to EA

godmc1 <- godmc1 %>% mutate(snp_cpg_pair = paste(SNP, A1, A2, cpg, sep="_")) %>% filter(cpg %in% retained_cpg$name)
godmc1_cis <- godmc1 %>% filter(cistrans == TRUE)
godmc1_trans <- godmc1 %>% filter(cistrans == FALSE)

hase <- list()
for (cpg_chunk in c(start_chunk:end_chunk)){
	filename = paste0("./results/meta_analysis_cpg_chunk", cpg_chunk, "/cpg_chunk_", cpg_chunk, "_meta_results_100_genetic_chunks_combine_t4.42.csv")
	hase[[cpg_chunk]] <- read_delim(filename)
}

hase_out <- bind_rows(hase) %>% filter(cpg %in% retained_cpg$name) %>% mutate(pair = paste0(ID, "_", cpg))
hase_out$beta[hase_out$effect_allele > hase_out$non_effect_allele] <- -1 * hase_out$beta[hase_out$effect_allele > hase_out$non_effect_allele] # assign allele with lower alphabetical order to EA
hase_out_cis <- hase_out %>% filter(category == "Cis" & pvalue < 1e-8)
hase_out_trans <- hase_out %>% filter(category != "Cis" & pvalue < 1e-14)

cis_overlap_cpg <- intersect(hase_out_cis$cpg, godmc1_cis$cpg) %>% unique()
cis_overlap_asso <- intersect(hase_out_cis$pair, godmc1_cis$snp_cpg_pair) %>% unique()
trans_overlap_cpg <- intersect(hase_out_trans$cpg, godmc1_trans$cpg) %>% unique()
trans_overlap_asso <- intersect(hase_out_trans$pair, godmc1_trans$snp_cpg_pair) %>% unique()

length(unique(godmc1_cis$cpg))
length(unique(godmc1_trans$cpg))
length(unique(hase_out_cis$cpg))
length(unique(hase_out_trans$cpg))
length(cis_overlap_cpg)
length(cis_overlap_asso)
length(trans_overlap_asso)
length(trans_overlap_cpg)

## compare pvalue / effect direction
cis_df <- rbind(godmc1_cis %>% filter(snp_cpg_pair %in% cis_overlap_asso) %>% 
			mutate(pair = snp_cpg_pair, beta = beta_a1, ds = "GoDMC1") %>% dplyr::select(pair, beta, pval, ds),
		hase_out_cis %>% filter(pair %in% cis_overlap_asso) %>% 
			mutate(pval = pvalue, ds = "GoDMC2(HASE)") %>% dplyr::select(pair, beta, pval, ds))
cis_df1 <- cis_df %>% pivot_wider(id_cols = pair, names_from = ds, values_from = c(pval, beta), names_glue = "{.value}_{ds}")

trans_df <- rbind(godmc1_trans %>% filter(snp_cpg_pair %in% trans_overlap_asso) %>%
                        mutate(pair = snp_cpg_pair, beta = beta_a1, ds = "GoDMC1") %>% dplyr::select(pair, beta, pval, ds),
                hase_out_trans %>% filter(pair %in% trans_overlap_asso) %>%
                        mutate(pval = pvalue, ds = "GoDMC2(HASE)") %>% dplyr::select(pair, beta, pval, ds))
trans_df1 <- trans_df %>% pivot_wider(id_cols = pair, names_from = ds, values_from = c(pval, beta), names_glue = "{.value}_{ds}")

p1 <- ggplot(cis_df1, aes(x = -log10(pval_GoDMC1), y = -log10(`pval_GoDMC2(HASE)`))) + geom_point() + xlab("-log10(Pvalue(GoDMC1))") + ylab("-log10(Pvalue (GoDMC2))") + ggpubr::theme_pubr()
p2 <- ggplot(trans_df1, aes(x = -log10(pval_GoDMC1), y = -log10(`pval_GoDMC2(HASE)`))) + geom_point() + xlab("-log10(Pvalue(GoDMC1))") + ylab("-log10(Pvalue (GoDMC2))") + ggpubr::theme_pubr()
p3 <- ggplot(cis_df1, aes(x = beta_GoDMC1, y = `beta_GoDMC2(HASE)`)) + geom_point() + xlab("Beta(GoDMC1)") + ylab("Beta(GoDMC2)") + ggpubr::theme_pubr()
p4 <- ggplot(trans_df1, aes(x = beta_GoDMC1, y = `beta_GoDMC2(HASE)`)) + geom_point() + xlab("Beta(GoDMC1)") + ylab("Beta(GoDMC2)") + ggpubr::theme_pubr()

pdf("Comparison_GoDMC1_HASE.pdf", width=9, height=9)
ggpubr::ggarrange(p1,p2,p3,p4,ncol=2)
dev.off()
