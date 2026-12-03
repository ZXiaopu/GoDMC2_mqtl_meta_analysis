library(arrow)

library(dplyr)
library(tidyr)
library(purrr)
library(data.table)
library(stringr)

args <- commandArgs(T)
cpg_chunk <- args[1]

# observe CpG list
epic1_annot <- fread("CpG_QC/MethylationEPIC_v-1-0_B4_Illumina.csv") %>%
		mutate(loc = paste(CHR,MAPINFO,sep=":"), chr_cpg=CHR, pos_cpg=MAPINFO) %>% 
		dplyr::select(Name, chr_cpg, pos_cpg, loc) %>% na.omit()
epic2_annot <- fread("CpG_QC/EPIC-8v2-0_A2_Illumina.csv") %>%
		mutate(loc = paste(CHR_37, MAPINFO_37, sep=":"), chr_cpg=CHR_37, pos_cpg=MAPINFO_37) %>% 
		dplyr::select(Name, chr_cpg, pos_cpg, loc) %>% na.omit()

annots <- rbind(epic1_annot, epic2_annot) %>% unique()
repeatCpG <- annots %>% group_by(Name) %>% tally() %>% filter(n==2) # 370
annots <- annots %>% filter(!Name %in% repeatCpG$Name) %>% filter(loc != "0:0") # 1067621 CpGs

setwd(paste0("results/meta_analysis_cpg_chunk",cpg_chunk))

res <- list()
for (genetic_chunk in c(1:100)){
	res_path = paste0("meta_analysis_cpg_chunk", cpg_chunk, "_genetic_chunk", genetic_chunk, "_26cohorts/meta/snpid_output")
	files = list.files(path = res_path, full.name=T)
	o <- map_df(files, function(x) read_parquet(x) %>% mutate(filename = gsub(res_path,"",x)))
	o$cpg <- gsub(paste0("_genetic_chunk",genetic_chunk,"_26cohorts.parquet"),"",
		      gsub("/phenotype=", "", o$filename))
	o <- o %>% dplyr::select(-filename)
	res[[genetic_chunk]] <- o
}
output <- bind_rows(res) %>% filter(cpg %in% annots$Name)

cpglist <- unique(output$cpg)
message(paste0(length(cpglist)," CpGs are included in the summary statistics"))

process_all_cis_trans <- function(output, cpglist, annots) {
  df <- output %>% filter(cpg %in% cpglist)
  
  annots_sub <- annots %>% dplyr::select(Name, chr_cpg, pos_cpg)
  df <- df %>% left_join(annots_sub, by = c("cpg" = "Name"), suffix = c("", "_annot"))
  
  parts <- str_split_fixed(df$ID, "[:_]", 4)
  df$chr_snp <- parts[, 1]
  df$pos_snp <- as.numeric(parts[, 2])
  
  diff_pos <- abs(df$pos_snp - df$pos_cpg)
  same_chr <- df$chr_snp == df$chr_cpg
  
  df <- df %>% mutate(category = case_when(
        	!same_chr ~ "inter-trans",
        	same_chr & diff_pos > 1e6 ~ "1Mbp_intra-trans",
        	same_chr & diff_pos <= 2e6 ~ "2Mbp_cis",
        	same_chr & diff_pos <= 1e6 ~ "1Mbp_cis")) %>% 
	dplyr::select(-variant_index, -chr_cpg, -pos_cpg, -chr_snp, -pos_snp)
  
  return(df)
}

meta_res_df <- process_all_cis_trans(output, cpglist, annots)
write.table(meta_res_df, paste0("cpg_chunk_", cpg_chunk, "_meta_results_100_genetic_chunks_combine_t4.42.csv"), col=T, row=F, sep=",", quote=F)

message(paste0("All summary statistics of cpg chunk ", cpg_chunk, " have been aggregated."))
