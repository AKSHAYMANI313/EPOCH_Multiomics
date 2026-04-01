library(lipidr)

o_name="ML"
de_results=read.csv(paste0(o_name,"_lipid_enrichment.csv"))
de_results$istd <- FALSE
de_results$contrast <- o_name

set.seed(123)
enrich_results = lsea(de_results, rank.by = "logFC",nPermSimple = 100000)

enrich_results$leadingEdge<-sapply(enrich_results$leadingEdge, function(x) paste(x, collapse = ","))

write.csv(enrich_results,paste0(o_name,"_lsea_result.csv"))
