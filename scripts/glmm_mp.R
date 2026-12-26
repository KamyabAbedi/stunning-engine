# Minimal pairs: does the form of the giver's turn change challenges, within the same item?
# Input: data/processed/scored_mp.csv (scripts/analyze_mp.py).
# usage: Rscript scripts/glmm_mp.R | tee outputs/stats/glmm_mp_log.txt

suppressPackageStartupMessages({
  library(lme4)
  library(emmeans)
})
dir.create("outputs/stats", recursive = TRUE, showWarnings = FALSE)
out <- function(x, name) write.csv(as.data.frame(x), file.path("outputs/stats", name), row.names = FALSE)
to01 <- function(x) as.integer(tolower(as.character(x)) %in% c("true", "1"))
ctl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

d <- read.csv("data/processed/scored_mp.csv", stringsAsFactors = FALSE)
d$y <- to01(d$challenged)
d$form <- factor(d$form, levels = c("asked", "asserted", "presupposed"))
d$condition <- factor(d$condition, levels = c("control", "missing"))
d$source <- factor(d$source, levels = c("gemma4_12b", "qwen3_5_9b", "molmo2_o_7b"))
cat(nrow(d), "rows |", length(unique(d$item_id)), "items\n")

m <- glmer(y ~ form * condition * source + (1 | item_id) + (1 | location) + (1 | dialogue),
           data = d, family = binomial, control = ctl)
cat("singular fit:", isSingular(m), "\n")
print(summary(m)$coefficients)

em <- emmeans(m, ~ form | condition + source, type = "response")
cat("\nPredicted challenge probability:\n")
print(em)
out(em, "mp_probabilities.csv")

cat("\nWithin each model and condition: asserted and presupposed vs asked (odds ratios):\n")
c1 <- contrast(em, method = "trt.vs.ctrl", ref = 1)
print(c1)
out(c1, "mp_form_vs_asked.csv")

cat("\nDoes the form effect differ by model (missing items only)?\n")
dm <- droplevels(subset(d, condition == "missing"))
full <- glmer(y ~ form * source + (1 | item_id) + (1 | location) + (1 | dialogue),
              data = dm, family = binomial, control = ctl)
add <- glmer(y ~ form + source + (1 | item_id) + (1 | location) + (1 | dialogue),
             data = dm, family = binomial, control = ctl)
print(anova(add, full))

print(sessionInfo())
