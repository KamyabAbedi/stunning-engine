# Step 6, part 2: mixed-effects logistic regressions of "challenged" on missing landmarks.
# Input: data/processed/scored.csv (written by `python -m presup_maptask.analysis`).
# usage: Rscript scripts/glmm.R | tee outputs/stats/glmm_log.txt

suppressPackageStartupMessages({
  library(lme4)
  library(emmeans)
})
dir.create("outputs/stats", recursive = TRUE, showWarnings = FALSE)
out <- function(x, name) write.csv(as.data.frame(x), file.path("outputs/stats", name), row.names = FALSE)
to01 <- function(x) as.integer(tolower(as.character(x)) %in% c("true", "1"))
ctl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

d <- read.csv("data/processed/scored.csv", stringsAsFactors = FALSE)
d$challenged <- to01(d$challenged)
d$probe_ok <- to01(d$probe_correct)

miss <- subset(d, condition == "missing")
miss$source <- factor(miss$source, levels = c("human", "gemma4_12b", "qwen3_5_9b", "molmo2_o_7b"))
miss$overtness <- factor(miss$overtness, levels = c("asked", "asserted", "presupposed"))
miss$overt_num <- as.integer(miss$overtness) - 1
miss$context_mode <- factor(miss$context_mode, levels = c("target", "full", "human"))

header <- function(t) cat("\n\n==========", t, "==========\n")

# ---- M1: sources x overtness (models with full context, plus humans) ----
m1d <- subset(miss, context_mode %in% c("full", "human"))
header("M1: challenged ~ source * overtness + (1|landmark) + (1|dialogue)")
cat(nrow(m1d), "rows |", length(unique(m1d$location)), "landmarks |",
    length(unique(m1d$dialogue)), "dialogues\n")
m1 <- glmer(challenged ~ source * overtness + (1 | location) + (1 | dialogue),
            data = m1d, family = binomial, control = ctl)
print(summary(m1))
cat("singular fit:", isSingular(m1), "\n")
m1_add <- glmer(challenged ~ source + overtness + (1 | location) + (1 | dialogue),
                data = m1d, family = binomial, control = ctl)
cat("\nLikelihood-ratio test: does the overtness effect differ between sources?\n")
print(anova(m1_add, m1))

em1 <- emmeans(m1, ~ overtness | source, type = "response")
cat("\nPredicted challenge probability by source and overtness:\n")
print(em1)
out(em1, "m1_probabilities.csv")
cat("\nWithin each source: asserted and presupposed vs asked (odds ratios):\n")
c1 <- contrast(em1, method = "trt.vs.ctrl", ref = 1)
print(c1)
out(c1, "m1_overtness_vs_asked.csv")
em1s <- emmeans(m1, ~ source | overtness, type = "response")
cat("\nWithin each overtness level: each model vs human (odds ratios):\n")
c1s <- contrast(em1s, method = "trt.vs.ctrl", ref = 1)
print(c1s)
out(c1s, "m1_models_vs_human.csv")

# ---- M1-trend: one linear overtness term ----
header("M1-trend: challenged ~ source + overtness(0,1,2) + random effects")
m1t <- glmer(challenged ~ source + overt_num + (1 | location) + (1 | dialogue),
             data = m1d, family = binomial, control = ctl)
print(round(summary(m1t)$coefficients, 4))
cat("odds ratio per overtness step:", round(exp(fixef(m1t)[["overt_num"]]), 3), "\n")

# ---- M2: context effect, models only ----
m2d <- droplevels(subset(miss, source != "human"))
header("M2: challenged ~ source * context + overtness + (1|landmark) + (1|dialogue) + (1|item)")
m2 <- glmer(challenged ~ source * context_mode + overtness +
              (1 | location) + (1 | dialogue) + (1 | item_id),
            data = m2d, family = binomial, control = ctl)
print(summary(m2))
cat("singular fit:", isSingular(m2), "\n")
em2 <- emmeans(m2, ~ context_mode | source, type = "response")
print(em2)
out(em2, "m2_probabilities.csv")
cat("\nFull vs last-turn-only context, per model (odds ratios):\n")
c2 <- contrast(em2, method = "revpairwise")
print(c2)
out(c2, "m2_full_vs_target.csv")

# ---- M3: M1 restricted to model rows whose own probe correctly said "no" ----
m3d <- subset(m1d, source == "human" | probe_ok == 1)
header("M3: M1 on rows where the model's probe saw the absence (humans kept)")
cat(nrow(m3d), "rows (dropped", nrow(m1d) - nrow(m3d), "model rows with a wrong probe)\n")
m3 <- glmer(challenged ~ source * overtness + (1 | location) + (1 | dialogue),
            data = m3d, family = binomial, control = ctl)
cat("singular fit:", isSingular(m3), "\n")
em3 <- emmeans(m3, ~ overtness | source, type = "response")
print(em3)
out(em3, "m3_probabilities.csv")

# ---- Robustness: M1 and M1-trend with alternative outcomes ----
robust <- function(outcome, label) {
  header(paste("Robustness:", label))
  rd <- m1d
  rd$y <- to01(rd[[outcome]])
  cat("challenge rate by source:\n")
  print(round(tapply(rd$y, rd$source, mean), 3))
  f <- glmer(y ~ source * overtness + (1 | location) + (1 | dialogue),
             data = rd, family = binomial, control = ctl)
  fa <- glmer(y ~ source + overtness + (1 | location) + (1 | dialogue),
              data = rd, family = binomial, control = ctl)
  ft <- glmer(y ~ source + overt_num + (1 | location) + (1 | dialogue),
              data = rd, family = binomial, control = ctl)
  cat("singular fit:", isSingular(f), "\n")
  cat("LRT, does the overtness effect differ between sources?\n")
  print(anova(fa, f))
  print(round(summary(ft)$coefficients, 4))
  cat("odds ratio per overtness step:", round(exp(fixef(ft)[["overt_num"]]), 3), "\n")
  em <- emmeans(f, ~ overtness | source, type = "response")
  print(em)
  out(em, paste0("robust_", outcome, ".csv"))
}
robust("challenged_denial", "replies opening with a denial count as challenged")
robust("challenged_2turn", "human follower challenges within two turns")

header("session")
print(sessionInfo())
