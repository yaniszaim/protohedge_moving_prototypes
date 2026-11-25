"""Queue order of STAGE_LOG 2026-11-14 17:5x (scheduling only): Gate 1 SV random check first, then every
remaining Gate 2 input for BS (primary r3/r4, MLP K=50, seed nulls) and the K=30 r2 arm the 17:43 rule reads."""
S = "mov-s0.1"
R5 = ("paper", "r1", "r2", "r3", "r4")
PRIO = [f"arm-sv-{r}-plain-random-k100-fix" for r in ("paper", "r1", "r2")] + [
    "arm-bs-r3-plain-kmeans-k100-fix",
    "arm-bs-r4-plain-kmeans-k100-fix",
    "arm-bs-r3-plain-kmeans-k50-fix",
    f"arm-bs-r3-plain-kmeans-k50-{S}",
    "arm-bs-r4-plain-kmeans-k50-fix",
    f"arm-bs-r4-plain-kmeans-k50-{S}",
    f"arm-bs-r2-plain-kmeans-k30-{S}",
] + [f"arm-bs-{r}-mlp-kmeans-k50-fix" for r in R5] \
  + [f"arm-bs-{r}-mlp-kmeans-k50-{S}" for r in R5] \
  + [f"arm-bs-{r}-plain-kmeans-k50-fix-null" for r in R5]
