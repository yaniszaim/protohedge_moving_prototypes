"""Queue order of STAGE_LOG 2026-11-14 14:16 (scheduling only)."""
S = "mov-s0.1"
PRIO = [
    # 1. Gate 1 SV
    "arm-sv-r1-plain-kmeans-k100-fix",
    "arm-sv-r2-plain-kmeans-k50-fix",
    "arm-sv-r2-plain-kmeans-k100-fix",
    # 2. evaluations of the Stage 0 K=100 fits (efficiency comparator at Gate 2)
    "arm-bs-r3-plain-kmeans-k100-fix",
    "arm-bs-r4-plain-kmeans-k100-fix",
    # 3. BS primary r3, r4
    "arm-bs-r3-plain-kmeans-k50-fix",
    f"arm-bs-r3-plain-kmeans-k50-{S}",
    "arm-bs-r4-plain-kmeans-k50-fix",
    f"arm-bs-r4-plain-kmeans-k50-{S}",
    # 4. K=30 r2 moving, W4 BS, random K=50 fixed
    f"arm-bs-r2-plain-kmeans-k30-{S}",
    "arm-bs-r2-plain-random-k30-fix",
] + [f"arm-bs-{r}-plain-random-k30-{S}" for r in ("paper", "r1", "r2")] \
  + [f"arm-bs-{r}-plain-random-k50-fix" for r in ("paper", "r1", "r2")] \
  + [f"arm-bs-{r}-plain-kmeans-k10-{S}" for r in ("paper", "r1", "r2")]   # 5. moving K=10 x3
