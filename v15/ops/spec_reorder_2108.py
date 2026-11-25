"""SV bank jobs first (short; they unblock the SV r3/r4 Stage 2b arms). Scheduling only."""
PRIO = [f"banks2-sv-{r}" for r in ("r3", "r4", "paper", "r1", "r2")]
