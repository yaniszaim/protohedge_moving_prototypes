# Focused novelty review: moving ProtoHedge

Reviewed October 24, 2026. This is a targeted literature search, not a systematic review or proof that no relevant manuscript exists. No unpublished, unindexed, or inaccessible work can be ruled out.

## Answer to the actual research question

The focused search did **not identify a published or indexed preprint extension that specifically makes ProtoHedge's prototype locations trainable**. That is narrower than saying nobody has studied moving prototypes. The original [ProtoHedge paper, Section 3.2](https://www.doc.ic.ac.uk/~cg1710/pub/2025/icaif25lf.pdf) describes fixed representative training states alongside learned prototype actions and a learned comparison map. Its [released implementation](https://github.com/sonnets-project/protohedge) is the reference baseline.

The plausible gap is therefore: learn the locations of reference states for the hedging objective, control the effect of their motion, and establish when using the resulting policy improves on an equally trained fixed-prototype hedge without losing reference-based explanations. This is a legitimate candidate contribution, not yet an established performance result.

ProtoSAC is adjacent prototype-based continuous-control research, not an identified extension of ProtoHedge. It matters when defining the boundary of our claim, but the separate regime-conditioned general-RL project is **not** the subject of this repository or this review. The earlier indexed [ProtoSAC manuscript](https://openreview.net/pdf/a71c7b974bb2ff832cdd27ef59db33bf227c4459.pdf) was not fully accessible in the previous review; its detailed algorithm and publication status should not be asserted from that search alone.

## Relevant overlap, without changing the project

| Primary source | What it means for this project |
| --- | --- |
| [Li et al., AAAI 2018](https://ojs.aaai.org/index.php/AAAI/article/view/11771) | Prototype coordinates learned by gradients and proximity objectives already exist. Do not claim to invent trainable prototypes. |
| [Chen et al., ProtoPNet, NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/file/adf7ee2dcf142b0e11888e72b43fcb75-Paper.pdf) | Learned reference representations and matching prototypes back to training examples are established interpretability mechanisms. They do not establish hedging-risk improvement. |
| [Borzillo et al., Shared-PW-Net, 2023](https://ceur-ws.org/Vol-3518/paper1.pdf) | Trainable prototypes have also been used to explain RL policies. Our focus is direct hedging optimization and controlled movement, not generic prototype-based RL. |
| [Schulman et al., TRPO, ICML 2015](https://proceedings.mlr.press/v37/schulman15.html) | Behavior-sensitive step limits have precedent. A prototype-routing constraint is not TRPO and does not inherit its improvement argument. |
| [Learn then Test](https://arxiv.org/abs/2110.01052) and [Conformal Risk Control](https://arxiv.org/abs/2208.02814) | Calibration must target a defined risk under stated assumptions. A bound on unsafe choices does not automatically improve CVaR. |

An important hedging-specific neighbor is [Poddar, *Uncertainty-Aware Deep Hedging*, March 2026 preprint](https://arxiv.org/abs/2603.10137). It studies ensemble disagreement and CVaR-based blending between neural and classical hedges. It is not a moving-prototype method, but the general idea of using uncertainty to decide how much to trust a learned hedge already overlaps with prior work. Our proposed distinction is controlled movement inside an interpretable policy, fair fixed-versus-moving comparisons, and calibrated selection between those policies. The new plan includes simple market/disagreement selection baselines. We should not claim the first uncertainty-aware hedge or treat a preprint's reported results as independently reproduced here.

## What could be novel enough to defend

1. **A specific movement method:** an interpretable hedging policy with jointly limited routing/trade changes, and acceptance of the exact evaluated position update rather than a later unrelated step. Its usefulness needs comparison with simpler movement, strong static continuation, and equal-probe controls.
2. **A demonstrated mechanism:** evidence connecting bank size, policy sensitivity, market conditions, and training stability to movement's actual benefit. Four fresh seeds and a six-size curve are development tools, not novelty by themselves.
3. **An integrated deployment method:** a useful rule for choosing moving versus static hedges using information available before the decision. It must generalize beyond the same fitted pair, outperform simple selection baselines on a relevant tradeoff, and handle simulation uncertainty in the calibration target.

The defensible provisional wording is: "We study controlled, task-driven movement of ProtoHedge's reference states and conditional deployment of the resulting interpretable hedges." Add superiority or a safety guarantee only after the corresponding experiment or proof. Adding one parameter flag, reporting a favorable seed, or combining familiar techniques without a demonstrated benefit is not enough.

## Search scope and reproducibility

Queries included the following exact phrases and combinations, with unrestricted search and targeted arXiv, ACM, OpenReview, and PMLR searches:

- `"ProtoHedge" "moving"`
- `"ProtoHedge" "trainable prototypes"`
- `"ProtoHedge" "adaptive prototypes"`
- `"ProtoHedge" "prototype movement"`
- `"ProtoHedge" prototypes training extension`
- `"deep hedging" "prototype" "learnable"`
- `"hedging" "trainable prototypes"`
- `"hedging" "prototype locations"`
- `"hedging" "learned prototypes"`

The original ProtoHedge paper/code and the linked primary papers were used to distinguish direct overlap from general background. Search coverage and indexing are incomplete; recheck forward citations and newly posted manuscripts before submission. No conference acceptance or novelty guarantee follows from a search returning no direct match.

## Connection to the next run

See [V14_STUDY_PLAN.md](V14_STUDY_PLAN.md) for the new-versus-repeated table and exact five-part design. V13 already ran behavior limits, trial-based prototype masks, two sizes, and a context selector. V14 must not relabel these broad ideas as never tested. The new tests are the revised update mechanics, six-size matched curve, across-pair prediction, and label-aware deployment evaluation.
