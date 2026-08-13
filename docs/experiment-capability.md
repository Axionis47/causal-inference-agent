# Statistical capability qualification

The qualification record identifies a reusable statistical operation, its supported inputs, and the exact implementation and runtime that passed independent checks. The Design-to-Coding handoff uses the accepted scientific policy and fixed library lock. A later verifier can use the record as evidence where a candidate uses this exact operation. The verifier still checks the complete candidate and its wiring before live authorization.

Slice 2A covers complete uniform fixed-count randomization over 4 to 8 predeclared clusters, with at least two clusters per arm and at most 70 possible assignments. A pinned eligibility roster identifies the units to include. Their rows must already contain an outcome and a placebo value. The operation computes one mean per cluster, gives each cluster equal weight, and subtracts the control mean from the treated mean. It enumerates all allowed allocations and counts absolute statistics at least as extreme as the observed value for the two-sided Fisher sharp-null test. The placebo uses the same calculation on its own column.

This profile serves the equal-cluster effect and exact sharp-null inference under complete uniform fixed-count assignment. A defensible policy for another design goes through the same Coding handoff, and its complete candidate requires independent verification before live execution.

## Edge cases

| Case | Required behavior |
| --- | --- |
| The two arms have unequal cluster counts | Divide by the actual number of clusters in each arm and enumerate exactly the declared number assigned. |
| Units are unevenly distributed across clusters | Give each cluster equal weight. In the four-cluster witness the effect is 6. Person weighting would give 4. |
| An extra source row is absent from the pinned roster | Exclude it and attest the realized membership. Incorrectly admitting the extra row changes the four-cluster estimate to 26 while the Fisher tail count stays 2 out of 6. |
| A pinned unit is missing, appears twice, or belongs to an undeclared cluster | Decline the input and return no numerical receipt. Every declared cluster needs a valid eligible mean for both values. |
| Rows disagree about a cluster's original assignment, or the assigned count disagrees with the law | Decline the input. The operation applies the declared assignment law only after structural consistency checks. |
| The realized allocation also fits a different assignment law | Require complete uniform fixed-count assignment. Identical realized arm counts do not establish the law. |
| Decimal spellings differ or produce a tied statistic | Compute with exact rational values and include all tied absolute statistics in the numerator. |
| An eligible outcome or placebo value is missing or nonfinite | Decline the input before emitting a numerical receipt. |
| A request exceeds the worker's wire or numeric limits | Reject input over 64 MiB. Decimal strings may have at most 1,000 coefficient digits and exponent magnitude at most 1,000. |
| A valid placebo gap is +1 and its exact p-value is 1 | Preserve both numerical facts. A future policy with a one-unit placebo threshold can flag the gap independently of the p-value. |
| Implementation or runtime bytes change | Resolve qualification only for the exact recorded content identities. Changed bytes need their own proof. |

## Independent fixtures

The [known-answer fixtures](../tests/fixtures/experiment-qualification/known-answers.json) fix the acceptance outputs in advance. They include the 15 allowed shapes, the four-cluster weighting and cohort traps, an adverse placebo, the five-cluster unequal-arm witness, the 70-allocation case, and exact decimal ties. Qualification uses synthetic data.

The [bundled qualification record](../backend/analysis_run/qualifications/cluster_uniform_fixed_count_v1.json) contains the reviewed profile, all 39 expected and observed checks, and the exact operation, runtime, fixture, and verifier identities. The registry validates the record against its stored fingerprint, the operation bytes, the worker's Python runtime attestation, and the independently observed immutable Docker image ID. Code in a Run consumes the read-only record.

## Reproduce the qualification checks

Build the [fixed container](../docker/experiment.Dockerfile) and run the [independent verifier](../scripts/verify_experiment_capability.py) from the repository root.

```sh
docker build --network=none -t causal-experiment:verify -f docker/experiment.Dockerfile .
python -I scripts/verify_experiment_capability.py causal-experiment:verify --report /tmp/experiment-qualification.json
```

The verifier identifies the local image before running its fixed entry point in a non-root, read-only container with networking disabled. It compares exact point estimates, Fisher tail counts, cohort fingerprints, and expected typed rejections. The current record qualifies the tested Linux ARM64 image. A build with a different image ID needs its own reviewed qualification.

Slice 2A ends at the qualification record and the fixed runtime. They provide evidence for the later verification stage.
