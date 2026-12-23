# Unblind Map and Evidence Index (`UNBLIND_MAP_AND_EVIDENCE_INDEX`)

> 1-to-1 reconciliation map binding every `sample_id` and `content_checksum` in `BLIND_REVIEW_PACK.json/.md` back to exact code version, experiment, arm/strategy, trigger, temperature, and real API call record.

| `sample_id` | `checksum` | Experiment | Arm / Strategy | Record ID | Trigger | Temp | Status | Model / LoRA | Tokens | Latency (s) |
|---|---|---|---|---|---|---:|---|---|---:|---:|
| `BR-001` | `550b0aa9104c6a80` | `item10_three_conditions` | `C1_minimal_raw|T=0.6` | `F14_en_bicycle_tire` | `forced_diagnostic_item10` | `0.6` | `budget_deferred_within_hourly_cap` | `unknown / unknown` | `0` | `0.0` |
| `BR-002` | `247a61a0928d5ebc` | `item10_three_conditions` | `C1_minimal_raw|T=0.0` | `F19_zh_water_filter` | `forced_diagnostic_item10` | `0.0` | `executed` | `01-ai/Yi-1.5-9B / v18` | `156` | `6.446` |
| `BR-003` | `4167bc9ed232b32e` | `item10_three_conditions` | `C2_r11_self_note|T=0.0` | `F19_zh_water_filter` | `forced_diagnostic_item10` | `0.0` | `executed` | `01-ai/Yi-1.5-9B / v18` | `210` | `8.369` |
| `BR-004` | `772146ed3178874e` | `item10_three_conditions` | `C3_ablated_key_experience|T=0.0` | `F19_zh_water_filter` | `forced_diagnostic_item10` | `0.0` | `executed` | `01-ai/Yi-1.5-9B / v18` | `112` | `5.491` |
| `BR-005` | `66ffc60aaa0ff5e8` | `ubuntu_live_replica_natural_trace` | `policy_C_h_entity|ubuntu_replica_trace_1_tick_196_candidate_idea_recorded` | `ubuntu_live_tick_196` | `internal_state_only_trigger` | `0.35` | `executed` | `01-ai/Yi-1.5-9B / v18` | `219` | `11.337` |
| `BR-006` | `08cc5de63dbbd51f` | `item11_revisit_old_removed_ablation` | `old_material_removed_new_only|T=0.0` | `F19_zh_water_filter_followup_only` | `forced_diagnostic_item11` | `0.0` | `executed` | `01-ai/Yi-1.5-9B / v18` | `73` | `8.967` |
| `BR-007` | `cb9cbc93280fabdd` | `item12_open_delegation` | `open_tool_channel|T=0.0` | `D01_zh_battery_fade_calc` | `forced_diagnostic_item12` | `0.0` | `budget_deferred_within_hourly_cap` | `unknown / unknown` | `0` | `0.0` |
| `BR-008` | `e818869465391fec` | `ubuntu_live_replica_natural_trace` | `policy_C_h_entity|ubuntu_replica_trace_2_tick_204_duplicate_suppressed` | `ubuntu_live_tick_204` | `internal_state_only_trigger` | `0.35` | `executed` | `01-ai/Yi-1.5-9B / v18` | `206` | `11.212` |
