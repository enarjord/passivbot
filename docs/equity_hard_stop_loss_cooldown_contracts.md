# HSL cooldown contract

Flattening a RED-qualified episode fixes its cooldown deadline at the flatten
timestamp plus the configured duration. Routine history pruning and later flat
observations preserve that deadline. Renewed exposure clears cooldown.

See [HSL episode lifecycle](equity_hard_stop_loss.md) and the
[canonical feature contract](ai/features/equity_hard_stop_loss.md). The retired
position-during-cooldown policy, tier overlays and terminal threshold do not apply.
