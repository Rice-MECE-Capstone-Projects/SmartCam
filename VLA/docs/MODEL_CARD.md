# SmolVLA checkpoints

The RTX 3070 workstation used BF16, batch size one and a 16-action chunk with single-step execution. The Indoor recovery run froze the vision-language backbone and trained the action expert and projections. Scene-disjoint closed-loop validation selected the 3,000-update checkpoint before the formal test. DoorNav uses its separate 6,000-update model. Both packs require the original preprocessing and action normalization files. Integrity manifests beside the deployment package pin those files and the weight digests.

Inputs are 320×240 RGB, an English task, and measured forward speed and yaw rate. The outputs encode forward speed and yaw rate in SI units after denormalization. The frozen Indoor model passed 3/40 held-out simulated tests. Physical read-only and isolated control results are listed in [the results record](RESULTS.md). Transfer to physical closed-loop actuation remains unqualified.
