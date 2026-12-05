# Recorded Capstone results

The recording cutoff is 4 December 2026.

| Evaluation | Result |
| --- | --- |
| Recovery corpus | 200 training episodes (9,945 frames) and 20 validation episodes (977 frames) with disjoint geometry |
| Recovery checkpoint selection | At 1,000, 3,000 and 6,000 updates, validation success was 1/8, 3/8 and 2/8 with imitation loss 0.3557, 0.4333 and 0.3746 |
| Frozen held-out Gazebo test | 3/40 autonomous successes, 32 timeouts, five interventions, zero contacts |
| Privileged matched AutoTeacher | 40/40 accepted simulator trials |
| Formal RTX 3070 timing | 4,634 model replies. Request-to-reply P50 / P95 / P99 of 117.1 / 129.1 / 133.0 ms |
| Separate nominal Gazebo chassis tracking | Open loop 6/10, PD 10/10 and PID 10/10. Worst PID terminal position and heading errors 1.97 cm and 2.22 degrees |
| Physical Chair Shadow | 221/227 timely, GPU P50 115.0 ms, P95 123.9 ms, zero applied nonzero commands. Later short diagnostic 56/57, GPU P95 122.0 ms |
| Isolated Door and Chair production chain | 19.92 s and 19.90 s between the first and last nonzero publication with locally isolated sensor fixtures |
| Native read-only M1 sensor and recording check | 248 compressed frames at 12.40 Hz in 20 s, RGB maximum gap 91.05 ms, RF2O maximum gap 200.65 ms, and 400/400 qualified feedback checks |
| Physical VLA or chassis tuning | Two Chair attempts ended before command publication. Independent wheel-speed readback, physical PID tuning, moving-stop acceptance and physical navigation remain pending |

The frozen model succeeded twice on sofa and once on trash bin. Chair and table had zero formal successes. The final presentation's sofa video is a selected 600-update development result. The trash-bin clip is a held-out success from the frozen 3,000-update model. All four fixed-layout language-switching trials timed out.

The final manuscript and presentation agree on the corpus, 3/40 successes, zero contacts, 221/227 timely Shadow predictions, rounded 124 ms GPU P95, and approximately 20 s isolated tests. An exact case list for the slide's 7/7 separate PID check was not identified in the final evidence review. The manuscript uses the traceable nominal 10/10 PID result from the 30-trial comparison. The native sensor results postdate the milestone shown on the slide. Cross-host clock offset and stationary RF2O noise remain transfer limitations.

The repository includes source, synthetic scene geometry, weight hashes and aggregate results. The authorized capstone archive retains trained weights, raw captures and videos.
