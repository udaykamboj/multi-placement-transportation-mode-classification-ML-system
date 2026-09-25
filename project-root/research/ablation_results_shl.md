# SHL-2026 ablation results

| run | train | val | seed | cw | channels | ep | acc | bal | bike_f1 | car_f1 |
|------|---|---|---|---|---|---|---|---|---|---|
| shl_all_noweight | Bag,Hand,Hips | Torso | 42 | False | all | 20 | 0.450 | 0.386 | 0.180 | 0.291 |
| shl_all_cw_seed7 | Bag,Hand,Hips | Torso | 7 | True | all | 20 | 0.405 | 0.392 | 0.233 | 0.234 |
| shl_val_Hand | Bag,Hips,Torso | Hand | 42 | True | all | 20 | 0.418 | 0.376 | 0.334 | 0.427 |
| shl_chan_accgyr | Bag,Hand,Hips | Torso | 42 | True | lacc,gyr | 17 | 0.450 | 0.443 | 0.449 | 0.549 |
| shl_chan_acc | Bag,Hand,Hips | Torso | 42 | True | lacc | 15 | 0.341 | 0.319 | 0.249 | 0.384 |
| shl_chan_gyr | Bag,Hand,Hips | Torso | 42 | True | gyr | 20 | 0.534 | 0.469 | 0.673 | 0.641 |
| shl_chan_mag | Bag,Hand,Hips | Torso | 42 | True | mag | 20 | 0.259 | 0.184 | 0.005 | 0.001 |
| shl_two_place | Bag,Hand | Torso | 42 | True | all | 15 | 0.415 | 0.364 | 0.176 | 0.131 |
