Code tests for S1 (21 Nov 2026), on seed 99, outside the registered seeds 1-10, at the reduced configuration
(n = 250,000, k = 4,096). Not registered experiments.

feasibility.txt    output of at_scale/s1_feasibility.py: the driven loop reproduces the library's train() bit for
                   bit (BF16), and the four variants epoch, epoch_own, iid, full run through the library's update().
                   Seen before the predictions of at_scale/s1_starvation.py were written.
s1_script_test/    output of at_scale/s1_starvation.py --profile reduced --seeds 99, run after its predictions
                   were written and before the registered run; copied unchanged from a temporary folder.
s1b_script_test/   output of at_scale/s1b_cold_start.py --profile reduced --seeds 99 --variants epoch warm
                   warm_lloyd, run after its predictions were written and before its registered run.
s1b_script_test_2/ the same for the variant epoch alone, after the descriptive table by starting cell size
                   was added. Both copied unchanged from a temporary folder.
