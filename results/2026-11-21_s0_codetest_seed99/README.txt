Code tests of at_scale/s0_compare.py on seed 99, which is outside the registered seeds 0-4 (21 Nov 2026).
They were written to a temporary folder and copied here unchanged, because the docstring of s0_compare.py
quotes their numbers.

test1  variants ref, mirror, ref_norev, mirror_norev. Run before the variant ref_ulp and the criterion C2b
       existed; its result (mirror_norev equal to ref_norev to six digits, mirror 0.016 % and 0.038 % away
       from ref) is what led to at_scale/s0_trace.py and to adding them.
test2  variants ref, mirror, ref_ulp, ours, aligned, mirror-tail, lloyd25. Run after ref_ulp was added, to
       test the code. No setting was changed after it.
The seconds of test2 were taken while PyTorch was being installed on the same machine and mean nothing.
