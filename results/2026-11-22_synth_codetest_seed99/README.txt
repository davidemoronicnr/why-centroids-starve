First attempt of the code test of at_scale/s4_synthetic_window.py (22 Nov 2026, 21:26, queued after S3). It stopped
at its first record with "TypeError: dict() got multiple values for keyword argument 'alpha0'": the record of
gpu_driver.run already holds alpha0 and B. Only meta.json was written; no run is stored. The script was fixed (the
driver's record first, with an assertion on alpha0 and B) and the code test is repeated into a new folder.
