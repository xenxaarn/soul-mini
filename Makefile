PY := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: setup bench smoke overfit train sample plot day1 day2 day3 day4 day5 day6 day7

setup:
	bash setup.sh

bench:
	$(PY) bench.py

smoke:
	$(PY) train.py --smoke

overfit:
	$(PY) train.py --overfit-one-batch

train:
	$(PY) train.py --max-steps 5000

sample:
	$(PY) generate.py --ckpt checkpoints/best.pt --prompt "ROMEO:"

plot:
	$(PY) plot_loss.py

# Day 1: environment, CPU calibration, dataset check.
day1: setup
	$(PY) bench.py
	$(PY) data.py

# Day 2: prove the pipeline works (smoke + memorization test).
day2: smoke overfit

# Day 3: first real 250-step run from random init.
day3:
	$(PY) train.py --max-steps 250

# Day 4: continue to 1,000 steps.
day4:
	$(PY) train.py --max-steps 1000 --resume
	$(PY) plot_loss.py

# Day 5: continue to 2,500 steps (stretch: swap in TinyStories-style text).
day5:
	$(PY) train.py --max-steps 2500 --resume
	$(PY) plot_loss.py

# Day 6: finish the 5,000-step run.
day6:
	$(PY) train.py --max-steps 5000 --resume
	$(PY) plot_loss.py

# Day 7: sample, compare checkpoints, inspect the loss curve.
day7:
	$(PY) generate.py --ckpt checkpoints/best.pt --prompt "ROMEO:" --max-new-tokens 500
	$(PY) plot_loss.py
