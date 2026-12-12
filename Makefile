PY := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: run setup data bench smoke overfit train sample plot

run:
	bash run.sh

setup:
	bash setup.sh

data:
	$(PY) data.py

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
