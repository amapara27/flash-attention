# FlashAttention-2 from scratch - common tasks. `make help` lists them.
PY        ?= .venv/bin/python
BENCH     := benchmarks
export TORCH_CUDA_ARCH_LIST ?= 8.6

.PHONY: help ext test fixtures build gate sdpa compare models sweep profile profile-full summarize analysis charts diagrams all clean

help:            ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 14

ext:             ## build + install the fa2 PyTorch extension (kernels/fa2.cuh)
	PATH=$(dir $(abspath $(PY))):$$PATH uv pip install --python $(PY) --no-build-isolation -e python

test: ext        ## pytest suite, if present locally (tests/ isn't published)
	@if [ -d tests ]; then $(PY) -m pytest tests -q; else echo "no tests/ directory - skipping"; fi

fixtures:        ## PyTorch test cases -> fp64 CPU references for the stage harness
	cd reference && ../$(PY) dump_trace.py
	bash $(BENCH)/make_fixtures.sh

build:           ## one bench binary per optimisation stage
	bash $(BENCH)/build_all.sh

gate: build      ## correctness gate: every stage x workload x tile
	cd $(BENCH) && python3 run_gate.py

sdpa:            ## PyTorch SDPA (FA2 backend) on the ladder workloads
	cd $(BENCH) && ../$(PY) sdpa_baseline.py

compare: ext     ## fa2 vs SDPA, same process: head dim x dtype x causal x N
	cd $(BENCH) && ../$(PY) compare_sdpa.py

models: ext      ## fa2 vs SDPA at GPT-2 small and Llama-2 7B attention shapes
	cd $(BENCH) && ../$(PY) model_shapes.py

sweep: ext       ## fa2 vs SDPA vs naive PyTorch, N = 512 ... 32k (time + memory)
	cd $(BENCH) && ../$(PY) n_sweep.py

profile: gate    ## Nsight Compute + wall time for every passing config (hours)
	cd $(BENCH) && python3 run_ncu.py

profile-full:    ## full Nsight Compute reports (every GUI panel) for the stages the docs screenshot
	cd $(BENCH) && python3 ncu_full.py

summarize:       ## results/raw -> results/summary.csv
	cd $(BENCH) && python3 summarize.py

analysis:        ## % of peak and precision tables
	cd $(BENCH) && python3 analysis.py

charts:          ## all charts, light + dark
	cd $(BENCH) && ../$(PY) make_charts.py

diagrams:        ## README diagrams (SVG)
	python3 assets/diagrams/make_diagrams.py

all:             ## everything, from scratch, with environment capture and clock telemetry (~3-4 h)
	bash $(BENCH)/run_all.sh

clean:           ## remove build outputs (keeps results/)
	rm -rf $(BENCH)/bin python/build python/*.egg-info python/fa2/*.so
