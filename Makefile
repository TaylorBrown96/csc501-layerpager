# LayerPager build.
#
#   make            the pager (build/liblayerpager.so), the baselines' shims,
#                   the measurement tools and the component tests, into build/
#                   (needs llama.cpp's headers: run scripts/env/build_llama.sh first)
#   make figures        regenerate the summary CSVs, the success check and every
#                       plot (results/plots/, docs/report/figures/) from the
#                       committed results; no VM or model needed
#   make design-figure  the report's Figure 1 (docs/report/figure1_design.pdf, LaTeX)
#   make slides         docs/slides/LayerPager.pptx
#   make clean          remove build/
#
# figures/design-figure/slides need scripts/env/setup_docs.sh (LaTeX, and .venv/).

CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -std=gnu11
LDFLAGS ?= -pthread
BUILD   := build

.PHONY: all clean
all: $(BUILD)/uffd_check $(BUILD)/baseline_mmap

$(BUILD):
	mkdir -p $(BUILD)

# O_DIRECT reader test (#16)
all: $(BUILD)/lp_io_test
$(BUILD)/lp_io_test: src/tools/lp_io_test.c src/pager/lp_io.c src/pager/lp_io.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc/pager -o $@ src/tools/lp_io_test.c src/pager/lp_io.c $(LDFLAGS)

# LayerPager library sources, and the white-box test for lp_open/lp_close (#14)
PAGER_SRC := src/pager/layerpager.c src/pager/lp_fault.c src/pager/lp_gguf.c src/pager/lp_io.c src/pager/lp_policy.c src/pager/lp_prefetch.c
PAGER_HDR := src/pager/layerpager.h src/pager/lp_internal.h src/pager/lp_gguf.h src/pager/lp_io.h
all: $(BUILD)/lp_open_test
$(BUILD)/lp_open_test: src/tools/lp_open_test.c $(PAGER_SRC) $(PAGER_HDR) | $(BUILD)
	$(CC) $(CFLAGS) -Isrc/pager -o $@ src/tools/lp_open_test.c $(PAGER_SRC) $(LDFLAGS)

# Fault handler test (#15)
all: $(BUILD)/lp_fault_test
$(BUILD)/lp_fault_test: src/tools/lp_fault_test.c $(PAGER_SRC) $(PAGER_HDR) | $(BUILD)
	$(CC) $(CFLAGS) -Isrc/pager -o $@ src/tools/lp_fault_test.c $(PAGER_SRC) $(LDFLAGS)

# Layer tracking test (#18)
all: $(BUILD)/lp_layer_test
$(BUILD)/lp_layer_test: src/tools/lp_layer_test.c src/tools/lp_sim.h $(PAGER_SRC) $(PAGER_HDR) | $(BUILD)
	$(CC) $(CFLAGS) -Isrc/pager -o $@ src/tools/lp_layer_test.c $(PAGER_SRC) $(LDFLAGS)

# Residency policy test (#20)
all: $(BUILD)/lp_evict_test
$(BUILD)/lp_evict_test: src/tools/lp_evict_test.c src/tools/lp_sim.h $(PAGER_SRC) $(PAGER_HDR) | $(BUILD)
	$(CC) $(CFLAGS) -Isrc/pager -o $@ src/tools/lp_evict_test.c $(PAGER_SRC) $(LDFLAGS)

# Prefetch test (#19)
all: $(BUILD)/lp_prefetch_test
$(BUILD)/lp_prefetch_test: src/tools/lp_prefetch_test.c src/tools/lp_sim.h $(PAGER_SRC) $(PAGER_HDR) | $(BUILD)
	$(CC) $(CFLAGS) -Isrc/pager -o $@ src/tools/lp_prefetch_test.c $(PAGER_SRC) $(LDFLAGS)

# The LD_PRELOAD shim: the pager plus mmap/munmap/madvise interposition (#17)
all: $(BUILD)/liblayerpager.so
$(BUILD)/liblayerpager.so: src/pager/lp_shim.c $(PAGER_SRC) $(PAGER_HDR) | $(BUILD)
	$(CC) $(CFLAGS) -shared -fPIC -Isrc/pager -o $@ src/pager/lp_shim.c $(PAGER_SRC) -ldl $(LDFLAGS)

# Baseline 2: plain mmap plus MADV_SEQUENTIAL + MADV_WILLNEED, LD_PRELOAD shim (#8)
all: $(BUILD)/libmadvise_shim.so
$(BUILD)/libmadvise_shim.so: src/tools/madvise_shim.c src/pager/lp_gguf.c src/pager/lp_gguf.h | $(BUILD)
	$(CC) $(CFLAGS) -shared -fPIC -Isrc/pager -o $@ src/tools/madvise_shim.c src/pager/lp_gguf.c -ldl $(LDFLAGS)

# Per-token latency: times every llama_process() pass, LD_PRELOAD shim (#9)
LLAMA_INC := -Ithird_party/llama.cpp/include -Ithird_party/llama.cpp/ggml/include
all: $(BUILD)/libtoken_timer.so
$(BUILD)/libtoken_timer.so: src/tools/token_timer.c | $(BUILD)
	$(CC) $(CFLAGS) -shared -fPIC $(LLAMA_INC) -o $@ $< -ldl $(LDFLAGS)

$(BUILD)/uffd_check: src/tools/uffd_check.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

$(BUILD)/baseline_mmap: src/tools/baseline_mmap.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -rf $(BUILD)

# LD_PRELOAD tracer: logs how a program maps the GGUF file (#13)
all: $(BUILD)/mmap_trace.so
$(BUILD)/mmap_trace.so: src/tools/mmap_trace.c | $(BUILD)
	$(CC) $(CFLAGS) -shared -fPIC -o $@ $< -ldl

# ---------------------------------------------------------------- figures, report, slides
# Python from .venv/ (scripts/env/setup_docs.sh) if it exists, else the system's.
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
.PHONY: figures design-figure slides

# The report's Figures 2-3 and Tables 1, 2 and 4 (plus extra plots), from the committed results.
figures:
	$(PYTHON) scripts/analysis/summarize.py
	$(PYTHON) scripts/analysis/summarize.py --paper --formats pdf --plots docs/report/figures
	$(PYTHON) scripts/analysis/summarize_shared.py
	$(PYTHON) scripts/analysis/summarize_shared.py --paper --formats pdf --plots docs/report/figures
	$(PYTHON) scripts/analysis/check_success.py > results/success_check.txt

design-figure:
	cd docs/report && latexmk -pdf figure1_design.tex

slides:
	$(PYTHON) docs/slides/build_deck.py
