CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -std=gnu11
LDFLAGS ?= -pthread
BUILD   := build

.PHONY: all clean
all: $(BUILD)/uffd_check

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/uffd_check: src/tools/uffd_check.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -rf $(BUILD)

# LD_PRELOAD tracer: logs how a program maps the GGUF file (#13)
all: $(BUILD)/mmap_trace.so
$(BUILD)/mmap_trace.so: src/tools/mmap_trace.c | $(BUILD)
	$(CC) $(CFLAGS) -shared -fPIC -o $@ $< -ldl
