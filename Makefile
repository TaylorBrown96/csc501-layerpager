CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -std=gnu11
LDFLAGS ?= -pthread
BUILD   := build

.PHONY: all clean
all: $(BUILD)/uffd_check $(BUILD)/baseline_mmap

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/uffd_check: src/tools/uffd_check.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

$(BUILD)/baseline_mmap: src/tools/baseline_mmap.c | $(BUILD)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -rf $(BUILD)
