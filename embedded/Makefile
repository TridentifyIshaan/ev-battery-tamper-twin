# Host build + golden-vector regression for the Tier 1 C routines.
#   make test        build and run against Python-generated golden vectors
#   make golden      regenerate golden vectors (needs the project venv)
#   make size        object-code size of the library on this host
# For the target build see embedded/README.md.
CC      ?= cc
PYTHON  ?= python3
CFLAGS  ?= -std=c99 -O2 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Wcast-qual \
           -Wstrict-prototypes -Wmissing-prototypes -Werror -fno-fast-math
INC     = -Iinclude
BUILD   = build

all: test

$(BUILD)/bms_tier1.o: src/bms_tier1.c include/bms_tier1.h
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(INC) -c $< -o $@

$(BUILD)/test_bms_tier1: test/test_bms_tier1.c $(BUILD)/bms_tier1.o
	$(CC) -std=c99 -O2 -Wall $(INC) $^ -lm -o $@

test: $(BUILD)/test_bms_tier1
	./$(BUILD)/test_bms_tier1 test/golden

golden:
	cd .. && $(PYTHON) embedded/tools/gen_golden.py

size: $(BUILD)/bms_tier1.o
	size $(BUILD)/bms_tier1.o

clean:
	rm -rf $(BUILD)

.PHONY: all test golden size clean
