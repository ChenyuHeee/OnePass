ifeq ($(shell uname -s),Darwin)
export SDKROOT ?= $(shell xcrun --sdk macosx --show-sdk-path)
endif
CC ?= cc
CFLAGS ?= -O3 -Wall -Wextra -Werror
OUT ?= ../out/qwen

.PHONY: all
all: $(OUT)/a7-pack $(OUT)/a7-repack $(OUT)/a7-qwen $(OUT)/a7-check-weights

$(OUT):
	mkdir -p "$@"

$(OUT)/a7-pack: pack.c model.h | $(OUT)
	$(CC) $(CFLAGS) $(LDFLAGS) -o "$@" pack.c

$(OUT)/a7-repack: repack.c compact.c compact.h model.h | $(OUT)
	$(CC) $(CFLAGS) $(LDFLAGS) -o "$@" repack.c compact.c

$(OUT)/a7-qwen: run.c stream.c layout.c profile.h compact.c compact.h model.h kernel.h stream.h weights-check.h | $(OUT)
	$(CC) $(CFLAGS) $(LDFLAGS) -pthread -o "$@" run.c stream.c layout.c compact.c -lm

.PHONY: check
check: $(OUT)/check-kernel $(OUT)/check-stream
	"$(OUT)/check-kernel"
	cd "$(OUT)" && ./check-stream

$(OUT)/check-stream: check-stream.c stream.c layout.c compact.c compact.h model.h stream.h weights-check.h | $(OUT)
	$(CC) $(CFLAGS) $(LDFLAGS) -pthread -o "$@" check-stream.c stream.c layout.c compact.c

$(OUT)/check-kernel: check-kernel.c stream.c compact.c compact.h model.h kernel.h stream.h weights-check.h | $(OUT)
	$(CC) $(CFLAGS) $(LDFLAGS) -pthread -o "$@" check-kernel.c stream.c compact.c -lm

$(OUT)/a7-check-weights: check-weights.c stream.c compact.c compact.h stream.h weights-check.h model.h | $(OUT)
	$(CC) $(CFLAGS) $(LDFLAGS) -pthread -o "$@" check-weights.c stream.c compact.c

$(OUT)/a7-geometry: bench/memory/geometry.c stream.c layout.c compact.c compact.h model.h stream.h weights-check.h | $(OUT)
	$(CC) $(CFLAGS) $(LDFLAGS) -I. -pthread -o "$@" bench/memory/geometry.c stream.c layout.c compact.c
