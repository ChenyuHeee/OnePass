ifeq ($(shell uname -s),Darwin)
export SDKROOT ?= $(shell xcrun --sdk macosx --show-sdk-path)
endif
OUT ?= ../out/onepass
CC ?= cc
CFLAGS ?= -O3
override CFLAGS += -std=c11 -ffp-contract=off -Wall -Wextra -Werror -I.. -pthread
COMMON = plan.c ../stream.c ../compact.c
ifneq (,$(findstring riscv,$(shell $(CC) -dumpmachine)))
COMMON += dot4.S
endif
HEADERS = plan.h dot4.h ../profile.h ../model.h ../kernel.h ../compact.h ../stream.h ../weights-check.h

.PHONY: all check controls
all: $(OUT)/a7-qwen-onepass

$(OUT):
	mkdir -p "$@"

$(OUT)/a7-qwen-onepass: main.c $(COMMON) $(HEADERS) | $(OUT)
	$(CC) $(CFLAGS) $(LDFLAGS) -o "$@" main.c $(COMMON) -lm

$(OUT)/scalar: main.c $(COMMON) $(HEADERS) | $(OUT)
	$(CC) $(CFLAGS) $(LDFLAGS) -DONEPASS_SCALAR -o "$@" main.c $(COMMON) -lm

$(OUT)/b6: ../run.c ../layout.c ../stream.c ../compact.c $(HEADERS) | $(OUT)
	$(CC) $(CFLAGS) $(LDFLAGS) -o "$@" ../run.c ../layout.c ../stream.c ../compact.c -lm

controls: $(OUT)/scalar $(OUT)/b6

$(OUT)/check: check.c $(COMMON) $(HEADERS) | $(OUT)
	$(CC) $(CFLAGS) $(LDFLAGS) -o "$@" check.c $(COMMON) -lm

check: $(OUT)/check $(OUT)/a7-qwen-onepass
	"$(OUT)/check"
	"$(OUT)/a7-qwen-onepass" --plan 64 2
	"$(OUT)/a7-qwen-onepass" --plan 512 17
	! "$(OUT)/a7-qwen-onepass" --plan 1024 2
