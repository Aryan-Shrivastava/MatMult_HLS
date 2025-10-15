# Top-level Makefile to build kernel and host for Matrix Multiplication
# Usage:
#   make kernel        # builds mmult.xclbin
#   make host          # builds host binary
#   make all           # builds both
#   make run           # runs the application (after building)
#
# Environment:
#   PLATFORM=<your .xpfm name> (required for kernel)
#   TARGET=hw|hw_emu|sw_emu (optional, default is hw)

TARGET ?= hw

.PHONY: all kernel host run clean

all: kernel host

kernel:
	$(MAKE) -C kernel all TARGET=$(TARGET)

host:
	$(MAKE) -C host all

run: all
	./scripts/run.sh kernel/build/mmult.xclbin

clean:
	$(MAKE) -C kernel clean || true
	$(MAKE) -C host clean || true
	rm -rf build

.PHONY: csim cosim
csim:
	$(MAKE) -C kernel csim HLS_CFG=$(HLS_CFG) WORK_DIR=$(WORK_DIR)

cosim:
	$(MAKE) -C kernel cosim HLS_CFG=$(HLS_CFG) WORK_DIR=$(WORK_DIR)