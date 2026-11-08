CFLAGS += -O3 -ffp-contract=fast
HEAT_LTO ?= 1
ifeq ($(HEAT_LTO),1)
CFLAGS += -flto
endif

# Required SIMD features and layout constants accompany custom command-line flags.
HEAT_TARGET := $(shell $(CC) -dumpmachine 2>/dev/null)
ifneq ($(filter x86_64%,$(HEAT_TARGET)),)
# Ice Lake is the common CPU target for Leonardo Booster and DCGP.
# For a DCGP-only binary, HEAT_ARCH=sapphirerapids selects its native target.
HEAT_ARCH ?= icelake-server
CFLAGS += -march=$(HEAT_ARCH) -mtune=$(HEAT_ARCH) -mprefer-vector-width=512
override CPPFLAGS += -mavx512f -mfma -DHEAT_CACHE=64 -DHEAT_TILE=1024 -DHEAT_VECTOR_BYTES=64
else ifneq ($(filter aarch64% arm64%,$(HEAT_TARGET)),)
# ARM uses its default CPU target and the 128-bit NEON kernel.
override CPPFLAGS += -DHEAT_CACHE=128 -DHEAT_TILE=5120 -DHEAT_VECTOR_BYTES=16
else
$(error The solver supports Apple ARM and Leonardo x86-64 CPUs)
endif

# Print the selected settings outside the solver timer.
HEAT_BUILD_INFO ?= 1
ifeq ($(HEAT_BUILD_INFO),1)
$(info [heat] target=$(HEAT_TARGET) CFLAGS=$(CFLAGS) CPPFLAGS=$(CPPFLAGS))
endif
