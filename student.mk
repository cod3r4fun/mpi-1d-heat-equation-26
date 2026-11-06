# Optimize the complete solver; preserve the stencil expression without fast-math.
CFLAGS += -O3 -ffp-contract=fast

# Link-time optimization uses the same mpicc compiler for compile and link steps.
# Disable with make HEAT_LTO=0 if the toolchain lacks an LTO linker plugin.
HEAT_LTO ?= 1
ifeq ($(HEAT_LTO),1)
CFLAGS += -flto
endif

# Optional locality/communication tuning through CPPFLAGS, for example:
# CPPFLAGS += -DHEAT_HALO_STEPS=64
# CPPFLAGS += -DHEAT_SERIAL_POINTS=1024 -DHEAT_MIN_POINTS_PER_RANK=512
# Command-line CFLAGS/CPPFLAGS retain the Makefile's normal precedence.
