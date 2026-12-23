# Plain-make build (no CMake needed):  make   ->  libgurtii.so / libgurtii.dylib / gurtii.dll
CC      ?= cc
CFLAGS  ?= -O2 -std=c99 -Wall -Wextra -fPIC -fvisibility=hidden -ffp-contract=off
SRC      = src/despeckle.c src/deglitch.c src/gapfill.c src/unfold.c src/dealias.c src/unwrap.c src/tormodel.c src/oban.c src/azjitter.c src/dorade.c src/raster.c src/iq.c src/iqfiles.c src/sigmet.c $(wildcard src/axisym.c)   # axisym.c exists in the full tree only
UNAME   := $(shell uname -s)
ifeq ($(UNAME),Darwin)
  LIB = libgurtii.dylib
  LDFLAGS += -dynamiclib
else ifneq (,$(findstring MINGW,$(UNAME))$(findstring MSYS,$(UNAME)))
  LIB = gurtii.dll
  LDFLAGS += -shared
else
  LIB = libgurtii.so
  LDFLAGS += -shared
endif
all: $(LIB)
$(LIB): $(SRC) include/gurt.h include/gurt_dorade.h include/gurt_raster.h src/util.h $(wildcard include/gurt_axisym.h)
	$(CC) $(CFLAGS) -Iinclude $(SRC) -o $@ $(LDFLAGS) -lm
clean:
	rm -f libgurtii.so libgurtii.dylib gurtii.dll
.PHONY: all clean
