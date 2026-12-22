CC      = gcc
CFLAGS  = -std=c11 -O2 -Wall -Wextra -Iinclude
LDLIBS  = -lm
SRCS    = test/main.c $(wildcard source/*.c)
HDRS    = $(wildcard include/*.h)
TARGET  = test/app.exe

ifeq ($(OS),Windows_NT)
  CLEAN = cmd /C "if exist $(subst /,\,$(TARGET)) del /Q /F $(subst /,\,$(TARGET))"
else
  CLEAN = rm -f $(TARGET)
endif

LAYER   ?= layer_00

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(CC) $(CFLAGS) $(SRCS) $(LDLIBS) -o $@

run: $(TARGET)
	./$(TARGET) golden_RMSnorm/$(LAYER)

test: $(TARGET)
	./$(TARGET) --all golden_RMSnorm

tiling: $(TARGET)
	./$(TARGET) --tiling golden_RMSnorm/$(LAYER)

clean:
	-$(CLEAN)

.PHONY: all run test tiling clean