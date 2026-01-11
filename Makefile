CC ?= clang

CFLAGS = -std=c23
CFLAGS += -Wall -Wextra -Wpedantic
CFLAGS += -Og
CFLAGS += -mavx512f -mbmi2
CFLAGS += $(shell pkg-config --libs --cflags ncurses)

BIN = avx2048

all:
	$(CC) -o $(BIN) $(CFLAGS) $(wildcard src/*.c)

clean:
	rm -f $(BIN)

run: all
	./$(BIN)
