CC = gcc
CFLAGS = -Wall -Wextra -O2 -Iinclude

all: main.exe

main.exe: src/main.c src/internals/cforge.c src/internals/cmat.c
	$(CC) $(CFLAGS) $^ -o $@

clean:
	rm -f main.exe