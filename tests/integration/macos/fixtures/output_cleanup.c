/* Exercise ordinary filesystem calls through the qualified native backend. */
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    int result;
    if (strcmp(argv[1], "unlink") == 0) {
        result = unlink(argv[2]);
    } else if (argc == 4 && strcmp(argv[1], "unlinkat") == 0) {
        int parent = open(argv[2], O_RDONLY | O_DIRECTORY);
        if (parent < 0) return 2;
        result = unlinkat(parent, argv[3], 0);
        close(parent);
    } else if (strcmp(argv[1], "rmdir") == 0) {
        result = rmdir(argv[2]);
    } else if (strcmp(argv[1], "write") == 0) {
        int descriptor = open(argv[2], O_WRONLY);
        result = descriptor < 0 ? -1 : close(descriptor);
    } else if (argc == 4 && strcmp(argv[1], "rename") == 0) {
        result = rename(argv[2], argv[3]);
    } else {
        return 2;
    }
    if (result == 0) return 0;
    perror(argv[1]);
    return 1;
}
