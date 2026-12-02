#include <stdio.h>

void print_current_date() {
    printf("Current date: %s\n", __DATE__);
}

int main() {
    printf("Hello, world!\n");
    return 0;
}
