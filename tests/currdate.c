#include <stdio.h>
#include <time.h>

int main() {
    time_t now = time(NULL);
    struct tm *tm_info = localtime(&now);
    
    char buffer[80];
    strftime(buffer, sizeof(buffer), "%A, %B %d, %Y %H:%M:%S", tm_info);
    
    printf(\"%s\", buffer);
    
    return 0;
}
