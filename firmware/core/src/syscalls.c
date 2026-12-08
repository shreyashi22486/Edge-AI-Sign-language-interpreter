/**
 * @file    syscalls.c
 * @brief   Minimal newlib system calls for a bare-metal target.
 *
 * Only _sbrk (heap for vsnprintf) does real work. There is no file system,
 * and stdout is never used (all output goes through vcp_uart_*).
 */
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>

extern char end;       /* first free byte after .bss (linker script) */
extern char _estack;   /* top of DTCM */

#define STACK_RESERVE_BYTES  0x4000U   /* keep in sync with _Min_Stack_Size */

void *_sbrk(ptrdiff_t increment)
{
    static char *heap_end = NULL;
    if (heap_end == NULL)
    {
        heap_end = &end;
    }
    const uintptr_t limit = (uintptr_t)&_estack - STACK_RESERVE_BYTES;
    if ((uintptr_t)heap_end + (uintptr_t)increment > limit)
    {
        errno = ENOMEM;
        return (void *)-1;
    }
    char *const previous = heap_end;
    heap_end += increment;
    return previous;
}

int _close(int file)                    { (void)file; return -1; }
int _fstat(int file, struct stat *st)   { (void)file; st->st_mode = S_IFCHR; return 0; }
int _isatty(int file)                   { (void)file; return 1; }
int _lseek(int file, int ptr, int dir)  { (void)file; (void)ptr; (void)dir; return 0; }
int _read(int file, char *ptr, int len) { (void)file; (void)ptr; (void)len; return 0; }
int _write(int file, char *ptr, int len){ (void)file; (void)ptr; return len; }
int _getpid(void)                       { return 1; }
int _kill(int pid, int sig)             { (void)pid; (void)sig; errno = EINVAL; return -1; }

void _exit(int status)
{
    (void)status;
    for (;;)
    {
    }
}
