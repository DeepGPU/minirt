#include <cerrno>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

std::string read_string(pid_t pid, unsigned long address, size_t limit) {
    std::string result;
    while (result.size() < limit) {
        errno = 0;
        const long word = ptrace(PTRACE_PEEKDATA, pid, address + result.size(), nullptr);
        if (errno != 0) {
            break;
        }
        const char* bytes = reinterpret_cast<const char*>(&word);
        for (size_t index = 0; index < sizeof(word); ++index) {
            if (bytes[index] == '\0') {
                return result;
            }
            result.push_back(bytes[index]);
        }
    }
    return result;
}

}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s COMMAND [ARGS...]\n", argv[0]);
        return 2;
    }

    const pid_t child = fork();
    if (child < 0) {
        std::perror("fork");
        return 1;
    }
    if (child == 0) {
        ptrace(PTRACE_TRACEME, 0, nullptr, nullptr);
        raise(SIGSTOP);
        execvp(argv[1], argv + 1);
        std::perror("execvp");
        _exit(127);
    }

    int status = 0;
    waitpid(child, &status, 0);
    ptrace(PTRACE_SETOPTIONS, child, nullptr,
           PTRACE_O_TRACESYSGOOD | PTRACE_O_TRACECLONE | PTRACE_O_TRACEFORK |
               PTRACE_O_TRACEVFORK | PTRACE_O_TRACEEXEC | PTRACE_O_EXITKILL);
    ptrace(PTRACE_SYSCALL, child, nullptr, nullptr);

    unsigned long ioctl_calls = 0;
    unsigned long nvidia_opens = 0;
    std::set<pid_t> in_syscall;
    int exit_code = 0;
    int live = 1;

    while (live > 0) {
        const pid_t pid = waitpid(-1, &status, __WALL);
        if (pid < 0) {
            break;
        }
        if (WIFEXITED(status) || WIFSIGNALED(status)) {
            if (pid == child) {
                exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
            }
            in_syscall.erase(pid);
            --live;
            continue;
        }
        if (!WIFSTOPPED(status)) {
            continue;
        }

        int deliver = 0;
        const int signal = WSTOPSIG(status);
        if (signal == (SIGTRAP | 0x80)) {
            if (in_syscall.erase(pid) == 0) {
                in_syscall.insert(pid);
                user_regs_struct regs = {};
                if (ptrace(PTRACE_GETREGS, pid, nullptr, &regs) == 0) {
                    if (regs.orig_rax == SYS_ioctl) {
                        ++ioctl_calls;
                    } else if (regs.orig_rax == SYS_openat || regs.orig_rax == SYS_open) {
                        const unsigned long path =
                            regs.orig_rax == SYS_openat ? regs.rsi : regs.rdi;
                        if (read_string(pid, path, 64).rfind("/dev/nvidia", 0) == 0) {
                            ++nvidia_opens;
                        }
                    }
                }
            }
        } else if (signal == SIGTRAP) {
            const int event = status >> 16;
            if (event == PTRACE_EVENT_CLONE || event == PTRACE_EVENT_FORK ||
                event == PTRACE_EVENT_VFORK) {
                ++live;
            }
        } else if (signal == SIGSTOP && pid != child) {
        } else {
            deliver = signal;
        }
        ptrace(PTRACE_SYSCALL, pid, nullptr, deliver);
    }

    std::fprintf(stderr, "%lu,%lu\n", ioctl_calls, nvidia_opens);
    return exit_code;
}
