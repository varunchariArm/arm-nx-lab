#pragma once
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
namespace nx_nss {
inline uint64_t boot_ns() { timespec t{}; clock_gettime(CLOCK_BOOTTIME,&t); return uint64_t(t.tv_sec)*1000000000ull+t.tv_nsec; }
class Trace {
 int fd=-1;
 public:
 Trace() { if(std::getenv("NX_SUSTAIN_TRACE")) {fd=open("/sys/kernel/tracing/trace_marker",O_WRONLY|O_CLOEXEC);if(fd<0)throw std::runtime_error("Cannot open trace_marker");} }
 void begin(const char* label) {if(fd>=0){char b[160];int n=snprintf(b,sizeof(b),"B|%d|%s",getpid(),label);if(::write(fd,b,n)!=n)throw std::runtime_error("Trace write failed");}}
 void end() {if(fd>=0 && ::write(fd,"E",1)!=1)throw std::runtime_error("Trace end failed");}
 ~Trace(){if(fd>=0)close(fd);}
};
}
