// ipv6_shim.c — LD_PRELOAD shim that forces loopback traffic of the
// preloaded process onto native IPv6 (::1).
//
// Why: in this sandbox, gRPC over IPv4 (any IPv4 address, including
// 127.0.0.1) never completes a handshake, while gRPC over native
// IPv6 loopback works — and Ray's C++ binaries bind "::1" as the
// IPv4-mapped [::ffff:127.0.0.1], i.e. IPv4 again. Ray therefore
// cannot form a cluster here unmodified.
//
// The shim rewrites, for the preloaded process only:
//   bind()/connect() to 127.0.0.1, 198.19.0.2 (this host's overlay
//   IPv4), or [::ffff:127.0.0.1]  ->  [::1] (same port)
// Everything else passes through untouched. It changes no Ray code
// and no on-disk state; it only translates socket addresses at the
// libc boundary, the same trick tsocks-style tools use.
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <string.h>
#include <sys/socket.h>

static int (*real_bind)(int, const struct sockaddr *, socklen_t) = 0;
static int (*real_connect)(int, const struct sockaddr *, socklen_t) = 0;

static void init_real(void) {
  if (!real_bind) real_bind = dlsym(RTLD_NEXT, "bind");
  if (!real_connect) real_connect = dlsym(RTLD_NEXT, "connect");
}

// For connect(): returns 1 and fills *out if addr is an IPv4-ish
// loopback/host address we want on ::1 instead.
// For bind(): only the IPv4-mapped IPv6 form is rewritten (family
// matches the socket); plain AF_INET binds pass through untouched —
// a v6 sockaddr on a v4 socket is EAFNOSUPPORT, and Python agents
// legitimately listen on IPv4 loopback for HTTP (which works fine
// in this sandbox; only gRPC streams are corrupted).
static int rewrite(const struct sockaddr *addr,
                     struct sockaddr_in6 *out) {
  if (!addr) return 0;
  unsigned short port = 0;
  int hit = 0;
  if (addr->sa_family == AF_INET) {
    const struct sockaddr_in *in = (const struct sockaddr_in *)addr;
    unsigned long ip = ntohl(in->sin_addr.s_addr);
    if (ip == 0x7f000001UL ||           // 127.0.0.1
        ip == 0xc6130002UL) {           // 198.19.0.2 (host overlay IPv4)
      port = in->sin_port;
      hit = 1;
    }
  } else if (addr->sa_family == AF_INET6) {
    const struct sockaddr_in6 *in6 = (const struct sockaddr_in6 *)addr;
    // ::ffff:127.0.0.1 (v4-mapped loopback)
    static const unsigned char mapped[16] = {0, 0, 0, 0, 0, 0, 0, 0,
                                             0, 0, 0xff, 0xff, 127, 0, 0, 1};
    if (memcmp(&in6->sin6_addr, mapped, 16) == 0) {
      port = in6->sin6_port;
      hit = 1;
    }
  }
  if (!hit) return 0;
  memset(out, 0, sizeof(*out));
  out->sin6_family = AF_INET6;
  out->sin6_port = port;
  out->sin6_addr = in6addr_loopback;
  return 1;
}

static int rewrite_bind(const struct sockaddr *addr,
                        struct sockaddr_in6 *out) {
  // Only the v4-mapped v6 form: the socket is already AF_INET6.
  if (!addr || addr->sa_family != AF_INET6) return 0;
  return rewrite(addr, out);
}

int bind(int fd, const struct sockaddr *addr, socklen_t len) {
  init_real();
  struct sockaddr_in6 v6;
  if (rewrite_bind(addr, &v6))
    return real_bind(fd, (struct sockaddr *)&v6, sizeof(v6));
  return real_bind(fd, addr, len);
}

int connect(int fd, const struct sockaddr *addr, socklen_t len) {
  init_real();
  struct sockaddr_in6 v6;
  if (rewrite(addr, &v6))
    return real_connect(fd, (struct sockaddr *)&v6, sizeof(v6));
  return real_connect(fd, addr, len);
}
