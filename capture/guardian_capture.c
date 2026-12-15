/* Privileged packet capture helper for the AI Network Guardian demo.
 *
 *   gcc -O2 -Wall -o capture/guardian-capture capture/guardian_capture.c
 *   sudo capture/guardian-capture /run/user/$(id -u)/guardian.sock [iface]
 *
 * Opens a raw AF_PACKET socket, connects to the demo server's Unix socket,
 * drops root, then forwards each packet as [u16 big-endian length][bytes].
 * Only the first SNAP bytes (the headers) are sent, never the payload.
 */
#include <arpa/inet.h>
#include <linux/if_ether.h>
#include <linux/if_packet.h>
#include <net/if.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#define SNAP 96  /* ethernet + IPv4 (with options) + TCP/UDP ports */
#define NOBODY 65534

static int die(const char *what) {
    perror(what);
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s SOCKET_PATH [IFACE]\n", argv[0]);
        return 2;
    }

    int cap = socket(AF_PACKET, SOCK_RAW, htons(ETH_P_ALL));
    if (cap < 0) return die("socket(AF_PACKET) (run with sudo)");
    if (argc > 2) {
        struct sockaddr_ll ll = {.sll_family = AF_PACKET,
                                 .sll_protocol = htons(ETH_P_ALL),
                                 .sll_ifindex = (int)if_nametoindex(argv[2])};
        if (!ll.sll_ifindex) return die("unknown interface");
        if (bind(cap, (struct sockaddr *)&ll, sizeof ll) < 0) return die("bind");
    }

    int out = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un un = {.sun_family = AF_UNIX};
    strncpy(un.sun_path, argv[1], sizeof un.sun_path - 1);
    if (connect(out, (struct sockaddr *)&un, sizeof un) < 0)
        return die("connect (is the demo server running with --live?)");

    /* the raw socket is open: nothing else needs root */
    if (setgid(NOBODY) < 0 || setuid(NOBODY) < 0) return die("drop privileges");

    unsigned char frame[2 + SNAP];
    for (;;) {
        ssize_t n = recv(cap, frame + 2, SNAP, MSG_TRUNC);
        if (n < 0) return die("recv");
        if (n > SNAP) n = SNAP;
        frame[0] = (unsigned char)(n >> 8);
        frame[1] = (unsigned char)n;
        /* ponytail: assumes a small write on a stream socket is never partial */
        if (send(out, frame, 2 + n, MSG_NOSIGNAL) < 0) return 0; /* server went away */
    }
}
