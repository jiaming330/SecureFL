"""TLS stream over a counted TCP socket. All counters are endpoint-local."""
from collections import Counter
import select
import ssl
import time


class MeteredTLS:
    def __init__(self, raw, context, server):
        self.raw = raw
        self.incoming, self.outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
        self.session = context.wrap_bio(self.incoming, self.outgoing, server_side=server,
                                        server_hostname=None if server else "coordinator.securefl")
        self.counters = Counter({k:0 for k in ("tcp_tx","tcp_rx","app_tx","app_rx",
            "tx_socket_s","rx_socket_s","rx_wait_s","handshake_s","handshake_tx","handshake_rx")})

    def flush(self):
        while self.outgoing.pending:
            buf = memoryview(self.outgoing.read())
            while buf:
                started = time.perf_counter()
                try:
                    count = self.raw.send(buf)
                finally:
                    self.counters["tx_socket_s"] += time.perf_counter()-started
                if count == 0:
                    raise ConnectionError("Connection closed while sending TLS")
                self.counters["tcp_tx"] += count
                buf = buf[count:]

    def perform(self, operation):
        while True:
            try:
                value = operation()
            except ssl.SSLWantReadError:
                self.flush()
                start = time.perf_counter()
                ready,_,_ = select.select([self.raw],[],[],self.raw.gettimeout())
                self.counters["rx_wait_s"] += time.perf_counter()-start
                if not ready:
                    raise TimeoutError("TLS peer timed out")
                start = time.perf_counter()
                try:
                    block = self.raw.recv(65536)
                finally:
                    self.counters["rx_socket_s"] += time.perf_counter()-start
                if not block:
                    raise EOFError("Peer disconnected before TLS shutdown")
                self.counters["tcp_rx"] += len(block)
                self.incoming.write(block)
            except ssl.SSLWantWriteError:
                self.flush()
            else:
                self.flush()
                return value

    def handshake(self):
        start = time.perf_counter()
        try:
            self.perform(self.session.do_handshake)
        finally:
            self.counters.update(handshake_s=time.perf_counter()-start,
                                 handshake_tx=self.counters["tcp_tx"],handshake_rx=self.counters["tcp_rx"])

    def sendall(self, buf):
        view = memoryview(buf)
        while view:
            n = self.perform(lambda: self.session.write(view[:65536]))
            self.counters["app_tx"] += n
            view = view[n:]

    def recv(self,size):
        data = self.perform(lambda: self.session.read(size))
        self.counters["app_rx"] += len(data)
        return data

    def getpeercert(self,binary_form):
        return self.session.getpeercert(binary_form=binary_form)

    def finish(self):
        self.perform(self.session.unwrap)

