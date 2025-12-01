
import argparse
import json
import os
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Tuple

try:
    import numpy as np
except ImportError:
    print("[ERRO] numpy não instalado. Instale com: pip install numpy", file=sys.stderr)
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("[AVISO] matplotlib não instalado. Instale com: pip install matplotlib (gráficos serão pulados)")
    plt = None  # type: ignore


SERVERS: List[Tuple[str, int]] = [("127.0.0.1", 5000), ("127.0.0.1", 5001)]

# --------- Protocolo simples: JSON com prefixo de 4 bytes (tamanho) ---------

def send_json(conn: socket.socket, obj: Dict[str, Any]) -> None:
    data = json.dumps(obj).encode("utf-8")
    header = struct.pack("!I", len(data))  # 4 bytes
    conn.sendall(header + data)


def recv_all(conn: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Conexão encerrada pelo servidor")
        buf += chunk
    return buf


def recv_json(conn: socket.socket) -> Dict[str, Any]:
    header = recv_all(conn, 4)
    (length,) = struct.unpack("!I", header)
    body = recv_all(conn, length)
    return json.loads(body.decode("utf-8"))


# --------- Utilidades de impressão ---------

class DualOutput:
    """Classe para escrever simultaneamente no terminal e em arquivo"""
    def __init__(self, filepath: str):
        self.terminal = sys.stdout
        self.file = open(filepath, 'w', encoding='utf-8')
    
    def write(self, message: str):
        self.terminal.write(message)
        self.file.write(message)
    
    def flush(self):
        self.terminal.flush()
        self.file.flush()
    
    def close(self):
        self.file.close()


def print_matrix_full(nome: str, M: np.ndarray, output) -> None:
    """Imprime matriz completa com formatação adequada"""
    m, n = M.shape
    output.write(f"\n{'='*80}\n")
    output.write(f"[{nome}] Dimensões: {m} x {n}\n")
    output.write(f"{'='*80}\n")
    
    # Formata cada linha da matriz
    for i in range(m):
        linha = "  ".join(f"{int(M[i, j]):4d}" for j in range(n))
        output.write(f"{linha}\n")
    output.write("\n")

def matmul_serial(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    m, n = A.shape
    n2, p = B.shape
    if n != n2:
        raise ValueError("Dimensões incompatíveis para multiplicação: A(mxn) e B(nxp)")
    C = np.zeros((m, p), dtype=float)
    for i in range(m):
        for k in range(p):
            s = 0.0
            for j in range(n):
                s += float(A[i, j]) * float(B[j, k])
            C[i, k] = s
    return C

    # armazena dados dos resultados de um server
@dataclass
class ServerResult:
    server_idx: int
    rows_idx: List[int]
    C_sub: np.ndarray
    tempo_distribuicao_ms: float
    tempo_retorno_ms: float
    tempo_execucao_servidor_ms: float


# --------- Thread de envio/recebimento por servidor ---------

def worker_send_receive(server_idx: int,
                         server: Tuple[str, int],
                         A_sub: np.ndarray,
                         B: np.ndarray,
                         rows_idx: List[int],
                         timeout: float,
                         out_list: List[ServerResult],#lista compartilhada dos resultados
                         lock: threading.Lock) -> None: #evita race condition
    host, port = server
    t0 = time.perf_counter()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect((host, port)) #conexao tcp
            payload = {
                "A_sub": A_sub.tolist(),
                "B": B.tolist(),
                "info": {"server_idx": server_idx, "rows_idx": rows_idx},
            }#monta o json com as martizes
            send_json(sock, payload)
            t_sent = time.perf_counter() #marca tempo depois de enviar
            resp = recv_json(sock)
            t_recv = time.perf_counter() #marca tempo depois de receber

            if "erro" in resp:
                raise RuntimeError(resp["erro"])

            C_sub = np.array(resp.get("C_sub", []), dtype=float)#recebe matriz resultante parcial
            tempo_exec = float(resp.get("tempo_execucao_ms", 0.0))

            with lock:#parte de acesso da lista
                out_list.append(ServerResult(
                    server_idx=server_idx,
                    rows_idx=rows_idx,
                    C_sub=C_sub,
                    tempo_distribuicao_ms=(t_sent - t0) * 1000.0,
                    tempo_retorno_ms=(t_recv - t_sent) * 1000.0,
                    tempo_execucao_servidor_ms=tempo_exec,
                ))
    except Exception as e:
        with lock:
            out_list.append(ServerResult(
                server_idx=server_idx,
                rows_idx=rows_idx,
                C_sub=np.zeros((len(rows_idx), B.shape[1]), dtype=float),
                tempo_distribuicao_ms=0.0,
                tempo_retorno_ms=0.0,
                tempo_execucao_servidor_ms=0.0,
            ))
        print(f"[CLIENTE] Erro no servidor {server_idx} ({host}:{port}): {e}")


# --------- Cliente principal ---------

def main() -> None:#apenas le osparametros setados na main
    parser = argparse.ArgumentParser(description="Cliente de multiplicação distribuída A(mxn) x B(nxp)")
    parser.add_argument("--m", type=int, default=6, help="Linhas de A (padrão: 6)")
    parser.add_argument("--n", type=int, default=4, help="Colunas de A / Linhas de B (padrão: 4)")
    parser.add_argument("--p", type=int, default=5, help="Colunas de B (padrão: 5)")
    parser.add_argument("--num-min", type=int, default=0, help="Valor mínimo dos números gerados (padrão: 0)")
    parser.add_argument("--num-max", type=int, default=10, help="Valor máximo dos números gerados, exclusive (padrão: 10)")
    parser.add_argument("--timeout", type=float, default=30.0, help="Timeout de socket em segundos (padrão: 30)")
    args = parser.parse_args()

    # Cria pasta resultados
    os.makedirs("resultados", exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = os.path.join("resultados", f"resultado_{timestamp}.txt")
    
    #sai no terminal e arquivo
    output = DualOutput(result_file)
    sys.stdout = output

    try:
        # Geração das matrizes de acorco com o min e max
        rng = np.random.default_rng()
        A = rng.integers(low=args.num_min, high=args.num_max, size=(args.m, args.n))
        B = rng.integers(low=args.num_min, high=args.num_max, size=(args.n, args.p))

        print_matrix_full("Matriz A (gerada)", A, output)
        print_matrix_full("Matriz B (gerada)", B, output)

        # Divisao p os 2 servidores
        m = args.m #linhas de A
        mid = m // 2  #primeira metade p server0/resto p server1
        rows_0 = list(range(0, mid)) if mid > 0 else []
        rows_1 = list(range(mid, m)) if m - mid > 0 else []

        # Garante que sempre existam partes (m >= 2 recomendado)
        parts = [(0, rows_0), (1, rows_1)]

        # Preparacao p threads
        results: List[ServerResult] = []
        lock = threading.Lock()
        threads: List[threading.Thread] = []

        t_total0 = time.perf_counter()#t inicial

        for server_idx, rows_idx in parts:
            if not rows_idx:
                continue
            A_sub = A[rows_idx, :]
            server = SERVERS[server_idx]
            t = threading.Thread(
                target=worker_send_receive,
                args=(server_idx, server, A_sub, B, rows_idx, args.timeout, results, lock),
                daemon=True,
            )
            threads.append(t)
            t.start()#inicia a thread, rodam em paralelo

        for t in threads:
            t.join()#aguarda threads terminarem

        # Montagem do resultado final C
        C = np.zeros((args.m, args.p), dtype=float)
        for r in results:
            if r.C_sub.size == 0:
                continue
            for local_i, global_i in enumerate(r.rows_idx):
                C[global_i, :] = r.C_sub[local_i, :]

        t_total1 = time.perf_counter()
        tempo_total_ms = (t_total1 - t_total0) * 1000.0

        # Impressões do que foi distribuido
        output.write("\n" + "="*80 + "\n")
        output.write("[Distribuição]\n")
        output.write("="*80 + "\n")
        for r in sorted(results, key=lambda x: x.server_idx):
            host, port = SERVERS[r.server_idx]
            output.write(f"- Servidor {r.server_idx} ({host}:{port}) recebeu linhas: {r.rows_idx}\n")

        # Resultado final
        print_matrix_full("Matriz C = A x B (resultado)", C, output)

        # Verificação opcional (local) de correção usando execução serial pura
        t_serial0 = time.perf_counter()
        C_check = matmul_serial(A, B)
        t_serial1 = time.perf_counter()
        tempo_serial_ms = (t_serial1 - t_serial0) * 1000.0
        ok = np.allclose(C, C_check)
        output.write(f"\n{'='*80}\n")
        output.write(f"[Verificação] C distribuído == C local? {'SIM' if ok else 'NÃO'}\n")
        output.write(f"[Tempo de execução serial (local)]: {tempo_serial_ms:.2f} ms\n")
        output.write(f"{'='*80}\n")

        # Tempos
        output.write("\n[Tempos por servidor]\n")
        output.write("="*80 + "\n")
        for r in sorted(results, key=lambda x: x.server_idx):
            output.write(f"Servidor {r.server_idx}:\n")
            output.write(f"  - Tempo de distribuição (envio): {r.tempo_distribuicao_ms:.2f} ms\n")
            output.write(f"  - Tempo de execução no servidor: {r.tempo_execucao_servidor_ms:.2f} ms\n")
            output.write(f"  - Tempo de retorno (recebimento): {r.tempo_retorno_ms:.2f} ms\n")
            output.write(f"  - Tempo total (dist+ret): {(r.tempo_distribuicao_ms + r.tempo_retorno_ms):.2f} ms\n")
            output.write("\n")

        output.write(f"[Tempo total do processo]: {tempo_total_ms:.2f} ms\n")
        output.write("="*80 + "\n")

        #plotagem
        if plt is not None and len(results) > 0:
            try:
                idx = [f"S{r.server_idx}" for r in sorted(results, key=lambda x: x.server_idx)]
                dist = [r.tempo_distribuicao_ms for r in sorted(results, key=lambda x: x.server_idx)]
                execs = [r.tempo_execucao_servidor_ms for r in sorted(results, key=lambda x: x.server_idx)]
                ret = [r.tempo_retorno_ms for r in sorted(results, key=lambda x: x.server_idx)]

                x = np.arange(len(idx))
                width = 0.25

                fig, ax = plt.subplots(figsize=(8, 4))
                ax.bar(x - width, dist, width, label='Distribuição (ms)')
                ax.bar(x, execs, width, label='Execução Servidor (ms)')
                ax.bar(x + width, ret, width, label='Retorno (ms)')
                ax.set_xticks(x, idx)
                ax.set_ylabel('Tempo (ms)')
                ax.set_title('Tempos por Servidor')
                ax.legend()
                fig.tight_layout()
                graph_file = os.path.join("resultados", f"tempos_{timestamp}.png")
                plt.savefig(graph_file, dpi=120)
                output.write(f"\n[Gráfico] Arquivo salvo: {graph_file}\n")
            except Exception as e:
                output.write(f"[AVISO] Falha ao plotar: {e}\n")
        
        output.write(f"\n[Relatório completo salvo em: {result_file}]\n")
    
    finally:
        # Restaura stdout e fecha arquivo
        sys.stdout = output.terminal
        output.close()


if __name__ == "__main__":
    main()
