
import argparse
import json
import socket
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

try:
    import numpy as np
except ImportError:
    print("[ERRO] numpy não instalado. Instale com: pip install numpy", file=sys.stderr)
    sys.exit(1)

# --------- Protocolo simples: JSON com prefixo de 4 bytes (tamanho) ---------

def send_json(conn: socket.socket, obj: Dict[str, Any]) -> None:
    data = json.dumps(obj).encode("utf-8")
    header = struct.pack("!I", len(data))  # 4 bytes big-endian
    conn.sendall(header + data)


def recv_all(conn: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Conexão encerrada pelo cliente")
        buf += chunk
    return buf


def recv_json(conn: socket.socket) -> Dict[str, Any]:
    header = recv_all(conn, 4)
    (length,) = struct.unpack("!I", header)
    body = recv_all(conn, length)
    return json.loads(body.decode("utf-8"))


# --------- Multiplicação paralela por linha ---------

def multiply_rows_parallel(A_sub: np.ndarray, B: np.ndarray, max_workers: int = None) -> np.ndarray:
    """
    Calcula C_sub = A_sub x B paralelizando por linha.
    Usa numpy para operação de cada linha, e ThreadPool para paralelismo simples.
    Numpy geralmente libera o GIL em operações vetorizadas, permitindo threads efetivas.
    """
    m, _ = A_sub.shape

    def compute_row(i: int) -> tuple[int, List[float]]:
        # Calcula a linha i de C_sub
        ci = A_sub[i, :].dot(B)
        return i, ci.tolist()

    C_list = [None] * m  #lista armazena linhas de csub
    with ThreadPoolExecutor(max_workers=max_workers) as ex:#cria pool de threads/ max_workers = num de threads
        futures = [ex.submit(compute_row, i) for i in range(m)]#agenda tarefa
        for f in as_completed(futures):
            i, row = f.result()#coleta resultado
            C_list[i] = row

    return np.array(C_list)


# --------- Loop principal do servidor ---------

def run_server(host: str, port: int, backlog: int = 5, timeout: float = 30.0) -> None:
    print(f"[SERVIDOR] Iniciando em {host}:{port}")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))#binda o endereco
        s.listen(backlog)#modo de escuta
        print("[SERVIDOR] Aguardando conexões...")
        while True:
            conn, addr = s.accept()#bloqueia ate o client conectar
            with conn:
                conn.settimeout(timeout)
                print(f"[SERVIDOR] Conectado por {addr}")
                try:
                    msg = recv_json(conn) #recebe dados do client
                    
                    A_sub = np.array(msg.get("A_sub", []), dtype=float)#extrai do json
                    B = np.array(msg.get("B", []), dtype=float)
                    info = msg.get("info", {})

                    if A_sub.size == 0 or B.size == 0:
                        raise ValueError("Matrizes inválidas recebidas")

                    t0 = time.perf_counter()
                    C_sub = multiply_rows_parallel(A_sub, B)
                    t1 = time.perf_counter()
                    tempo_exec_ms = (t1 - t0) * 1000.0

                    resp = {
                        "C_sub": C_sub.tolist(),
                        "tempo_execucao_ms": tempo_exec_ms,
                        "eco_info": info,
                    }
                    send_json(conn, resp)
                    print(f"[SERVIDOR] Tarefa concluída. Tempo exec: {tempo_exec_ms:.2f} ms")
                except Exception as e:
                    err = {"erro": str(e)}
                    try:
                        send_json(conn, err)
                    except Exception:
                        pass
                    print(f"[SERVIDOR] Erro: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Servidor de multiplicação de matrizes")
    parser.add_argument("--host", default="127.0.0.1", help="Host para escutar (padrão: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="Porta para escutar (padrão: 5000)")
    args = parser.parse_args()
    run_server(args.host, args.port)


if __name__ == "__main__":
    main()
