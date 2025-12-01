
import argparse
import os
import socket
import subprocess
import sys
import time
from typing import List, Tuple

# Dimensões das matrizes A(m x n) e B(n x p)
M = 10          # Número de linhas de A
N = 10          # Número de colunas de A / linhas de B
P = 10         # Número de colunas de B

NUM_MIN = 0
NUM_MAX = 50

SERVERS: List[Tuple[str, int]] = [("127.0.0.1", 5000), ("127.0.0.1", 5001)]


def is_port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def wait_server_up(host: str, port: int, timeout: float = 5.0, interval: float = 0.2) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if is_port_open(host, port):
            return True
        time.sleep(interval)
    return False


def start_server_process(port: int) -> subprocess.Popen:
    # Usa o mesmo Python em execução
    python_exe = sys.executable
    return subprocess.Popen([python_exe, "server.py", "--port", str(port)],
                            cwd=os.path.dirname(os.path.abspath(__file__)))


def run_client(m: int, n: int, p: int, num_min: int, num_max: int) -> int:
    python_exe = sys.executable
    proc = subprocess.run([python_exe, "client.py", 
                          "--m", str(m), 
                          "--n", str(n), 
                          "--p", str(p), 
                          "--num-min", str(num_min),
                          "--num-max", str(num_max)],
                          cwd=os.path.dirname(os.path.abspath(__file__)))
    return proc.returncode


def main() -> None:
    # Usa as variáveis de configuração definidas no topo do arquivo
    print(f"[MAIN] Configurações:")
    print(f"  - Matriz A: {M} x {N}")
    print(f"  - Matriz B: {N} x {P}")
    print(f"  - Intervalo de números: [{NUM_MIN}, {NUM_MAX})")
    print()

    started = []  # processos que este main iniciou

    try:
        # Garante servidores no ar
        for host, port in SERVERS:
            if is_port_open(host, port):
                print(f"[MAIN] Servidor já está no ar em {host}:{port}")
            else:
                print(f"[MAIN] Iniciando servidor em {host}:{port}...")
                p = start_server_process(port)
                started.append(p)
                ok = wait_server_up(host, port, timeout=8.0)
                if not ok:
                    print(f"[MAIN] Falha ao iniciar servidor {host}:{port}")
                    # encerra já iniciados e aborta
                    for proc in started:
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                    sys.exit(1)

        # Executa cliente
        print("[MAIN] Executando cliente...")
        rc = run_client(M, N, P, NUM_MIN, NUM_MAX)
        if rc != 0:
            print(f"[MAIN] Cliente retornou código {rc}")
        else:
            print("[MAIN] Cliente finalizado com sucesso.")

    finally:
        # Encerra servidores que foram iniciados por este main
        if started:
            print("[MAIN] Encerrando servidores iniciados...")
            for proc in started:
                try:
                    proc.terminate()
                except Exception:
                    pass
            # pequena espera para fechar
            time.sleep(0.5)


if __name__ == "__main__":
    main()
