<div align="center">

# 🧮 AV3 – Multiplicação Distribuída de Matrizes
Projeto da disciplina **Computação Paralela e Concorrente** (UNIFOR) — cliente + dois servidores cooperando via sockets TCP para calcular `C = A x B` de forma distribuída, com comparação contra execução **serial pura**.

</div>

## ✨ Objetivos
- Demonstrar: concorrência (threads de E/S), paralelismo (ThreadPool + NumPy interno), decomposição (linhas), agregação (reconstrução de C) e validação.
- Medir tempos distribuídos vs. tempo serial puro (implementação com três laços `matmul_serial`).
- Evidenciar ganho de desempenho e escalabilidade com aumento da dimensão da matriz.

## 📐 Como Funciona
| Etapa | Descrição |
|-------|-----------|
| Geração | Cliente cria matrizes aleatórias A(m×n) e B(n×p) |
| Decomposição | Linhas de A divididas em duas metades para cada servidor |
| Envio | Cliente envia `A_sub` + `B` para cada servidor usando protocolo JSON com prefixo de 4 bytes |
| Cálculo Servidor | Servidor paraleliza por linha (ThreadPool) e usa NumPy para multiplicações |
| Retorno | Servidor devolve `C_sub` + tempo de execução |
| Agregação | Cliente monta C e valida contra resultado serial puro |
| Registro | Salva relatório `.txt`, tempos e opcionalmente gráfico `.png` |

## 🧵 Concorrência e Paralelismo
- Cliente: 2 threads (uma por servidor) para E/S simultânea.
- Servidor: `ThreadPoolExecutor` processando linhas de `A_sub`.
- NumPy pode liberar GIL em operações de baixo nível, usando múltiplos núcleos.
- Execução serial de validação: `matmul_serial(A, B)` sem vetorização (3 laços aninhados) para linha de base justa.

## ✅ Validação
O resultado distribuído `C` é comparado com `C_check = matmul_serial(A, B)` usando `np.allclose`.
Registramos também:
- `[Tempo total do processo]` → tempo distribuído (threads + agregação)
- `[Tempo de execução serial (local)]` → tempo da multiplicação 100% serial.

## 📦 Requisitos
```text
Python 3.10+
numpy
matplotlib (opcional para gráfico)
```

Instalação (Windows PowerShell):
```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 🚀 Execução
### Opção 1 – Orquestrador
Edita parâmetros em `main.py` e roda:
```powershell
python main.py
```

### Opção 2 – Manual
Servidores:
```powershell
python server.py --port 5000
python server.py --port 5001
```
Cliente (exemplo):
```powershell
python client.py --m 6 --n 4 --p 5 --num-min 0 --num-max 10
```

Parâmetros principais (`client.py`):
| Flag | Significado | Padrão |
|------|-------------|--------|
| `--m` | Linhas de A | 6 |
| `--n` | Colunas de A / Linhas de B | 4 |
| `--p` | Colunas de B | 5 |
| `--num-min` | Valor mínimo gerado | 0 |
| `--num-max` | Valor máximo (exclusive) | 10 |
| `--timeout` | Timeout de socket (s) | 30.0 |

## 🗂 Saídas
- `resultados/resultado_<timestamp>.txt` → relatório detalhado.
- `resultados/tempos_<timestamp>.png` → gráfico de barras (se matplotlib disponível).
- `resultados/RELATORIO_SERIAL.txt` → consolidação serial vs distribuído.

## 📊 Benchmarks (5 execuções por tamanho)
| Tamanho | Média Serial (ms) | Média Distribuído (ms) | Speedup |
|---------|-------------------|------------------------|---------|
| 50×50   | 23.41             | 10.69                 | 2.19×   |
| 250×250 | 2491.18           | 62.27                 | 40.0×   |
| 500×500 | 19276.11          | 154.60                | 124.7×  |
| 1000×1000 | 276898.68       | 947.10                | 292.3×  |

Observações:
- Ganho cresce com dimensão (comunicação torna-se proporcionalmente barata).
- Tempo serial cresce ~O(m·n·p); execução distribuída mantém escalabilidade.
- Variância maior em 1000×1000 (serial) por efeitos de cache e agendamento.

## 🧪 Função Serial Pura
Trecho simplificado da implementação (3 laços):
```python
def matmul_serial(A, B):
    m, n = A.shape
    n2, p = B.shape
    if n != n2:
        raise ValueError("Dimensões incompatíveis")
    C = np.zeros((m, p), dtype=float)
    for i in range(m):
        for k in range(p):
            s = 0.0
            for j in range(n):
                s += float(A[i, j]) * float(B[j, k])
            C[i, k] = s
    return C
```

## 🧱 Protocolo de Comunicação
- Formato: `[4 bytes length] + JSON`.
- Envio: `{ "A_sub": [...], "B": [...], "info": { ... } }`.
- Resposta: `{ "C_sub": [...], "tempo_execucao_ms": <float> }`.
- Robustez simples: exceções logadas; cliente fornece zeros em caso de falha.

## 🛠 Estrutura dos Principais Arquivos
| Arquivo | Papel |
|---------|-------|
| `client.py` | Orquestra distribuição, threads, validação e relatório |
| `server.py` | Recebe submatriz, paraleliza linhas, retorna resultado parcial |
| `main.py` | Inicializa dois servidores e dispara cliente |
| `requirements.txt` | Dependências do projeto |
| `resultados/` | Relatórios e gráficos gerados |

## 🔒 Considerações Técnicas
- Uso de `threading.Lock` para proteger lista compartilhada de resultados.
- `np.allclose` com tolerância padrão garante robustez numérica.
- `matmul_serial` evita otimizações nativas para linha de base justa.
- Possível evolução: mais servidores, divisão dinâmica, compressão de payload, uso de processos ou async I/O.

## 🚧 Possíveis Melhorias Futuras
- Balanceamento adaptativo (não apenas metade/metade).
- Ajuste explícito de `max_workers` no servidor.
- Suporte a mais de 2 servidores (lista configurável).
- Modo benchmark automático gerando tabela e gráfico de speedup.
- Serialização binária (msgpack / struct arrays) para menos overhead.

## 📚 Referência
Material de Aula 08 (AVA) – Conteúdo base para implementação distribuída e conceitos de desempenho.

---
Feito para fins acadêmicos. Contribuições e extensões são bem-vindas! 🎓

