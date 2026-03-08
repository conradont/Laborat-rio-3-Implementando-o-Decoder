"""
Laboratório 3 - Implementando o Decoder
Decoder do Transformer: máscara causal, cross-attention e loop auto-regressivo.
Usa NumPy (sem dependência de PyTorch). Para GPU/tensores, troque por torch.
"""

import numpy as np
import math

# -----------------------------------------------------------------------------
# Formatação de tabelas para saída no console
# -----------------------------------------------------------------------------

def formatar_matriz(M, num_decimais=4, col_width=10):
    """Formata uma matriz 2D com bordas e colunas alinhadas (ASCII)."""
    n_lin, n_col = M.shape
    fmt = f"{{:>{col_width}.{num_decimais}f}}"
    linhas = []
    for i in range(n_lin):
        cells = [fmt.format(float(M[i, j])) for j in range(n_col)]
        linhas.append(" | ".join(cells))
    sep = "-" * col_width
    top = "+" + "+".join([sep] * n_col) + "+"
    header = "| " + " | ".join([f"j={j}".center(col_width) for j in range(n_col)]) + " |"
    mid = "+" + "+".join([sep] * n_col) + "+"
    bot = "+" + "+".join([sep] * n_col) + "+"
    return "\n".join([top, header, mid] + ["| " + ln + " |" for ln in linhas] + [bot])


def formatar_tabela_shapes(itens):
    """Formata uma tabela de nomes e shapes (lista de (nome, shape)) em ASCII."""
    names = [x[0] for x in itens]
    shapes = [str(x[1]) for x in itens]
    w_name = max(len(n) for n in names) + 2
    w_shape = max(len(s) for s in shapes) + 2
    top = "+" + "-" * w_name + "+" + "-" * w_shape + "+"
    mid = "+" + "-" * w_name + "+" + "-" * w_shape + "+"
    bot = "+" + "-" * w_name + "+" + "-" * w_shape + "+"
    linhas = [f"| {n:<{w_name-2}} | {s:^{w_shape-2}} |" for n, s in zip(names, shapes)]
    return "\n".join([top] + linhas + [bot])


def softmax(x, axis=-1):
    """Softmax estável (subtrai o máximo para evitar overflow)."""
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


# =============================================================================
# TAREFA 1: Máscara Causal (Look-Ahead Mask)
# =============================================================================

def create_causal_mask(seq_len):
    """
    Retorna uma matriz causal [seq_len, seq_len]:
    - Triangular inferior (incluindo diagonal): 0
    - Triangular superior: -infinito
    """
    mask = np.triu(np.ones((seq_len, seq_len)), k=1).astype(bool)
    M = np.where(mask, float('-inf'), 0.0)
    return M


def teste_mascara_causal():
    """Prova real: Q @ K^T + M, depois Softmax -> posições futuras devem ser 0.0"""
    seq_len = 5
    d_k = 8

    # Matrizes fictícias Q e K
    Q = np.random.randn(seq_len, d_k)
    K = np.random.randn(seq_len, d_k)

    # Atenção: (Q @ K^T) / sqrt(d_k)
    scores = (Q @ K.T) / math.sqrt(d_k)
    M = create_causal_mask(seq_len)
    scores_masked = scores + M
    probs = softmax(scores_masked, axis=-1)

    print("\n" + "=" * 60)
    print("  TAREFA 1 - Prova real da Máscara Causal")
    print("=" * 60)
    print("\nMatriz de probabilidades após Softmax")
    print("(linha i não deve 'enxergar' colunas j > i):\n")
    print(formatar_matriz(probs, num_decimais=4, col_width=10))
    triu_mask = np.triu(np.ones((seq_len, seq_len)), k=1).astype(bool)
    vals = probs[triu_mask].tolist()
    print("\nVerificação - posições futuras (triangular superior):")
    print(f"  Valores: {vals}")
    print(f"  Todos 0.0? {all(v == 0.0 for v in vals)}")
    print()


# =============================================================================
# TAREFA 2: Cross-Attention (Ponte Encoder-Decoder)
# =============================================================================

# Dimensões
batch_size = 1
seq_len_frances = 10
seq_len_ingles = 4
d_model = 512
d_k = 64  # dimensão das keys

# Tensores fictícios
encoder_output = np.random.randn(batch_size, seq_len_frances, d_model)   # [1, 10, 512]
decoder_state = np.random.randn(batch_size, seq_len_ingles, d_model)     # [1, 4, 512]

# Matrizes de projeção arbitrárias (Q, K, V)
W_q = np.random.randn(d_model, d_k)
W_k = np.random.randn(d_model, d_k)
W_v = np.random.randn(d_model, d_model)


def cross_attention(encoder_out, decoder_state):
    """
    Cross-Attention: Decoder consulta a memória do Encoder.
    Q = decoder_state @ W_q; K = encoder_out @ W_k; V = encoder_out @ W_v.
    Scaled Dot-Product Attention, SEM máscara causal.
    """
    Q = decoder_state @ W_q   # [batch, seq_ingles, d_k]
    K = encoder_out @ W_k     # [batch, seq_frances, d_k]
    V = encoder_out @ W_v     # [batch, seq_frances, d_model]

    d_k_val = Q.shape[-1]
    # Q: (batch, seq_ingles, d_k), K^T: (batch, d_k, seq_frances) -> scores (batch, seq_ingles, seq_frances)
    scores = np.matmul(Q, np.swapaxes(K, -2, -1)) / math.sqrt(d_k_val)
    attn_weights = softmax(scores, axis=-1)
    out = attn_weights @ V  # [batch, seq_ingles, d_model]
    return out


def teste_cross_attention():
    out = cross_attention(encoder_output, decoder_state)
    print("\n" + "=" * 60)
    print("  TAREFA 2 - Cross-Attention (Ponte Encoder-Decoder)")
    print("=" * 60)
    print("\nTensores e shapes:\n")
    print(formatar_tabela_shapes([
        ("encoder_output", encoder_output.shape),
        ("decoder_state", decoder_state.shape),
        ("Saída cross_attention", out.shape),
    ]))
    print()


# =============================================================================
# TAREFA 3: Loop de Inferência Auto-Regressivo (Mock)
# =============================================================================

VOCAB_SIZE = 10_000
EOS_ID = 1
START_ID = 0

W_logits = np.random.randn(d_model, VOCAB_SIZE)


def generate_next_token(current_sequence, encoder_out):
    """
    Mock: simula a passagem pelo Decoder.
    current_sequence: lista de tokens já gerados (ex: ["<START>", "O", "rato"])
    encoder_out: saída do Encoder [1, seq_encoder, 512]
    Retorna: vetor de probabilidades de tamanho VOCAB_SIZE.
    """
    seq_len_dec = len(current_sequence)
    decoder_state = np.random.randn(1, seq_len_dec, d_model)
    context = cross_attention(encoder_out, decoder_state)
    last_hidden = context[:, -1, :]   # [1, d_model]
    logits = last_hidden @ W_logits    # [1, VOCAB_SIZE]
    probs = softmax(logits, axis=-1).squeeze(0)
    return probs


def loop_inferencia_autoregressiva(encoder_out, max_steps=20):
    """
    Loop: a cada passo chama generate_next_token, argmax, append;
    para quando gerar <EOS> e imprime a frase final.
    """
    id_to_token = {0: "<START>", 1: "<EOS>"}
    for i in range(2, min(VOCAB_SIZE, 100)):
        id_to_token[i] = f"token_{i}"

    current_sequence = ["<START>"]
    step = 0

    print("\n" + "=" * 60)
    print("  TAREFA 3 - Loop de Inferência Auto-Regressivo")
    print("=" * 60 + "\n")

    while step < max_steps:
        probs = generate_next_token(current_sequence, encoder_out)
        next_id = int(np.argmax(probs))
        next_token = id_to_token.get(next_id, f"token_{next_id}")
        current_sequence.append(next_token)
        step += 1

        if next_id == EOS_ID:
            print("Frase gerada (até <EOS>):")
            print("  " + " ".join(current_sequence))
            return current_sequence

    print("Frase gerada (max_steps atingido):")
    print("  " + " ".join(current_sequence))
    return current_sequence


# =============================================================================
# Execução
# =============================================================================

if __name__ == "__main__":
    teste_mascara_causal()
    teste_cross_attention()
    loop_inferencia_autoregressiva(encoder_output)
