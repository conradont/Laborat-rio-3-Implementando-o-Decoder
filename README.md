# Laboratório 3 — Implementando o Decoder

Implementação dos blocos centrais do **Decoder** de um Transformer: máscara causal, cross-attention (ponte Encoder–Decoder) e loop de inferência auto-regressiva.

## Objetivos de aprendizagem

1. Dominar a álgebra linear por trás do **mascaramento causal** (Look-Ahead Masking).
2. Implementar a **cross-attention** como ponte entre Encoder e Decoder.
3. Simular um **loop de geração auto-regressiva**.

## Requisitos

- Python 3.8+
- NumPy

```bash
pip install -r requirements.txt
```

## Como executar

```bash
python lab3_decoder.py
```

## Estrutura do laboratório

### Tarefa 1 — Máscara causal (Look-Ahead Mask)

- **Função:** `create_causal_mask(seq_len)`  
  Retorna matriz `[seq_len, seq_len]` com:
  - triângulo **inferior** (incluindo diagonal): `0`
  - triângulo **superior**: `-inf`

- **Fórmula de atenção usada:**  
  `Attention(Q, K, V) = softmax((Q K^T / √d_k) + M) V`

- **Teste:** Q e K fictícias → soma da máscara → Softmax. As posições “futuras” (triângulo superior) devem ficar em **0.0**.

### Tarefa 2 — Cross-Attention (Ponte Encoder–Decoder)

- **Tensores fictícios:**
  - `encoder_output`: `[batch=1, seq_len_frances=10, d_model=512]`
  - `decoder_state`: `[batch=1, seq_len_ingles=4, d_model=512]`

- **Função:** `cross_attention(encoder_out, decoder_state)`
  - Q obtido a partir de `decoder_state`
  - K e V obtidos a partir de `encoder_out`
  - Scaled Dot-Product Attention **sem** máscara causal (o decoder pode acessar toda a saída do encoder).

### Tarefa 3 — Loop de inferência auto-regressiva (mock)

- **Função:** `generate_next_token(current_sequence, encoder_out)`  
  Simula a passagem pelo Decoder e retorna um vetor de probabilidades sobre um vocabulário fictício (ex.: tamanho 10.000).

- **Loop:** `while` que:
  - chama `generate_next_token`
  - aplica **argmax** para escolher o próximo token
  - faz **append** na lista de contexto
  - **interrompe** ao gerar o token `<EOS>` e imprime a frase gerada.

## Saída esperada

O script imprime:

1. **Tarefa 1:** matriz de probabilidades após Softmax (tabela formatada) e confirmação de que o triângulo superior é 0.0.
2. **Tarefa 2:** tabela com os shapes de `encoder_output`, `decoder_state` e da saída da cross-attention.
3. **Tarefa 3:** frase gerada (sequência de tokens até `<EOS>` ou até `max_steps`).

## Exemplo de saída

Ao executar `python lab3_decoder.py`, você verá algo como:

```
============================================================
  TAREFA 1 - Prova real da Máscara Causal
============================================================

Matriz de probabilidades após Softmax
(linha i não deve 'enxergar' colunas j > i):

+----------+----------+----------+----------+----------+
|    j=0     |    j=1     |    j=2     |    j=3     |    j=4     |
+----------+----------+----------+----------+----------+
|     1.0000 |     0.0000 |     0.0000 |     0.0000 |     0.0000 |
|     0.4480 |     0.5520 |     0.0000 |     0.0000 |     0.0000 |
|     0.3649 |     0.3932 |     0.2419 |     0.0000 |     0.0000 |
|     0.0856 |     0.1948 |     0.2691 |     0.4505 |     0.0000 |
|     0.1599 |     0.2283 |     0.4142 |     0.0855 |     0.1120 |
+----------+----------+----------+----------+----------+

Verificação - posições futuras (triangular superior):
  Valores: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  Todos 0.0? True


============================================================
  TAREFA 2 - Cross-Attention (Ponte Encoder-Decoder)
============================================================

Tensores e shapes:

+-----------------------+--------------+
| encoder_output        | (1, 10, 512) |
| decoder_state         | (1, 4, 512)  |
| Saída cross_attention | (1, 4, 512)  |
+-----------------------+--------------+


============================================================
  TAREFA 3 - Loop de Inferência Auto-Regressivo
============================================================

Frase gerada (max_steps atingido):
<START> token_2436 token_4426 token_8472 token_3509 token_2028 token_3045 token_3793 token_8472 token_7717 token_8275 token_8472 token_2028 token_2028 token_3793 token_2028 token_4426 token_871 token_3793 token_8472 token_3793
```

## Explicação da saída

- **Tarefa 1 — Máscara causal:** A tabela é a matriz de *attention scores* após o Softmax. Cada linha `i` representa uma posição na sequência; cada coluna `j` é a probabilidade de atenção da posição `i` para a posição `j`. Acima da diagonal (`j > i`) todos os valores são **0.0**: a posição `i` não “enxerga” o futuro. A verificação confirma que os 10 valores do triângulo superior são zero.

- **Tarefa 2 — Cross-Attention:** A tabela mostra os *shapes* dos tensores: a saída do Encoder tem 1 batch, 10 passos de tempo (ex.: frase em francês) e 512 dimensões; o estado do Decoder tem 4 passos (ex.: tokens já gerados em inglês). A saída da cross-attention mantém o comprimento do Decoder (4) e a dimensão do modelo (512).

- **Tarefa 3 — Loop auto-regressivo:** O modelo simulado gera tokens um a um. Como os pesos são aleatórios (mock), a sequência é nonsense e normalmente atinge `max_steps` (20) sem gerar `<EOS>`. Em um modelo treinado, a geração pararia ao emitir `<EOS>` e a frase seria a sequência até esse token.

## Observações

- O loop da Tarefa 3 usa pesos aleatórios (mock); em um modelo real, o treino faria o modelo aprender quando emitir `<EOS>`.
- Para uso com GPU ou integração em projetos com PyTorch, as operações podem ser trocadas para tensores `torch` mantendo a mesma lógica.
