# ROTEIRO DO VÍDEO - TRABALHO MLP (IA 2026)

> **Como usar este arquivo:** cada seção corresponde a um slide do template, na ordem
> exata exigida (a ordem NÃO pode ser alterada). Para cada slide você tem:
> - **[MOSTRAR]** → o que aparece na tela (slide, código ou terminal)
> - **[FALA]** → o texto que você narra
> - **[CÓDIGO: arquivo / linhas]** → onde está o trecho que você deve abrir e apontar
>
> **Regras do vídeo (especificação):**
> - Duração: mínimo 10 min, máximo 20 min (vídeo acelerado perde nota; voz sempre em velocidade normal)
> - Todos os integrantes devem aparecer (janela com a imagem) e explicar algo
> - Slides do template NÃO podem ser alterados; slides extras são permitidos
> - Usar SOMENTE o conjunto CARACTERES COMPLETO no vídeo (Fausett e portas lógicas não entram)
> - Todo artefato deve ter nome e nº USP de todos os integrantes

---

## ⚙️ ARQUIVOS DO PROJETO (para sua referência)

| Arquivo | O que contém |
|---------|--------------|
| `src/Models/mlp.py` | A rede MLP: forward, backward, fit, predict, export, load_weights |
| `src/Models/activations.py` | Funções de ativação (tanh, sigmoid) e suas derivadas |
| `src/Training/complete_characters.py` | Script principal: carrega dados, treina, testa, gera gráficos e busca |

**Como rodar (sempre de dentro da pasta MLP):**
```
cd MLP
python -m src.Training.complete_characters
```

---

# SLIDE 1 — CAPA

**[MOSTRAR]** Slide de capa com título do trabalho, nomes e números USP de todos os integrantes.

**[FALA]**
"Olá, somos o grupo [nomes]. Neste vídeo apresentamos nossa implementação de uma rede
neural Multilayer Perceptron, ou MLP, feita do zero em Python, sem bibliotecas de redes
neurais, para resolver o problema de reconhecimento de caracteres usando o conjunto
CARACTERES COMPLETO."

---

# SLIDE 2 e 3 — ESTRUTURAS DE DADOS

### PARTE 1 — Estrutura geral

**[MOSTRAR]** Slide com os tópicos da estrutura.

**[FALA]**
"A implementação foi feita em Python, usando apenas a biblioteca NumPy para as operações
com matrizes. As camadas da rede são representadas por matrizes de pesos e vetores de bias.
Não criamos objetos 'Camada' ou 'Neurônio' separados: o fluxo de informação acontece
através de cálculos matriciais sequenciais, o que torna o processamento eficiente."

### PARTE 2 — Carregamento e camada de entrada

**[CÓDIGO: `complete_characters.py`, linhas 22–27]**
```python
X = np.load("data/complete_characters/X.npy")
y = np.load("data/complete_characters/Y_classe.npy")
X = X.reshape(X.shape[0], X.shape[1] * X.shape[2])
y = (y*2) - 1
```

**[FALA]**
"Aqui carregamos os dados. O X contém os pixels de cada caractere. Como cada imagem é uma
matriz de 9 por 7, fazemos um reshape para achatar em um vetor de 63 valores, que é a
entrada da rede. O Y já vem em formato one-hot encoding: cada letra é um vetor de 26
posições, onde só a posição da letra correta é 1 e o resto é 0. Por fim, fazemos
'y vezes 2 menos 1' para converter os rótulos de zero e um para menos um e um, casando
com a faixa de saída da função tanh que usamos."

**[RELAÇÃO COM O PROBLEMA]**
"Cada letra do alfabeto é representada por esses 63 pixels. A rede vai aprender os padrões
nesses pixels para reconhecer qual letra está sendo apresentada."

### PARTE 3 — Separação dos conjuntos

**[CÓDIGO: `complete_characters.py`, linhas 30–52]**
```python
np.random.seed(42)
indices = np.arange(X.shape[0])
np.random.shuffle(indices)
...
qtd_teste = 120
qtd_validacao = 100
teste_x = X_embaralhado[-qtd_teste:]
val_x   = X_embaralhado[-(qtd_teste + qtd_validacao):-qtd_teste]
training_x = X_embaralhado[:-(qtd_teste + qtd_validacao)]
```

**[FALA]**
"Os dados são embaralhados com uma semente fixa, 42, para o resultado ser reprodutível.
Depois separamos em três conjuntos: 1106 amostras para treino, 100 para validação e 120
para teste. A validação serve para a parada antecipada, e o teste para avaliar o
desempenho final com dados que a rede nunca viu."

### PARTE 4 — Camada oculta (inicialização dos pesos)

**[CÓDIGO: `mlp.py`, linhas 21–24]**
```python
rng = np.random.RandomState(12)
self.weight_h = rng.normal(loc=0.0, scale=0.1, size=(num_neurons_hidden, num_features))
self.bias_h = np.zeros(num_neurons_hidden)
```

**[FALA]**
"A camada oculta tem 80 neurônios. A matriz weight_h tem dimensão 80 por 63, conectando
cada um dos 80 neurônios às 63 entradas. O bias_h é um vetor de 80 posições, um por
neurônio. Os pesos começam com valores pequenos e aleatórios, de uma distribuição normal
com média zero e desvio 0.1, e os bias começam zerados."

**[RELAÇÃO COM O PROBLEMA]**
"Essa camada extrai características intermediárias dos caracteres, como traços verticais,
horizontais e curvas, que ajudam a diferenciar as letras."

### PARTE 5 — Camada de saída

**[CÓDIGO: `mlp.py`, linhas 26–28]**
```python
self.weight_out = rng.normal(loc=0.0, scale=0.1, size=(num_classes, num_neurons_hidden))
self.bias_out = np.zeros(num_classes)
```

**[FALA]**
"A camada de saída tem 26 neurônios, um para cada letra de A a Z. A matriz weight_out tem
dimensão 26 por 80, conectando os 26 neurônios de saída aos 80 da camada oculta."

**[RELAÇÃO COM O PROBLEMA]**
"São 26 classes possíveis, as letras de A a Z. Cada neurônio de saída corresponde a uma
letra, e a letra reconhecida é a do neurônio com maior ativação."

### PARTE 6 — Salvamento dos pesos iniciais

**[CÓDIGO: `mlp.py`, linhas 31–36]**
```python
pd.DataFrame(self.weight_h).to_csv('.../weight_h_inicial.csv', ...)
pd.DataFrame(self.weight_out).to_csv('.../weight_out_inicial.csv', ...)
...
```

**[FALA]**
"Os pesos iniciais são salvos em arquivos CSV, o que atende a um dos requisitos de saída do
trabalho e nos permite comparar depois com os pesos já treinados. Resumindo as dimensões:
weight_h é 80 por 63, bias_h tem 80 elementos, weight_out é 26 por 80 e bias_out tem 26."

---

# SLIDE 4 — FEEDFORWARD E CÁLCULO DO ERRO

**[CÓDIGO: `mlp.py`, método `forward`, linhas 40–49]**
```python
def forward(self, x):
    z_h = np.dot(x, self.weight_h.T) + self.bias_h
    a_h = self.activation_function(z_h)
    z_out = np.dot(a_h, self.weight_out.T) + self.bias_out
    a_out = self.activation_function(z_out)
    return a_h, a_out
```

**[FALA FEEDFORWARD]**
"O feedforward é a fase em que os dados passam pela rede, da entrada até a saída. Primeiro
multiplicamos a entrada pelos pesos da camada oculta, somamos o bias e aplicamos a tanh.
Isso dá a ativação da camada oculta, o a_h. Depois repetimos: multiplicamos essa ativação
pelos pesos da camada de saída, somamos o bias e aplicamos a tanh de novo, gerando a_out,
que é a predição da rede."

**[CÓDIGO: `mlp.py`, dentro do `fit`, linha 122]**
```python
loss = np.mean((y - a_out) ** 2)
```

**[FALA CÁLCULO DO ERRO]**
"Para medir o erro da rede usamos o Erro Quadrático Médio, o MSE. Calculamos a diferença
entre a saída da rede e o valor esperado, elevamos ao quadrado e tiramos a média. Quanto
menor esse valor, melhor a rede está. Esse erro é calculado a cada época e guardado para
gerar o gráfico de convergência."

---

# SLIDE EXTRA — FUNÇÕES DE ATIVAÇÃO

**[CÓDIGO: `activations.py`, linhas 17–26]**
```python
def tanh(z):
    return np.tanh(z)

def tanh_derivative(a):
    return 1.0 - np.power(a, 2)
```

**[FALA]**
"A função de ativação que usamos é a tangente hiperbólica, a tanh. Ela mapeia qualquer
valor para o intervalo de menos um a um, o que combina com nosso one-hot encoding que
também usa menos um e um. No arquivo activations.py, a tanh apenas chama o np.tanh. Para o
backpropagation precisamos da derivada da tanh, que é um menos o quadrado do valor já
ativado, e no código aparece como 1.0 menos np.power de a ao quadrado. Escolhemos a tanh
em vez da sigmoide porque a saída é centrada em zero, o que ajuda o treino a convergir mais
rápido com dados normalizados entre menos um e um."

---

# SLIDE 5 — BACKPROPAGATION: CÁLCULO DO ERRO (CAMADA DE SAÍDA)

**[CÓDIGO: `mlp.py`, método `backward`, linhas 65–73]**
```python
d_loss__d_a_out = 2. * (a_out - y) / y.shape[0]      # derivada do MSE
d_a_out__d_z_out = self.derivative_activation_function(a_out)  # derivada da tanh
delta_out = d_loss__d_a_out * d_a_out__d_z_out       # delta de saída
d_loss__dw_out = np.dot(delta_out.T, a_h)            # gradiente dos pesos
d_loss__db_out = np.sum(delta_out, axis=0)           # gradiente do bias
```

**[FALA]**
"O backpropagation começa pela camada de saída. Primeiro calculamos a derivada do erro MSE
em relação à saída da rede: duas vezes a diferença entre saída e valor esperado, dividido
pelo número de amostras. Depois a derivada da tanh, que é um menos o quadrado do valor
ativado. Multiplicando as duas, obtemos o delta de saída, que é o sinal de erro consolidado
na última camada e indica o quanto cada neurônio de saída errou. Por fim, calculamos os
gradientes: o dos pesos é o produto entre o delta transposto e a ativação da camada oculta,
e o do bias é a soma dos deltas. Esses gradientes serão usados para atualizar os pesos."

---

# SLIDE 6 — BACKPROPAGATION: CONTRIBUIÇÃO DO ERRO (CAMADA ESCONDIDA)

**[CÓDIGO: `mlp.py`, método `backward`, linhas 80–88]**
```python
d_loss__a_h = np.dot(delta_out, self.weight_out)     # propaga o erro de volta
d_a_h__d_z_h = self.derivative_activation_function(a_h)  # derivada da tanh
d_loss__d_w_h = np.dot((d_loss__a_h * d_a_h__d_z_h).T, x)
d_loss__d_b_h = np.sum((d_loss__a_h * d_a_h__d_z_h), axis=0)
```

**[FALA]**
"Agora precisamos saber quanto a camada escondida contribuiu para o erro. O problema é que,
diferente da saída, os neurônios escondidos não têm um alvo direto: não sabemos qual
deveria ser a saída deles. A solução é propagar o erro de volta. Pegamos o delta de saída e
multiplicamos pelos pesos da camada de saída, distribuindo o erro para cada neurônio oculto
conforme sua conexão com a saída. Depois multiplicamos pela derivada da tanh na camada
oculta e calculamos os gradientes dos pesos e bias dessa camada. Esse é o conceito central
do backpropagation: como não há alvo direto na camada escondida, estimamos seu erro
propagando o erro da saída para trás através dos pesos."

---

# SLIDE 7 — ATUALIZAÇÃO DOS PESOS SINÁPTICOS

**[CÓDIGO: `mlp.py`, dentro do `fit`, linhas 116–119]**
```python
self.weight_h -= learning_rate * grad_w_h
self.bias_h -= learning_rate * grad_b_h
self.weight_out -= learning_rate * grad_w_out
self.bias_out -= learning_rate * grad_b_out
```

**[FALA]**
"A atualização dos pesos é a etapa final de cada ciclo, depois do feedforward e do
backpropagation. O objetivo é ajustar os pesos e bias para que o erro diminua na próxima
passagem. Usamos o gradiente descendente: movemos cada peso na direção oposta ao seu
gradiente. A fórmula é peso novo igual a peso antigo menos a taxa de aprendizado vezes o
gradiente. A taxa, que no nosso caso é 0.1, controla o tamanho do passo: muito alta faz a
rede oscilar, muito baixa deixa o treino lento. No código atualizamos os quatro conjuntos
de parâmetros, e isso se repete a cada época até convergir ou disparar a parada antecipada."

---

# SLIDE 8 — RESPOSTA DE RECONHECIMENTO DE CARACTERE

**[CÓDIGO: `complete_characters.py`, linhas 77–80]**
```python
real = np.argmax(teste_y[i])
previsto = np.argmax(mlp.predict(teste_x[i]))
confusao[real][previsto] += 1
```

**[FALA]**
"Depois do feedforward, a camada de saída produz um vetor com 26 ativações, uma por letra.
Como usamos tanh, cada ativação fica entre menos um e um, e quanto mais perto de um, maior
a confiança da rede naquela letra. Para descobrir qual letra a rede reconheceu, fazemos
três passos: pegamos o vetor de ativações da saída; encontramos o neurônio de maior
ativação usando o argmax do NumPy, que devolve o índice do maior valor; e mapeamos esse
índice para a letra, onde índice 0 é A, 1 é B, e assim até 25, que é Z. No código, isso
aparece no cálculo da acurácia e na matriz de confusão, comparando o índice previsto com o
índice real."

---

# SLIDE 9 — DETERMINAÇÃO DE PARÂMETROS

**[FALA — Como são determinados]**
"Os parâmetros são definidos diretamente no código, no arquivo complete_characters.py.
Não usamos interface gráfica nem biblioteca de otimização automática. A busca pelos
melhores valores é feita por um Grid Search, implementado manualmente no próprio script."

**[FALA — Parâmetros fixos pelo problema]**
"Alguns parâmetros são fixos: a entrada tem 63 neurônios, porque a imagem é 9 por 7, e a
saída tem 26, uma por letra. A função tanh foi escolhida porque os dados estão entre menos
um e um."

**[CÓDIGO: `complete_characters.py`, linhas 54–60]**
```python
mlp = NeuralMLP(num_features=X.shape[1], num_classes=26, num_neurons_hidden=80,
                activation_function=...tanh, derivative_activation_function=...tanh_derivative)
mlp.fit(training_x, training_y, epochs=5000, learning_rate=0.1,
        X_val=val_x, y_val=val_y, patience=100)
```

**[FALA — Parâmetros que podemos variar]**
"Os parâmetros que podemos variar são: número de neurônios na camada oculta, taxa de
aprendizado, número máximo de épocas, a paciência da parada antecipada, a escala de
inicialização dos pesos e a semente aleatória."

---

# SLIDE 10 (EXTRA) — BUSCA DE PARÂMETROS (GRID SEARCH)

**[CÓDIGO: `complete_characters.py`, bloco `FAZER_BUSCA`, linhas ~190–230]**
```python
neuronios_testar = [40, 60, 80, 100]
taxas_testar = [0.05, 0.1, 0.2]
for n_neuronios in neuronios_testar:
    for taxa in taxas_testar:
        mlp_busca = NeuralMLP(..., num_neurons_hidden=n_neuronios)
        mlp_busca.fit(..., learning_rate=taxa, patience=100)
        # mede acurácia no teste e guarda em resultados[]
```

**[FALA]**
"Para escolher os melhores valores, implementamos um Grid Search. Definimos quatro
quantidades de neurônios, 40, 60, 80 e 100, e três taxas de aprendizado, 0.05, 0.1 e 0.2,
testando todas as 12 combinações. Para cada uma, criamos uma rede nova, treinamos com
parada antecipada e medimos a acurácia no teste. Tudo é salvo no arquivo
busca_parametros.csv."

---

# SLIDE 11 (EXTRA) — RESULTADOS E ANÁLISE DA BUSCA

**[MOSTRAR]** Tabela de resultados (do `busca_parametros.csv`).

| Neurônios \ Taxa | 0.05 | 0.10 | 0.20 |
|------------------|------|------|------|
| **40**  | 91.67% | 85.83% | 82.50% |
| **60**  | 89.17% | 89.17% | 87.50% |
| **80**  | 92.50% | **94.17%** ⭐ | 93.33% |
| **100** | 89.17% | 90.83% | 80.00% |

**[FALA — Resultados]**
"Rodando as 12 combinações, a melhor foi 80 neurônios com taxa 0.1, atingindo 94,17% de
acurácia no teste."

**[FALA — Análise]**
"Analisando os dados, o número de neurônios 80 foi o melhor em todas as taxas, sempre acima
de 92%. Com 40 a rede tinha capacidade limitada, e com 100 não houve ganho; pelo contrário,
com taxa 0.2 caiu para 80%. Sobre a taxa, com 80 neurônios a 0.1 foi a ideal, mas taxas
altas combinadas com muitos neurônios causaram instabilidade. A conclusão é que a
combinação dos dois parâmetros importa mais do que cada um isolado, e 80 neurônios com taxa
0.1 foi o melhor equilíbrio para esse problema."

---

# SLIDE 12 — DINÂMICA DE TREINAMENTO E TESTE

**[FALA — Visão geral]**
"Aqui mostramos a dinâmica de treinamento e teste com o conjunto CARACTERES COMPLETO. São
1326 amostras no total: 1106 de treino, 100 de validação e 120 de teste. O treino é em
lote, ou seja, toda a base passa pela rede a cada época. O teste usa as 120 amostras que a
rede nunca viu."

**[FALA — Hardware]**
"Os experimentos rodaram em um notebook com processador Intel Core Ultra 7 165U de 12
núcleos, 32 GB de RAM, Windows 11 e Python 3.13, usando apenas NumPy e Pandas, sem GPU."

**[MOSTRAR]** Tabela tempo × parâmetros (preencher com a coluna `tempo_segundos` do CSV após rodar).

| Neurônios | Taxa | Épocas | Tempo (s) | Acurácia |
|-----------|------|--------|-----------|----------|
| 40 | 0.05 | 2000 | _preencher_ | 91.67% |
| 80 | 0.10 | 1660 | _preencher_ | 94.17% |
| 100 | 0.20 | 990 | _preencher_ | 80.00% |

**[FALA — Análise do tempo]**
"Na tabela comparamos o tempo de treino variando os parâmetros. _[preencher com a leitura
real: ex. mais neurônios aumentam o tempo por época; a parada antecipada reduziu o tempo
total nas configurações que pararam antes das 2000 épocas]._"

---

# SLIDE 13 — TREINAMENTO E PARADA ANTECIPADA

**[FALA — Conceito e conjuntos]**
"Lembrando que o erro minimizado é o Erro Quadrático Médio na saída da rede. Os conjuntos
são: treino com 1106 amostras, validação com 100 e teste com 120. A validação é usada pela
parada antecipada."

**[CÓDIGO: `mlp.py`, dentro do `fit`, linhas 125–151]** (bloco da parada antecipada)
```python
if val_loss < melhor_erro_val:
    melhor_erro_val = val_loss
    epocas_sem_melhora = 0
    melhor_pesos = {...}        # salva os melhores pesos
else:
    epocas_sem_melhora += 1
if epocas_sem_melhora >= patience:
    # restaura melhores pesos e para
    break
```

**[FALA — Como implementei]**
"No método fit, a cada época eu calculo o erro de validação. Se ele melhorou, salvo esses
pesos como os melhores e zero um contador. Se não melhorou, incremento o contador. Quando
ele passa da paciência, 100 épocas sem melhora, eu paro e restauro os melhores pesos
salvos. Isso evita overfitting."

**[MOSTRAR — Execução 1 (convergência limpa) — terminal/gráfico]**
```
Época 0:    Treino = 1.1511, Validação = 0.1706
Época 1000: Treino = 0.0031, Validação = 0.0280
Época 1500: Treino = 0.0023, Validação = 0.0269
Parada antecipada na época 1659
Acurácia teste: 94.17%
```

**[FALA — Convergência limpa + ambiente dificultado]**
"Nesta primeira execução, com 80 neurônios e taxa 0.1, a convergência foi limpa: treino e
validação caíram juntos e estabilizaram, sem grandes oscilações. Como o problema é simples
para a rede, a parada só disparou na época 1659. Como a especificação sugere, quando a
convergência é tão suave, vale dificultar o ambiente. Então fizemos uma segunda execução
adicionando ruído aos dados de treino, e a convergência ficou mais instável, deixando o
papel da parada antecipada mais evidente."

**[MOSTRAR]** Os dois gráficos de convergência lado a lado (limpo x com ruído).

---

# SLIDE 14 — MATRIZ DE CONFUSÃO

**[CÓDIGO: `complete_characters.py`, linhas 83–88]**
```python
confusao = np.zeros((26,26))
for i in range(qtd_teste):
    real = np.argmax(teste_y[i])
    previsto = np.argmax(mlp.predict(teste_x[i]))
    confusao[real][previsto] += 1
```

**[FALA — O que é]**
"A matriz de confusão é uma grade 26 por 26, uma linha e uma coluna por letra. A linha é a
classe real e a coluna é a prevista. Os valores na diagonal são acertos; fora dela, são
confusões, quando a rede troca uma letra por outra. No código, percorremos cada amostra de
teste, pegamos a classe real e a prevista com argmax, e incrementamos a posição
correspondente."

**[MOSTRAR]** Três matrizes em condições diferentes:
1. Configuração ideal (80 neur., taxa 0.1, COM parada antecipada) — `matriz_confusao.png`
2. Treino completo SEM parada antecipada (5000 épocas)
3. Configuração instável (100 neur., taxa 0.2)

**[FALA — Narrando as matrizes]**
"Na configuração ideal, com parada antecipada, a diagonal está bem marcada e há poucos
erros, com 94% de acurácia. Na execução sem parada antecipada, deixando rodar as 5000
épocas, observamos [comentar se houve mais erros por overfitting]. Já na configuração
instável, com 100 neurônios e taxa 0.2, aparecem mais valores fora da diagonal, indicando
mais confusões entre letras, e a acurácia caiu para 80%. Comparando as três, fica claro
como a escolha dos parâmetros e o uso da parada antecipada afetam diretamente a qualidade
do reconhecimento."

> **Para gerar as 3 matrizes:** rode 3 vezes mudando as condições e renomeie o
> `DATA/matriz_confusao.png` entre cada execução (ex.: `matriz_ideal.png`,
> `matriz_sem_parada.png`, `matriz_instavel.png`).
> - Sem parada antecipada: no `mlp.fit(...)` remova `X_val=val_x, y_val=val_y` (treina as 5000 épocas).
> - Instável: troque `num_neurons_hidden=100` e `learning_rate=0.2`.

---

# SLIDE 15 — IMPLEMENTAÇÕES ADICIONAIS (VARIAÇÃO AUTORAL: RUÍDO)

**[CÓDIGO: `complete_characters.py`, função `adicionar_ruido`, linhas 11–19]**
```python
def adicionar_ruido(X, intensidade=0.1):
    ruido = np.random.normal(0, intensidade, X.shape)
    X_ruidoso = X + ruido
    X_ruidoso = np.clip(X_ruidoso, -1, 1)
    return X_ruidoso
```

**[FALA]**
"Como variação autoral do conjunto de teste, implementamos um teste de robustez com ruído.
A função adicionar_ruido soma ruído gaussiano aos pixels e mantém os valores entre menos um
e um. Testamos a rede com intensidades crescentes de ruído, de 0% a 50%, e medimos como a
acurácia cai. Isso mostra o quanto a rede aguenta distorção antes de errar."

**[MOSTRAR]** Gráfico `DATA/grafico_ruido.png` (acurácia vs ruído) + tabela `teste_ruido.csv`.

> **Para gerar:** mude `TESTAR_RUIDO = True` no `complete_characters.py` e rode.

---

# SLIDE FINAL — ENCERRAMENTO

**[FALA]**
"Para concluir: implementamos uma MLP do zero, com uma camada escondida, treinada por
backpropagation com gradiente descendente, minimizando o erro quadrático médio.
Implementamos parada antecipada, conjunto de validação, busca de parâmetros e um teste
autoral de robustez com ruído. A melhor configuração atingiu 94,17% de acurácia no
reconhecimento das 26 letras. Obrigado."

---

## ✅ CHECKLIST DE CONCEITOS — ONDE ESTÁ CADA UM (para o checklist do trabalho)

| Conceito (obrigatório) | Arquivo | Linhas principais |
|------------------------|---------|-------------------|
| Uma camada escondida | `mlp.py` | 21–28 (weight_h / weight_out) |
| Erro minimizado = MSE | `mlp.py` | 122 (`loss = np.mean((y - a_out)**2)`) |
| Otimização = Gradiente Descendente | `mlp.py` | 116–119 |
| Parada antecipada | `mlp.py` | 125–151 |
| Busca de parâmetros | `complete_characters.py` | bloco `FAZER_BUSCA` |
| Variação autoral do teste (ruído) | `complete_characters.py` | `adicionar_ruido` + bloco `TESTAR_RUIDO` |

| Conceito (opcional) | Implementado? |
|---------------------|---------------|
| Outros métodos de otimização | NÃO |
| Outras funções de perda | NÃO |
| Hold out / validação cruzada | Hold out SIM (treino/val/teste) |
| Teste com outros conjuntos | (Fausett no `main.py`, secundário) |
| Classificação binária | NÃO |
| CNN | NÃO |
