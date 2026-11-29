# Automação Predial Inteligente

Pipeline de Ciência de Dados, de ponta a ponta, para prever se uma sala está **ocupada ou vazia** a partir de sensores ambientais IoT, com o objetivo de automatizar o desligamento do ar-condicionado (HVAC) e da iluminação e reduzir custos de energia.

Projeto Avaliativo do módulo único de **Integração de IA com Dados** (SCTEC Aperfeiçoar).

**Autor:** Amarildo Xavier Marchi
**Vídeo de apresentação:** [assistir no Google Drive](https://drive.google.com/file/d/1Z02aUsoPy7QiGfLAwEvH-uWhNeuBmaIM/view?usp=sharing)

![Pipeline do projeto](docs/pipeline.png)

---

## 1. Qual problema o projeto resolve

Um complexo industrial tem sensores de temperatura, umidade, luz e CO<sub>2</sub> em salas técnicas e escritórios. Sem saber se há gente na sala, o ar-condicionado e a luz ficam ligados sem necessidade. O projeto responde a uma pergunta binária:

* `Occupancy = 1`: ambiente ocupado.
* `Occupancy = 0`: ambiente desocupado.

Foram comparados dois classificadores supervisionados, **KNN** e **Árvore de Decisão**, e o notebook termina com a recomendação de qual adotar.

## 2. Base de dados

**Occupancy Detection Dataset** (UCI Machine Learning Repository), fornecida no enunciado como `occupancy_completo.csv`. São **20.560 leituras** (uma por minuto, de 02/02/2015 a 18/02/2015, 17 dias, incluindo dois fins de semana) e 7 colunas:

| Coluna            | Descrição                                                    |
| ----------------- | -------------------------------------------------------------- |
| `date`          | Data e hora da leitura (descartada antes da modelagem)         |
| `Temperature`   | Temperatura (°C)                                              |
| `Humidity`      | Umidade relativa do ar (%)                                     |
| `Light`         | Luminosidade (lux)                                             |
| `CO2`           | Concentração de CO<sub>2</sub> (ppm)                         |
| `HumidityRatio` | Razão de umidade, calculada a partir de temperatura e umidade |
| `Occupancy`     | **Alvo**: 0 = desocupado (76,9%), 1 = ocupado (23,1%)    |

O arquivo fica em `data/occupancy_completo.csv` (caminho relativo), exatamente como foi recebido.

### Atenção: o arquivo vem com os números em formato corrompido

As cinco colunas dos sensores chegam como **texto**: o ponto decimal foi tratado como separador de milhar (muito provavelmente na exportação de uma planilha em português). Por exemplo, `27.2675` virou `272.675` e `0.00479298817650529` virou `47.929.881.765.052`. Uma conversão direta deixaria 27.078 células (26,3%) sem valor e outras 1.689 com valor impossível, sem aviso.

O notebook (Fase 1) faz o diagnóstico e um **reparo documentado**: como os dígitos estão preservados, testa as posições possíveis da vírgula e mantém a que cai na faixa física plausível do sensor. Em `Light`, onde a faixa é ampla, 686 valores têm mais de uma posição possível e o desempate usa os vizinhos no tempo.

**Validação:** comparei o resultado com a base original da UCI. `Temperature`, `Humidity`, `CO2` e `HumidityRatio` foram recuperadas com 100% de exatidão, e `Light` com 20.557 de 20.560 valores exatos. Os 3 valores restantes (0,003% das células) ficaram com a vírgula na posição errada. A conferência está no item 1.5 do notebook (opcional, exige internet).

## 3. O que o notebook faz (7 fases)

O notebook principal é `projeto_avaliativo_automacao_predial.ipynb`. Cada fase tem um cabeçalho próprio e um texto que justifica as decisões.

| Fase                             | O que foi feito                                                                                                                      | Decisão principal                                                                                                                                                                                       |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. EDA**                 | Diagnóstico e reparo do formato numérico, ordenação por data, dimensões, tipos, `describe()`, 5 gráficos e análise em texto | `Light` é o sinal mais forte (correlação de 0,92 com o alvo). Fins de semana têm zero ocupação                                                                                                   |
| **2. Data Prep**           | Duplicatas, NaN, imputação, boxplots                                                                                               | Sem duplicatas e sem NaN. Imputação testada em uma cópia: **média** nas variáveis simétricas e **mediana** nas assimétricas. Outliers mantidos (dentro da faixa física dos sensores) |
| **3. Feature Engineering** | Nova coluna `razao_co2_luz = CO2 / (Light + 1)`                                                                                    | O `+ 1` evita divisão por zero (62,1% das leituras têm `Light = 0`). Correlação de −0,58 com o alvo                                                                                             |
| **4. Divisão**            | `train_test_split` 80/20, `stratify=y`, `random_state=42`                                                                      | Dividir **antes** de escalar, para evitar *data leakage*                                                                                                                                         |
| **5. Escalonamento**       | `StandardScaler` só para o KNN                                                                                                    | `fit_transform` apenas no treino e `transform` no teste. A árvore fica sem escala                                                                                                                   |
| **6. Hiperparâmetros**    | K do KNN e `max_depth` da árvore, com acurácia de treino e de teste                                                              | Escolha pela validação em blocos cronológicos dentro do treino, sem usar o teste                                                                                                                      |
| **7. Avaliação**         | Acurácia final no teste, relatório por classe, matrizes de confusão                                                               | Árvore de Decisão com `max_depth=1`                                                                                                                                                                  |

### Resultados

Acurácia no **conjunto de teste** (4.112 amostras), com a configuração escolhida sem olhar o teste:

| Modelo              | Configuração      | Acurácia no teste | Erros | Ocupada vista como vazia |
| ------------------- | ------------------- | ------------------ | ----- | ------------------------ |
| KNN                 | K = 25              | **98,83%**   | 48    | 5                        |
| Árvore de Decisão | `max_depth` = 1   | **98,69%**   | 54    | 9                        |
| Linha de base       | sempre "desocupado" | 76,90%             | 950   | 950                      |

* Os dois modelos **empatam tecnicamente** (diferença de 6 amostras, dentro da margem de erro de ±0,17 p.p.).
* **Veredito:** adotar a árvore podada. A regra aprendida é um único limiar de luz (`Light <= 388,17` lux ⇒ desocupado), não precisa de escalonamento, tem a melhor validação em blocos (98,98% contra 97,48% do KNN) e é fácil de auditar.
* Se a prioridade for o conforto (nunca desligar com gente na sala), o KNN erra menos nesse sentido (5 contra 9).

![Correlação de Pearson](docs/eda_correlacao.png)

### Overfitting: o que o teste aleatório esconde

Como as leituras são minuto a minuto, cerca de **96% das amostras de teste têm um vizinho de poucos minutos no treino**. Por isso o teste aleatório é otimista: KNN com K = 1 e árvore sem limite chegam a 99,39% e 99,00% no teste, mas têm 100% no treino e as piores validações em blocos cronológicos (94,97% e 94,96%). A escolha dos hiperparâmetros usou a validação em blocos, e um teste cronológico complementar confirmou: as configurações simples (KNN K = 25 e árvore `max_depth=1`) fazem 99,54% e 99,56%.

![Treino, teste e validação em blocos](docs/curvas_hiperparametros.png)

![Matrizes de confusão](docs/matrizes_confusao.png)

## 4. Tecnologias

* **Python 3.12**
* **pandas** e **numpy**: leitura, reparo e manipulação dos dados
* **matplotlib** e **seaborn**: gráficos
* **scikit-learn**: `train_test_split`, `StandardScaler`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `cross_val_score`, métricas
* **Jupyter Notebook**: execução e documentação
* **Git e GitHub**: versionamento com `main`, `develop` e *feature branches*

## 5. Como executar

Requisito: Python 3.12 (ou compatível com as versões do `requirements.txt`).

```bash
# 1. Clonar o repositório
git clone https://github.com/Amarildo-CCNA/projeto_automacao_predial_inteligente.git
cd NOME-DO-REPOSITORIO

# 2. Criar e ativar o ambiente virtual
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Instalar as dependências
pip install -r requirements.txt

# 4. Abrir o notebook
jupyter notebook projeto_avaliativo_automacao_predial.ipynb
```

No Jupyter, use **Kernel → Restart & Run All**. Também funciona no VS Code e no Google Colab (neste caso, envie também a pasta `data/`).

Todos os caminhos são relativos (`data/occupancy_completo.csv`). Não há caminhos absolutos. O item 1.5 do notebook baixa a base original da UCI para conferência e precisa de internet; se não houver, ele é pulado e o restante roda normalmente.

## 6. Estrutura do repositório

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── projeto_avaliativo_automacao_predial.ipynb   # notebook principal (7 fases)
├── data/
│   └── occupancy_completo.csv                   # base fornecida no enunciado
└── docs/                                        # imagens usadas neste README
```

## 7. Fluxo de trabalho no Git

* `main`: versão final, só recebe o merge da `develop`.
* `develop`: concentra os merges enquanto o projeto é desenvolvido.
* *Feature branches* saem da `develop`, uma por tarefa, e nenhuma foi excluída depois do pull request.

| Branch                                  | Objetivo                                                       |
| --------------------------------------- | -------------------------------------------------------------- |
| `feature/setup-projeto`               | Estrutura inicial, `requirements.txt`, base de dados e carga |
| `feature/fase_01_eda`                 | Análise exploratória e reparo do formato numérico           |
| `feature/fase_02_limpeza`             | Limpeza e tratamento de dados                                  |
| `feature/fase_03_feature_engineering` | Nova variável `razao_co2_luz`                               |
| `feature/fase_04_divisao`             | Divisão treino/teste estratificada                            |
| `feature/fase_05_escalonamento`       | `StandardScaler` para o KNN                                  |
| `feature/fase_06_hiperparametros`     | Ajuste de K e `max_depth` e análise de overfitting          |
| `feature/fase_07_avaliacao`           | Acurácia final e veredito                                     |
| `feature/readme`                      | Documentação                                                 |

Os commits são curtos e no imperativo (por exemplo, `implementa escalonamento do KNN com StandardScaler`).

## 8. Limitações e melhorias futuras

* **Formato do arquivo:** pedir a base já em formato numérico correto elimina o reparo e os 3 valores de `Light` com vírgula errada.
* **Poucos dados:** são 17 dias de uma sala. Revalidar com outras salas e estações do ano antes de generalizar para o complexo.
* **Avaliação cronológica:** usar divisão por tempo (ou `TimeSeriesSplit`) como avaliação principal, já que o teste aleatório é otimista.
* **Salas vazias com a luz acesa** são a principal fonte de erro. Uma regra condicional por faixa horária ou calendário (fim de semana) pode ajudar.
* **Imputação:** em um caso real com NaN em `Light`, preferir imputação condicional (por horário ou KNN), calculada só no treino, dentro de um `Pipeline`.
* **Mais modelos e busca de hiperparâmetros** com a validação em blocos.
* **Testes automatizados** com `pytest` e transformação do notebook em módulos reutilizáveis.
* **Monitoramento** da acurácia em operação.
