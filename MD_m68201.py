#Projeto Final de Mineração Dados Madalena Marques IACD m68201
#0.Bibliotecas Usadas 
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

# =================================================================
# 1. CARREGAMENTO E PRÉ-PROCESSAMENTO
# =================================================================

def preparar_dados():
    """Carrega os datasets e cria a variável alvo binária."""
    red = pd.read_csv('winequality-red.csv', sep=';')
    white = pd.read_csv('winequality-white.csv', sep=';')
    df = pd.concat([red, white])

    # Classificação: Qualidade > 5 é 1 (Bom), <= 5 é 0 (Comum)
    df['target'] = (df['quality'] > 5).astype(int)
    X = df.drop(['quality', 'target'], axis=1)
    y = df['target']
    
    return X, y

# =================================================================
# 2. FUNÇÕES DE EXPERIMENTAÇÃO (MODULARIDADE)
# =================================================================

def executar_estudo_estabilidade(X, y, modelos, n_seeds=20):
    """Avalia a variância do desempenho em 20 divisões aleatórias diferentes."""
    resultados = []
    for seed in range(1, n_seeds + 1):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
        
        # Padronização dentro de cada iteração para evitar Data Leakage
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        
        for nome, model in modelos.items():
            model.fit(X_train_s, y_train)
            preds = model.predict(X_test_s)
            resultados.append({'Algoritmo': nome, 'F1-Score': f1_score(y_test, preds)})
    
    return pd.DataFrame(resultados)

def executar_estudo_robustez(modelos, X_train, X_test, y_train, y_test):
    """Analisa o impacto da degradação dos dados (ruído) na performance."""
    noise_levels = np.linspace(0, 0.5, 10)
    res_robustez = {name: [] for name in modelos.keys()}
    
    for noise in noise_levels:
        # Injeção de Ruído Gaussiano simulando falhas de sensores
        X_test_noisy = X_test + np.random.normal(0, noise, X_test.shape)
        for name, model in modelos.items():
            preds = model.predict(X_test_noisy)
            res_robustez[name].append(f1_score(y_test, preds))
            
    plt.figure(figsize=(10, 6))
    for name, scores in res_robustez.items():
        plt.plot(noise_levels, scores, marker='o', label=name)
    plt.title('Estudo de Robustez: Resistência ao Ruído nos Dados')
    plt.xlabel('Nível de Ruído (Desvio Padrão)')
    plt.ylabel('F1-Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
def executar_curva_aprendizagem (model, X, y, nome_modelo):

    print(f"A calcular Curva de Aprendizagem para {nome_modelo}...")
    
    # Usamos o StandardScaler dentro da curva de aprendizagem não é trivial, 
    # por isso usamos X já escalonado aqui para simplificar a execução
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=5, scoring='f1', n_jobs=-1, 
        train_sizes=np.linspace(0.1, 1.0, 5)
    )
    
    train_mean = np.mean(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)

    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_mean, 'o-', color="r", label="Treino")
    plt.plot(train_sizes, test_mean, 's-', color="g", label="Validação Cruzada")
    plt.title(f'Curva de Aprendizagem ({nome_modelo})')
    plt.xlabel('Tamanho do Conjunto de Treino')
    plt.ylabel('F1-Score')
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    plt.show()

# =================================================================
# 3. BLOCO DE EXECUÇÃO PRINCIPAL
# =================================================================

if __name__ == "__main__":
    # A. Setup e Definição de Modelos
    X, y = preparar_dados()
    modelos = {
        'Regressão Linear': LogisticRegression(max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42),
        'SVM': SVC(probability=True, random_state=42)
    }
    print("A gerar Matriz de Correlação...")
    # Calculamos a correlação de todas as variáveis (incluindo o target)
    # # Criamos um DataFrame temporário apenas para o gráfico
    df_corr = X.copy()
    df_corr['target'] = y
    plt.figure(figsize=(12, 8))
    correlation_matrix = df_corr.corr()
    # Gerar o Heatmap
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Matriz de Correlação das Variáveis Físico-Químicas')
    plt.show()

    # B. Estudo de Estabilidade (Boxplot)
    df_est = executar_estudo_estabilidade(X, y, modelos)
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='Algoritmo', y='F1-Score', data=df_est, palette='Set3')
    plt.title('Estabilidade: Variação de Desempenho (20 Seeds)')
    plt.show()

    # C. Setup para Métricas de Diagnóstico (Split Fixo)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    sc = StandardScaler()
    X_train_scaled = sc.fit_transform(X_train)
    X_test_scaled = sc.transform(X_test)

    # D. Estudo de Robustez
    executar_estudo_robustez(modelos, X_train_scaled, X_test_scaled, y_train, y_test)

    # E. Diagnósticos ( ROC)
    plt.figure(figsize=(10, 6)) # Para a ROC
    
    for i, (nome, model) in enumerate(modelos.items()):
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        
        # Curva ROC
        y_probs = model.predict_proba(X_test_scaled)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_probs)
        plt.plot(fpr, tpr, label=f'{nome} (AUC = {auc(fpr, tpr):.2f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.title('Comparação de Performance: Curvas ROC')
    plt.legend()
    plt.show()

    # F. Curva de Aprendizagem (Análise de Volume de Dados)
    # Importante: Usamos o X_train_scaled para garantir que os dados estão prontos
    executar_curva_aprendizagem(modelos['Random Forest'], X_train_scaled, y_train, "Random Forest")

    #G Gráfico específico de Álcool por Categoria de Qualidade
    plt.figure(figsize=(8, 6))
    sns.boxplot(x='target', y='alcohol', data=df_corr, palette='Set1')
    plt.title('Distribuição do Teor Alcoólico por Categoria de Qualidade')
    plt.xticks([0, 1], ['Comum', 'Bom'])
    plt.xlabel('Qualidade do Vinho')
    plt.ylabel('Teor Alcoólico (%)')
    plt.show()
