"""Funções do backtest walk-forward usadas pelo script de conferência.

Separadas do script para poderem ser testadas (ver tests/). A lógica é a mesma que gerou as
Tabelas 2 e 3 do artigo: cruzamento de médias móveis apenas comprado, custo por troca de
posição, sinal de hoje aplicado ao retorno de amanhã e anualização com 252 dias.
"""
import numpy as np
import pandas as pd

CUSTO = 0.003
DIAS_ANO = 252
GRADE = [(c, l) for c in range(3, 16) for l in range(30, 71)]          # 533 combinações


def recortar_periodo(df, inicio='1924-01-01', fim='1935-12-31'):
    """Linhas com Date entre inicio e fim (inclusive)."""
    return df[(df['Date'] >= inicio) & (df['Date'] <= fim)]


def sharpe(r):
    """Sharpe anualizado de uma série de retornos diários (0 quando não há variação).

    A tolerância evita dividir por um desvio-padrão que é zero na prática, mas sai como
    1e-19 por arredondamento quando todos os retornos são iguais (achado pelos testes).
    """
    s = r.std()
    return r.mean() / s * np.sqrt(DIAS_ANO) if s > 1e-12 else 0.0


def retornos(janela, curta, longa, custo=CUSTO):
    """Sinal (1 comprado, 0 fora), retorno diário da estratégia e retorno do buy-and-hold."""
    close = janela['Close']
    sinal = pd.Series(np.where(close.rolling(curta).mean() > close.rolling(longa).mean(), 1, 0), index=janela.index)
    r_dia = close.pct_change().fillna(0)
    trocas = sinal.diff().abs().fillna(0)
    estrategia = sinal.shift(1).fillna(0) * r_dia - trocas * custo   # sinal de hoje vale para amanhã
    return sinal, estrategia, r_dia


def melhores_parametros(treino, grade=GRADE, custo=CUSTO):
    """Par (curta, longa) com o maior Sharpe no período de treino."""
    return max(grade, key=lambda p: sharpe(retornos(treino, *p, custo=custo)[1]))


def drawdown_maximo(eq):
    """Maior queda (negativa) da curva de capital em relação ao pico anterior."""
    return ((eq - eq.cummax()) / eq.cummax()).min()


def cagr(eq):
    """Retorno anual composto equivalente da curva de capital."""
    return eq.iloc[-1] ** (DIAS_ANO / len(eq)) - 1


def walk_forward(df, treino_anos=5, grade=GRADE, custo=CUSTO):
    """Treina em `treino_anos` anos e testa no ano seguinte, deslizando um ano por vez.

    Devolve a tabela por ano (Tabela 2) e as séries diárias fora da amostra
    (estratégia, buy-and-hold e datas).
    """
    anos = sorted(df.Year.unique())
    linhas, serie_estr, serie_bh, datas = [], [], [], []
    for i in range(len(anos) - treino_anos):
        treino = df[df.Year.between(anos[i], anos[i + treino_anos - 1])]
        teste = df[df.Year == anos[i + treino_anos]]
        c, l = melhores_parametros(treino, grade, custo)
        sinal, est, bh = retornos(teste, c, l, custo=custo)
        eq = (1 + est).cumprod(); eq_bh = (1 + bh).cumprod()
        linhas.append({
            'Ano': anos[i + treino_anos], 'Sharpe': sharpe(est), 'Sharpe B&H': sharpe(bh),
            'Ret. estr.': eq.iloc[-1] - 1, 'Ret. B&H': eq_bh.iloc[-1] - 1,
            'DD máx.': drawdown_maximo(eq),
            'CAGR': cagr(eq), 'Vol.': est.std() * np.sqrt(DIAS_ANO), 'Vol. B&H': bh.std() * np.sqrt(DIAS_ANO),
            'Trades': int((sinal.diff().abs() == 1).sum()),
            'Dias compr. (%)': 100 * sinal.shift(1).fillna(0).mean(), 'Parâm.': f'MA{c}/{l}'})
        serie_estr += list(est); serie_bh += list(bh); datas += list(teste.Date)
    return pd.DataFrame(linhas), serie_estr, serie_bh, datas


FASES = {'Expansão / Crash': [1929], 'Contração': [1930, 1931, 1932, 1933], 'Recuperação': [1934, 1935]}


def tabela_por_fase(t2, fases=FASES):
    """Médias da Tabela 2 agrupadas pelas fases do ciclo (Tabela 3)."""
    return pd.DataFrame([{'Fase': f, 'Sharpe médio': t2[t2.Ano.isin(a)].Sharpe.mean(),
                          'Vol. média': t2[t2.Ano.isin(a)]['Vol.'].mean(), 'DD médio': t2[t2.Ano.isin(a)]['DD máx.'].mean(),
                          'Trades médios': t2[t2.Ano.isin(a)].Trades.mean(), 'Vol. B&H média': t2[t2.Ano.isin(a)]['Vol. B&H'].mean(),
                          'Dias compr. (%)': t2[t2.Ano.isin(a)]['Dias compr. (%)'].mean()} for f, a in fases.items()])
