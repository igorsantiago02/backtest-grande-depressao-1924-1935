"""Testes das regras do backtest: sem look-ahead, custo nas trocas, walk-forward sem vazamento."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import quant
from quant import (cagr, drawdown_maximo, melhores_parametros, recortar_periodo, retornos,
                   sharpe, tabela_por_fase, walk_forward)

RAIZ = Path(__file__).resolve().parents[1]


def precos(valores):
    return pd.DataFrame({'Close': np.asarray(valores, dtype=float)})


@pytest.fixture
def serie_sintetica():
    """Pregões de 1924 a 1935 com tendência e ciclos, como o recorte usado no artigo."""
    rng = np.random.default_rng(7)
    datas = pd.bdate_range('1924-01-01', '1935-12-31')
    r = rng.normal(0.0003, 0.012, len(datas)) + 0.002 * np.sin(np.arange(len(datas)) / 40)
    df = pd.DataFrame({'Date': datas, 'Close': 100 * np.cumprod(1 + r)})
    df['Year'] = df.Date.dt.year
    return df


# ---------------- métricas ----------------

def test_sharpe_sem_variacao_e_zero():
    assert sharpe(pd.Series([0.01] * 10)) == 0.0


def test_sharpe_anualiza_com_252_dias():
    r = pd.Series([0.02, -0.01, 0.03, 0.0, 0.01])
    assert sharpe(r) == pytest.approx(r.mean() / r.std() * np.sqrt(252))


def test_drawdown_maximo_mede_a_maior_queda_desde_o_pico():
    eq = pd.Series([1.0, 1.2, 0.9, 1.1, 1.3])
    assert drawdown_maximo(eq) == pytest.approx((0.9 - 1.2) / 1.2)


def test_drawdown_de_curva_sempre_crescente_e_zero():
    assert drawdown_maximo(pd.Series([1.0, 1.1, 1.2])) == 0


def test_cagr_de_um_ano_e_o_proprio_retorno():
    eq = pd.Series(np.linspace(1.0, 1.10, 252))
    assert cagr(eq) == pytest.approx(0.10)


# ---------------- regra de negociação ----------------

def test_fica_comprado_quando_a_media_curta_supera_a_longa():
    sinal, _, _ = retornos(precos(np.arange(1, 61)), curta=3, longa=10)
    assert sinal.iloc[:9].eq(0).all()          # antes de existir a média longa, fica de fora
    assert sinal.iloc[9:].eq(1).all()          # alta contínua: curta > longa


def test_fica_de_fora_em_queda_continua():
    sinal, estrategia, _ = retornos(precos(np.arange(60, 0, -1)), curta=3, longa=10)
    assert sinal.eq(0).all()
    assert estrategia.eq(0).all()              # sem posição e sem trocas, retorno zero


def test_sinal_de_hoje_so_vale_para_o_retorno_de_amanha():
    """Sem look-ahead: no dia em que o sinal liga, a estratégia só paga o custo."""
    janela = precos(list(range(30, 10, -1)) + list(range(11, 60)))
    sinal, estrategia, r_dia = retornos(janela, curta=3, longa=10, custo=0.0)
    dia = sinal.diff().eq(1).idxmax()          # primeiro dia comprado
    assert estrategia[dia] == 0
    assert estrategia[dia + 1] == pytest.approx(r_dia[dia + 1])


def test_custo_e_cobrado_em_cada_troca_de_posicao():
    rng = np.random.default_rng(1)
    janela = precos(100 * np.cumprod(1 + rng.normal(0, 0.02, 300)))
    sinal, com_custo, _ = retornos(janela, 3, 30, custo=0.003)
    _, sem_custo, _ = retornos(janela, 3, 30, custo=0.0)
    trocas = sinal.diff().abs().fillna(0)
    assert trocas.sum() > 0
    assert (sem_custo - com_custo).sum() == pytest.approx(trocas.sum() * 0.003)


# ---------------- walk-forward ----------------

def test_melhores_parametros_vem_da_grade():
    janela = precos(100 + np.sin(np.arange(400) / 15) * 10)
    grade = [(3, 30), (5, 40), (8, 33)]
    assert melhores_parametros(janela, grade) in grade


def test_walk_forward_treina_so_com_os_5_anos_anteriores(serie_sintetica, monkeypatch):
    """Nenhum dado do ano de teste (ou posterior) entra na escolha dos parâmetros."""
    vistos = []
    original = quant.melhores_parametros

    def espiao(treino, grade, custo):
        vistos.append(sorted(serie_sintetica.loc[treino.index, 'Year'].unique()))
        return original(treino, grade, custo)

    monkeypatch.setattr(quant, 'melhores_parametros', espiao)
    t2, *_ = walk_forward(serie_sintetica, treino_anos=5, grade=[(3, 30), (8, 33)])

    assert list(t2.Ano) == list(range(1929, 1936))
    for ano_teste, anos_treino in zip(t2.Ano, vistos):
        assert anos_treino == list(range(ano_teste - 5, ano_teste))


def test_walk_forward_devolve_series_so_dos_anos_de_teste(serie_sintetica):
    t2, estrategia, buy_hold, datas = walk_forward(serie_sintetica, grade=[(3, 30), (8, 33)])
    dias_teste = serie_sintetica[serie_sintetica.Year >= 1929]
    assert len(estrategia) == len(buy_hold) == len(datas) == len(dias_teste)
    assert min(datas).year == 1929
    assert set(t2['Parâm.']) <= {'MA3/30', 'MA8/33'}
    assert t2['Dias compr. (%)'].between(0, 100).all()
    assert (t2['DD máx.'] <= 0).all()


def test_tabela_por_fase_faz_a_media_dos_anos_de_cada_fase():
    t2 = pd.DataFrame({'Ano': range(1929, 1936), 'Sharpe': [1.0, -1, -2, -3, -4, 2, 4],
                       'Vol.': 0.1, 'DD máx.': -0.1, 'Trades': 5, 'Vol. B&H': 0.2, 'Dias compr. (%)': 50.0})
    t3 = tabela_por_fase(t2).set_index('Fase')
    assert t3.loc['Expansão / Crash', 'Sharpe médio'] == 1.0
    assert t3.loc['Contração', 'Sharpe médio'] == -2.5
    assert t3.loc['Recuperação', 'Sharpe médio'] == 3.0


# ---------------- recorte dos dados ----------------

def test_recorte_inclui_as_datas_limite():
    df = pd.DataFrame({'Date': pd.to_datetime(['1923-12-31', '1924-01-01', '1935-12-31', '1936-01-01'])})
    assert list(recortar_periodo(df).Date.dt.year) == [1924, 1935]


# ---------------- reprodução do artigo ----------------

DADOS = RAIZ / 'dados' / 'recorte_1924_1935.csv'


@pytest.mark.skipif(not DADOS.exists(), reason='dataset do Kaggle não está em dados/ (não é redistribuído)')
def test_reproduz_a_tabela_2_publicada():
    df = pd.read_csv(DADOS, parse_dates=['Date']).rename(columns={'Close_Price': 'Close'})
    df['Year'] = df.Date.dt.year
    t2, *_ = walk_forward(df)
    publicada = pd.read_csv(RAIZ / 'resultados' / 'tabela2.csv')
    pd.testing.assert_frame_equal(t2.reset_index(drop=True), publicada, check_dtype=False, rtol=1e-9)
