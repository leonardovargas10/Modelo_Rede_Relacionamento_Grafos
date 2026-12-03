"""Utilidades de exploração e modelagem tabular para notebooks."""

from decimal import Decimal

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.base import clone, is_classifier
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    mean_squared_log_error,
    precision_score,
    precision_recall_curve,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    check_cv,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42


# ============================================================================
# 1. Análise exploratória
# ============================================================================


def analisa_distribuicao_via_percentis(
    df, variaveis, percentis=(0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
):
    """Resume colunas numéricas, com contagem e proporção de nulos por variável."""
    dados = df[list(variaveis)]
    resumo = dados.describe(percentiles=percentis).T
    resumo["nulos"] = dados.isna().sum()
    resumo["proporcao_nulos"] = dados.isna().mean()
    return resumo


def _eixos_por_variavel(variaveis, *, usar_subplot, figsize, ax=None):
    if isinstance(variaveis, str):
        variaveis = [variaveis]
    variaveis = list(variaveis)
    if not variaveis or (ax is not None and len(variaveis) != 1):
        raise ValueError("Informe variáveis. Um eixo externo aceita somente uma variável.")
    if ax is not None:
        return variaveis, [ax]
    if usar_subplot and len(variaveis) > 1:
        linhas = (len(variaveis) + 1) // 2
        figura, eixos = plt.subplots(
            linhas, 2, squeeze=False, figsize=(2 * figsize[0], linhas * figsize[1])
        )
        for eixo in eixos.flat[len(variaveis):]:
            figura.delaxes(eixo)
        return variaveis, list(eixos.flat[:len(variaveis)])
    return variaveis, [plt.subplots(figsize=figsize)[1] for _ in variaveis]


def plota_barras(
    variavel, df, titulo="Distribuição", top_n=None, rotation=0, *, ax=None,
    limites=None, usar_subplot=False, figsize=(8, 4), mostrar_percentuais=True,
):
    """Plota uma ou várias colunas. Os percentuais têm como base todas as linhas."""
    variaveis, eixos = _eixos_por_variavel(
        variavel, usar_subplot=usar_subplot, figsize=figsize, ax=ax
    )
    for nome, eixo in zip(variaveis, eixos):
        contagens = df[nome].value_counts(dropna=False)
        contagens = contagens[contagens > 0]
        limite = (limites or {}).get(nome, top_n)
        if limite is not None:
            contagens = contagens.head(limite)

        # Seleciona as categorias mais frequentes antes de ordenar rótulos numéricos.
        rotulos_numericos = pd.to_numeric(contagens.index, errors="coerce")
        if not pd.isna(rotulos_numericos).any():
            contagens = contagens.iloc[np.argsort(rotulos_numericos, kind="stable")]
        posicoes = range(len(contagens))
        barras = eixo.bar(posicoes, contagens.to_numpy(), color="#1FB3E5")
        if mostrar_percentuais and len(df):
            eixo.bar_label(barras, labels=[f"{qtd / len(df):.1%}" for qtd in contagens], padding=3)
            eixo.margins(y=0.15)
        eixo.set_xticks(posicoes, labels=contagens.index.map(str))
        eixo.tick_params(axis="x", labelrotation=rotation)
        titulo_eixo = titulo if len(variaveis) == 1 else f"{titulo} — {nome}"
        eixo.set(title=titulo_eixo, xlabel=nome, ylabel="Contagem")
        eixo.figure.tight_layout()
    return eixos[0] if len(eixos) == 1 else eixos


def analisa_correlacao(metodo, df):
    """Devolve a correlação entre colunas numéricas e booleanas."""
    return df.corr(method=metodo, numeric_only=True)


def plota_correlacao(df, *, metodo="spearman", triangular=True, anotar=True, ax=None):
    """Plota o mapa de calor e devolve a matriz utilizada e o eixo."""
    matriz = analisa_correlacao(metodo, df)
    if matriz.empty:
        raise ValueError("Informe ao menos uma coluna numérica.")
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 7))
    valores = matriz.to_numpy(copy=True)
    if triangular:
        valores[np.triu_indices_from(valores, k=1)] = np.nan
    imagem = ax.imshow(valores, vmin=-1, vmax=1, cmap="coolwarm")
    indices = range(len(matriz))
    ax.set_xticks(indices, labels=matriz.columns, rotation=45, ha="right")
    ax.set_yticks(indices, labels=matriz.index)
    if anotar:
        for linha, coluna in zip(*np.where(np.isfinite(valores))):
            ax.text(coluna, linha, f"{valores[linha, coluna]:.2f}", ha="center", va="center")
    ax.set_title(f"Correlação de {metodo}")
    ax.figure.colorbar(imagem, ax=ax, label="Correlação")
    ax.figure.tight_layout()
    return matriz, ax


def taxa_por_grupo(df, coluna, target, top_n=None, *, classe_positiva=1):
    """Resume volume, positivos e taxa entre linhas com target observado."""
    observado = df[target].notna()
    positivo = df.loc[observado, target].eq(classe_positiva)
    resumo = positivo.groupby(df.loc[observado, coluna], dropna=False, observed=True).agg(
        volume="size", positivos="sum", taxa="mean"
    ).sort_values("volume", ascending=False)
    return resumo if top_n is None else resumo.head(top_n)


def resumo_qualidade(df):
    """Conta observados, nulos e valores distintos por coluna."""
    return pd.DataFrame({
        "tipo": df.dtypes.astype(str),
        "observados": df.count(),
        "nulos": df.isna().sum(),
        "proporcao_nulos": df.isna().mean(),
        "distintos": df.nunique(dropna=True),
    })


def plota_histograma(
    df, variaveis, *, bins=30, colunas=2, linhas=None, titulo=None,
    mostrar_estatisticas=True,
):
    """Cria um painel de histogramas e devolve figura e eixos utilizados."""
    variaveis = [variaveis] if isinstance(variaveis, str) else list(variaveis)
    if not variaveis or colunas < 1:
        raise ValueError("Informe variáveis e ao menos uma coluna no painel.")
    if linhas is None:
        linhas = int(np.ceil(len(variaveis) / colunas))
    if linhas < 1 or linhas * colunas < len(variaveis):
        raise ValueError("A grade deve ter espaço para todas as variáveis.")
    figura, eixos = plt.subplots(linhas, colunas, squeeze=False, figsize=(5 * colunas, 3 * linhas))
    for eixo, variavel in zip(eixos.flat, variaveis):
        valores = df[variavel].dropna()
        eixo.hist(valores, bins=bins, color="#1FB3E5")
        if mostrar_estatisticas and not valores.empty:
            media, mediana = valores.mean(), valores.median()
            eixo.axvline(media, linestyle="--", color="#B23A48", label=f"Média = {media:.2f}")
            eixo.axvline(mediana, color="#231F20", label=f"Mediana = {mediana:.2f}")
            eixo.legend()
        eixo.set(xlabel=variavel, ylabel="Contagem")
    for eixo in eixos.flat[len(variaveis):]:
        eixo.remove()
    if titulo:
        figura.suptitle(titulo)
    figura.tight_layout()
    return figura, list(eixos.flat[:len(variaveis)])


def plota_boxplot(
    df, variavel, *, grupo=None, ax=None, usar_subplot=False,
    figsize=(8, 4), titulo="Boxplot", rotation=0, mostrar_media=True,
):
    """Compara uma ou várias variáveis, no total ou condicionadas a um grupo."""
    variaveis, eixos = _eixos_por_variavel(
        variavel, usar_subplot=usar_subplot, figsize=figsize, ax=ax
    )
    for nome, eixo in zip(variaveis, eixos):
        amostras = {nome: df[nome]} if grupo is None else {
            categoria: dados[nome]
            for categoria, dados in df.groupby(grupo, observed=True, dropna=False)
        }
        if amostras:
            eixo.boxplot([dados.dropna() for dados in amostras.values()], showmeans=mostrar_media)
            eixo.set_xticks(range(1, len(amostras) + 1), labels=list(map(str, amostras)), rotation=rotation)
        eixo.set(title=f"{titulo} — {nome}", ylabel=nome, xlabel=grupo or "")
        eixo.figure.tight_layout()
    return eixos[0] if len(eixos) == 1 else eixos


def plota_grafico_linhas(
    df, x, y, *, grupo=None, agregacao=None, ax=None, titulo=None,
    mostrar_media=False, anotar=False, rotation=0, marcador="o",
):
    """Ordena pelo eixo x. Use agregacao='mean', 'sum' ou outra operação pandas."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4))
    amostras = [(None, df)] if grupo is None else df.groupby(grupo, observed=True)
    for nome, dados in amostras:
        serie = dados.set_index(x)[y].sort_index()
        if agregacao is not None:
            serie = serie.groupby(level=0).agg(agregacao)
        linha, = ax.plot(serie.index, serie, marker=marcador, label=nome)
        if mostrar_media and serie.notna().any():
            media = serie.mean()
            rotulo = f"Média ({nome}) = {media:.2f}" if nome is not None else f"Média = {media:.2f}"
            ax.axhline(media, linestyle="--", color=linha.get_color(), label=rotulo)
        if anotar:
            for coordenada, valor in serie.dropna().items():
                ax.annotate(f"{valor:.1f}", (coordenada, valor), xytext=(0, 4),
                            textcoords="offset points", ha="center")
    if grupo is not None or mostrar_media:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(title=grupo)
    ax.set(xlabel=x, ylabel=y)
    if titulo:
        ax.set_title(titulo)
    ax.tick_params(axis="x", labelrotation=rotation)
    ax.grid(axis="y", alpha=0.3)
    return ax


def compara_distribuicoes(amostras, *, modo="histograma", bins=30, ax=None):
    """Compara séries nomeadas, como treino, teste e OOT, na mesma escala."""
    valores = {nome: pd.Series(serie).dropna() for nome, serie in amostras.items()}
    if not valores or any(serie.empty for serie in valores.values()):
        raise ValueError("Informe amostras com valores observados.")
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    if modo == "boxplot":
        ax.boxplot(list(valores.values()))
        ax.set_xticks(range(1, len(valores) + 1), labels=list(valores))
    elif modo == "histograma":
        limites = np.histogram_bin_edges(pd.concat(valores.values()), bins=bins)
        for nome, serie in valores.items():
            ax.hist(serie, bins=limites, density=True, histtype="step", label=nome)
        ax.set_ylabel("Densidade")
        ax.legend()
    elif modo == "kde":
        # Uma série constante não tem densidade estimável por KDE.
        minimo = min(serie.min() for serie in valores.values())
        maximo = max(serie.max() for serie in valores.values())
        pontos = np.linspace(minimo, maximo, 250)
        for nome, serie in valores.items():
            if serie.nunique() < 2:
                ax.axvline(serie.iloc[0], linestyle="--", label=f"{nome} (constante)")
            else:
                ax.plot(pontos, gaussian_kde(serie)(pontos), label=nome)
        ax.set_ylabel("Densidade")
        ax.legend()
    else:
        raise ValueError("Use modo='histograma', 'boxplot' ou 'kde'.")
    return ax


def painel_distribuicoes(amostras, *, variavel=None, referencia=None, bins=30):
    """Compara histogramas individuais, boxplot, KDE e resumo das amostras.

    Aceita {etapa: Series} ou, com variavel, {etapa: DataFrame}.
    referencia identifica a amostra cujo intervalo interquartil será destacado.
    """
    series = {
        nome: pd.Series(dados if variavel is None else dados[variavel]).dropna()
        for nome, dados in amostras.items()
    }
    if not series or any(valores.empty for valores in series.values()):
        raise ValueError("Cada amostra precisa ter valores observados.")
    limites = np.histogram_bin_edges(pd.concat(series.values()), bins=bins)
    linhas = (len(series) + 1) // 2 + 1
    figura, eixos = plt.subplots(linhas, 2, squeeze=False, figsize=(12, 3.5 * linhas))
    resumos = []
    for eixo, (nome, valores) in zip(eixos[:-1].flat, series.items()):
        media, mediana = valores.mean(), valores.median()
        eixo.hist(valores, bins=limites, color="#1FB3E5")
        eixo.axvline(media, linestyle="--", color="#B23A48", label=f"Média = {media:.2f}")
        eixo.axvline(mediana, color="#231F20", label=f"Mediana = {mediana:.2f}")
        eixo.set(title=str(nome), xlabel=variavel or "Valor", ylabel="Contagem")
        eixo.legend()
        resumos.append({"amostra": nome, "volume": len(valores), "media": media, "mediana": mediana,
                        "desvio": valores.std(), "p25": valores.quantile(.25), "p75": valores.quantile(.75)})
    for eixo in eixos[:-1].flat[len(series):]:
        eixo.remove()

    boxplot, densidade = eixos[-1]
    compara_distribuicoes(series, modo="boxplot", ax=boxplot)
    boxplot.set(title="Comparação por amostra", ylabel=variavel or "Valor")
    compara_distribuicoes(series, modo="kde", ax=densidade)
    densidade.set(title="Densidade comparativa", xlabel=variavel or "Valor")
    if referencia is not None:
        inicio, fim = series[referencia].quantile([.25, .75])
        densidade.axvspan(inicio, fim, color="gray", alpha=.2, label=f"IQR de {referencia}")
        densidade.legend()
    figura.tight_layout()
    return figura, pd.DataFrame(resumos).set_index("amostra")


def plota_boxplot_comparativo(amostras, *, variavel=None):
    """Compara quartis, contagem e média das amostras em painéis alinhados."""
    series = {
        nome: pd.Series(dados if variavel is None else dados[variavel]).dropna()
        for nome, dados in amostras.items()
    }
    figura, (eixo_box, eixo_volume) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    compara_distribuicoes(series, modo="boxplot", ax=eixo_box)
    eixo_box.set(title="Distribuição por amostra", ylabel=variavel or "Valor")

    resumo = pd.DataFrame({
        "volume": {nome: len(valores) for nome, valores in series.items()},
        "media": {nome: valores.mean() for nome, valores in series.items()},
    }).rename_axis("amostra")
    posicoes = np.arange(1, len(resumo) + 1)
    barras = eixo_volume.bar(posicoes, resumo["volume"], color="#1FB3E5")
    eixo_volume.bar_label(barras, padding=3)
    eixo_volume.margins(y=.15)
    eixo_volume.set(ylabel="Observações", xlabel="Amostra")
    eixo_volume.set_xticks(posicoes, labels=resumo.index)
    eixo_media = eixo_volume.twinx()
    eixo_media.plot(posicoes, resumo["media"], color="#B23A48", marker="o")
    eixo_media.set_ylabel("Média", color="#B23A48")
    figura.tight_layout()
    return figura, resumo


def compara_medias_amostrais(
    df, variaveis, grupo, *, repeticoes=1000, tamanho_amostra=None,
    quantis=None, random_state=RANDOM_STATE,
):
    """Compara distribuições bootstrap da média em grupos independentes.

    Por padrão, reamostra o tamanho observado em cada grupo. quantis=(.01, .99)
    permite aplicar o mesmo recorte a todos os grupos de uma variável.
    """
    if repeticoes < 1 or (tamanho_amostra is not None and tamanho_amostra < 1):
        raise ValueError("Informe número de repetições e tamanho de amostra positivos.")
    if quantis is not None and not 0 <= quantis[0] < quantis[1] <= 1:
        raise ValueError("Informe quantis crescentes entre zero e um.")
    variaveis, eixos = _eixos_por_variavel(variaveis, usar_subplot=True, figsize=(6, 3.5))
    rng = np.random.default_rng(random_state)
    resultados = []
    for variavel, eixo in zip(variaveis, eixos):
        dados = df.loc[df[variavel].notna(), [grupo, variavel]]
        if quantis is not None:
            inferior, superior = dados[variavel].quantile(quantis)
            dados = dados.loc[dados[variavel].between(inferior, superior)]
        if dados.empty:
            raise ValueError(f"Não há dados observados para '{variavel}'.")

        medias_por_grupo = {}
        for nome, amostra in dados.groupby(grupo, observed=True, dropna=False):
            valores = amostra[variavel].to_numpy()
            tamanho = len(valores) if tamanho_amostra is None else tamanho_amostra
            # Calcula uma réplica de cada vez para limitar alocação de memória.
            medias = np.array([rng.choice(valores, size=tamanho).mean() for _ in range(repeticoes)])
            medias_por_grupo[str(nome)] = medias
            p025, p975 = np.quantile(medias, [.025, .975])
            resultados.append({"variavel": variavel, "grupo": nome, "volume": len(valores),
                               "media": valores.mean(), "p025_bootstrap": p025, "p975_bootstrap": p975})
        compara_distribuicoes(medias_por_grupo, ax=eixo)
        eixo.set(title=f"Médias amostrais — {variavel}", xlabel="Média reamostrada")
    eixos[0].figure.tight_layout()
    return eixos[0].figure, pd.DataFrame(resultados)


# ============================================================================
# 2. Preparação da base
# ============================================================================


def separa_feature_target(target, dados):
    """Devolve as features e a série target, mantendo o índice original."""
    return dados.drop(columns=target), dados[target].copy()


def cria_preprocessador(
    numericas=(), categoricas=(), *, padronizar=False, frequencia_minima=None,
    saida_pandas=False,
):
    """Cria imputação por mediana e one-hot para colunas declaradas.

    Ajuste o pré-processador dentro do pipeline. Cada fold aprenderá a mediana
    e as categorias com seu próprio treino. Categorias novas são ignoradas
    pelo encoder e colunas fora das listas são descartadas. Represente
    valores ausentes com NaN e mantenha um tipo consistente por coluna.
    """
    numericas = list(numericas)
    categoricas = list(categoricas)
    todas_colunas = numericas + categoricas
    if not todas_colunas or len(set(todas_colunas)) != len(todas_colunas):
        raise ValueError("Informe ao menos uma coluna e evite duplicidades.")

    etapas_numericas = [("imputacao", SimpleImputer(strategy="median", keep_empty_features=True))]
    if padronizar:
        etapas_numericas.append(("escala", StandardScaler()))

    etapas_categoricas = Pipeline([
        ("imputacao", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore", min_frequency=frequencia_minima,
            sparse_output=not saida_pandas,
        )),
    ])
    preprocessador = ColumnTransformer([
        ("numericas", Pipeline(etapas_numericas), numericas),
        ("categoricas", etapas_categoricas, categoricas),
    ])
    if saida_pandas:
        preprocessador.set_output(transform="pandas")
    return preprocessador


def tabela_woe(df, variavel, target, *, classe_positiva=1, suavizacao=0.5):
    """Estima WOE log(distribuição de eventos / não eventos) e IV por faixa.

    Use categorias ou faixas e ajuste as estatísticas somente no treino.
    A suavização aditiva evita log de zero em faixas sem uma das classes.
    """
    observado = df[target].notna()
    y = _target_binario(df.loc[observado, target], classe_positiva, exigir_duas=True)
    if not np.isfinite(suavizacao) or suavizacao <= 0:
        raise ValueError("A suavização deve ser positiva e finita.")
    grupos = df.loc[observado, variavel].reset_index(drop=True)
    tabela = pd.Series(y).groupby(grupos, observed=True, dropna=False).agg(
        volume="size", eventos="sum"
    )
    tabela["nao_eventos"] = tabela["volume"] - tabela["eventos"]
    tabela["taxa_evento"] = tabela["eventos"] / tabela["volume"]
    eventos = tabela["eventos"] + suavizacao
    nao_eventos = tabela["nao_eventos"] + suavizacao
    tabela["dist_eventos"] = eventos / eventos.sum()
    tabela["dist_nao_eventos"] = nao_eventos / nao_eventos.sum()
    tabela["woe"] = np.log(tabela["dist_eventos"] / tabela["dist_nao_eventos"])
    tabela["iv"] = (tabela["dist_eventos"] - tabela["dist_nao_eventos"]) * tabela["woe"]
    return tabela


def estatisticas_moveis(df, grupo, tempo, valor, janela, *, min_periodos=1):
    """Calcula média, desvio, mínimo e máximo das últimas linhas do grupo.

    Exclui a linha atual. Exige uma linha por grupo e instante para impedir
    que empates de tempo introduzam informação indisponível no corte.
    Preserva a ordem e o índice do DataFrame recebido.
    """
    if df[[grupo, tempo]].isna().any().any() or df.duplicated([grupo, tempo]).any():
        raise ValueError("Grupo e tempo devem ser preenchidos e únicos em conjunto.")
    dados = df[[grupo, tempo, valor]].reset_index(drop=True).sort_values(tempo, kind="stable")
    historico = dados.groupby(grupo, observed=True)[valor].shift(1)
    janela_movel = historico.groupby(dados[grupo], observed=True).rolling(
        janela, min_periods=min_periodos
    )
    resumo = janela_movel.agg(["mean", "std", "min", "max"]).droplevel(0).sort_index()
    resumo.columns = [f"{valor}_{nome}_{janela}" for nome in ("media", "desvio", "min", "max")]
    resumo.index = df.index
    return resumo


# ============================================================================
# 3. Seleção de features
# ============================================================================


def cria_seletor_features(
    estimador, *, limiar="median", max_features=None, saida_pandas=False
):
    """Cria seleção supervisionada por importância de árvore ou coeficientes.

    Insira o seletor entre o pré-processamento e o modelo. Assim, o ajuste
    é repetido dentro do treino de cada fold.
    """
    seletor = SelectFromModel(estimador, threshold=limiar, max_features=max_features)
    if saida_pandas:
        seletor.set_output(transform="pandas")
    return seletor


def seleciona_por_correlacao(df, variaveis, *, limiar=0.95, metodo="spearman"):
    """Retém a primeira variável de cada par altamente correlacionado.

    Passe as colunas numéricas na ordem de preferência e use somente o
    treino. Devolve colunas retidas e razões para exclusão. Correlações
    indefinidas ficam fora do critério.
    """
    if not 0 < limiar <= 1:
        raise ValueError("Use um limiar maior que zero e até um.")
    variaveis = list(variaveis)
    matriz = df[variaveis].corr(method=metodo).abs()
    retidas, exclusoes = [], []
    for variavel in variaveis:
        correlacoes = matriz.loc[variavel, retidas]
        redundantes = correlacoes[correlacoes >= limiar]
        if redundantes.empty:
            retidas.append(variavel)
        else:
            referencia = redundantes.idxmax()
            exclusoes.append((variavel, referencia, redundantes[referencia]))
    return retidas, pd.DataFrame(
        exclusoes, columns=["excluida", "retida", "correlacao_absoluta"]
    )


# ============================================================================
# 4. Modelagem
# ============================================================================


def _monta_pipeline(estimador, preprocessador, seletor):
    etapas = []
    if preprocessador is not None:
        etapas.append(("preprocessador", clone(preprocessador)))
    if seletor is not None:
        etapas.append(("seletor", clone(seletor)))
    if etapas:
        etapas.append(("modelo", estimador))
        return Pipeline(etapas)
    return estimador


# ----------------------------------------------------------------------------
# Configuração dos classificadores binários
# ----------------------------------------------------------------------------


def cria_classificador(
    modelo, parametros=None, *, preprocessador=None, seletor=None,
    class_weight=None, random_state=RANDOM_STATE,
):
    """Monta um classificador binário com hiperparâmetros de partida explícitos.

    class_weight pode ser um dicionário por rótulo ou 'balanced'. Use uma
    amostra representativa para verificar a calibração após ponderar classes.
    """
    if modelo == "logistica":
        padroes = dict(
            C=1.0,                     # C menor aumenta a regularização.
            solver="lbfgs",             # Otimização para a penalização L2 padrão.
            max_iter=1000,
            class_weight=class_weight,
            random_state=random_state,
        )
        classe_modelo = LogisticRegression
    elif modelo == "random_forest":
        padroes = dict(
            n_estimators=100,
            criterion="gini",
            max_depth=None,             # Limite a profundidade se houver sobreajuste.
            min_samples_leaf=1,
            bootstrap=True,             # Cada árvore aprende de uma reamostragem.
            class_weight=class_weight,
            random_state=random_state,
        )
        classe_modelo = RandomForestClassifier
    elif modelo == "lightgbm":
        from lightgbm import LGBMClassifier

        padroes = dict(
            objective="binary",
            n_estimators=100,           # Total de etapas de boosting.
            learning_rate=0.1,          # Peso da contribuição de cada árvore.
            num_leaves=31,              # Capacidade máxima de cada árvore.
            min_child_samples=20,       # Reduz folhas com poucas observações.
            importance_type="split",    # Use 'gain' para somar ganho das divisões.
            class_weight=class_weight,
            random_state=random_state,
            verbosity=-1,
        )
        classe_modelo = LGBMClassifier
    else:
        raise ValueError("Use 'logistica', 'random_forest' ou 'lightgbm'.")

    padroes.update(parametros or {})
    return _monta_pipeline(classe_modelo(**padroes), preprocessador, seletor)


# ----------------------------------------------------------------------------
# Configuração dos regressores e transformação do target
# ----------------------------------------------------------------------------


def _log1p_target(y):
    if np.any(y < 0):
        raise ValueError("O ajuste para RMSLE exige target não negativo.")
    return np.log1p(y)


def _inverte_log_target(y):
    return np.maximum(np.expm1(y), 0)


def cria_regressor(
    modelo, parametros=None, *, preprocessador=None, seletor=None,
    perda=None, random_state=RANDOM_STATE,
):
    """Monta um regressor de uma saída.

    LightGBM aceita perda='rmse', 'mae', 'huber', 'gamma' ou 'rmsle'.
    Gamma exige target estritamente positivo. RMSLE ajusta log1p no treino
    e aplica expm1 na predição, com limite inferior zero. Nesse caso, os
    parâmetros do estimador ficam em regressor__ ou regressor__modelo__.
    """
    if perda is not None and modelo != "lightgbm":
        raise ValueError("O argumento perda é específico do LightGBM.")

    if modelo == "linear":
        padroes = dict(fit_intercept=True)  # Estima o intercepto junto aos coeficientes.
        classe_modelo = LinearRegression
    elif modelo == "random_forest":
        padroes = dict(
            n_estimators=100,
            criterion="squared_error",     # Divisões reduzem o erro quadrático na folha.
            max_depth=None,
            min_samples_leaf=1,
            max_features=1.0,
            bootstrap=True,
            random_state=random_state,
        )
        classe_modelo = RandomForestRegressor
    elif modelo == "lightgbm":
        from lightgbm import LGBMRegressor

        configuracao_perdas = {
            "rmse": ("regression", "rmse"),
            "mae": ("regression_l1", "l1"),
            "huber": ("huber", "l1"),       # Ajuste alpha para mudar a robustez.
            "gamma": ("gamma", "gamma"),
            "rmsle": ("regression", "rmse"),  # Erro quadrático no espaço log1p.
        }
        if perda is not None and perda not in configuracao_perdas:
            raise ValueError("Use perda='rmse', 'mae', 'huber', 'gamma' ou 'rmsle'.")
        objetivo, metrica = configuracao_perdas[perda or "rmse"]
        padroes = dict(
            objective=objetivo,
            metric=metrica,
            n_estimators=100,
            learning_rate=0.1,
            num_leaves=31,
            min_child_samples=20,
            importance_type="split",
            random_state=random_state,
            verbosity=-1,
        )
        classe_modelo = LGBMRegressor
    else:
        raise ValueError("Use 'linear', 'random_forest' ou 'lightgbm'.")

    padroes.update(parametros or {})
    regressor = _monta_pipeline(classe_modelo(**padroes), preprocessador, seletor)
    if perda == "rmsle":
        return TransformedTargetRegressor(
            regressor=regressor, func=_log1p_target, inverse_func=_inverte_log_target,
        )
    return regressor


def cria_modelo(
    tarefa, modelo, parametros=None, *, preprocessador=None, seletor=None,
    random_state=RANDOM_STATE,
):
    """Cria um estimador treinável com fit, predict e, na classificação, predict_proba.

    tarefa aceita 'classificacao' ou 'regressao'. modelo aceita 'lightgbm'
    e 'random_forest' nas duas tarefas, 'logistica' na classificação e
    'linear' na regressão. Com pré-processador, devolve um Pipeline com
    as etapas 'preprocessador' e 'modelo'.
    """
    opcoes = dict(preprocessador=preprocessador, seletor=seletor, random_state=random_state)
    if tarefa == "classificacao":
        return cria_classificador(modelo, parametros, **opcoes)
    if tarefa == "regressao":
        return cria_regressor(modelo, parametros, **opcoes)
    raise ValueError("Use tarefa='classificacao' ou tarefa='regressao'.")


# ----------------------------------------------------------------------------
# 4.1 Treinamento e escoragem de classificação
# ----------------------------------------------------------------------------


def escora_classificador(classificador, x, *, classe_positiva=1, cutoff=0.5):
    """Devolve probabilidades das duas classes e rótulo sob o cutoff informado."""
    classes = list(classificador.classes_)
    if len(classes) != 2 or classe_positiva not in classes:
        raise ValueError("Informe um classificador binário com a classe positiva indicada.")
    if not (0 <= cutoff <= 1 or cutoff == np.inf):
        raise ValueError("Use cutoff em [0, 1] ou +inf.")

    # O sklearn ordena classes pelo rótulo. A classe positiva pode estar na coluna zero.
    indice_positivo = classes.index(classe_positiva)
    indice_negativo = 1 - indice_positivo
    probabilidades = classificador.predict_proba(x)
    proba_positiva = probabilidades[:, indice_positivo]
    predicao = np.where(proba_positiva >= cutoff, classe_positiva, classes[indice_negativo])
    return pd.DataFrame({
        "proba_negativa": probabilidades[:, indice_negativo],
        "proba_positiva": proba_positiva,
        "predicao": predicao,
    }, index=x.index if isinstance(x, pd.DataFrame) else None)


def treina_classificador(
    classificador, x_treino, y_treino, *, amostras=None, classe_positiva=1, cutoff=0.5,
):
    """Ajusta um clone e escora treino e demais amostras {nome: X}."""
    _target_binario(y_treino, classe_positiva, exigir_duas=True)
    modelo = clone(classificador)
    modelo.fit(x_treino, y_treino)
    resultados = {}
    for etapa, x in {**(amostras or {}), "treino": x_treino}.items():
        resultados[etapa] = escora_classificador(
            modelo, x, classe_positiva=classe_positiva, cutoff=cutoff
        )
    return modelo, resultados


# ----------------------------------------------------------------------------
# 4.2 Treinamento e escoragem de regressão
# ----------------------------------------------------------------------------


def treina_regressor(regressor, x_treino, y_treino, *, amostras=None):
    """Ajusta um clone e devolve predições em escala original por amostra."""
    modelo = clone(regressor)
    modelo.fit(x_treino, y_treino)
    resultados = {}
    for etapa, x in {**(amostras or {}), "treino": x_treino}.items():
        resultados[etapa] = pd.Series(
            modelo.predict(x), name="predicao",
            index=x.index if isinstance(x, pd.DataFrame) else None,
        )
    return modelo, resultados


# ============================================================================
# 5. Validação e otimização
# ============================================================================


def separa_amostras_temporais(df, coluna_data, janelas):
    """Divide a base em janelas nomeadas {etapa: (inicio, fim)} do tipo [início, fim).

    As janelas devem ser disjuntas. Lacunas deliberadas podem representar
    o tempo necessário para maturação do target. Linhas fora das janelas
    ficam fora do retorno. Cada amostra é ordenada pela coluna temporal.
    """
    datas = pd.to_datetime(df[coluna_data])
    if datas.isna().any() or not janelas:
        raise ValueError("Informe datas válidas e ao menos uma janela.")
    limites = sorted(
        (pd.Timestamp(inicio), pd.Timestamp(fim), etapa)
        for etapa, (inicio, fim) in janelas.items()
    )
    amostras = {}
    fim_anterior = None
    for inicio, fim, etapa in limites:
        if pd.isna(inicio) or pd.isna(fim) or inicio >= fim:
            raise ValueError(f"Intervalo inválido para '{etapa}'.")
        if fim_anterior is not None and inicio < fim_anterior:
            raise ValueError(f"Janela '{etapa}' sobrepõe a janela anterior.")
        posicoes = np.flatnonzero((datas >= inicio) & (datas < fim))
        ordem = datas.iloc[posicoes].to_numpy().argsort(kind="stable")
        amostras[etapa] = df.iloc[posicoes[ordem]].copy()
        fim_anterior = fim
    return amostras


def cria_validacao_cruzada(tarefa, n_splits=5, *, random_state=RANDOM_STATE):
    """Cria folds aleatórios para observações independentes.

    Para séries temporais, grafos com snapshots ou dados agrupados, forneça
    às funções de validação os índices de um particionamento apropriado.
    """
    if tarefa == "classificacao":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    if tarefa == "regressao":
        return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    raise ValueError("Use tarefa='classificacao' ou tarefa='regressao'.")


def validacao_cruzada(modelo, x, y, *, cv, scoring, grupos=None, n_jobs=None):
    """Devolve tempos e métricas por fold, conforme o sinal do scorer sklearn."""
    resultados = cross_validate(
        modelo, x, y, cv=cv, scoring=scoring, groups=grupos,
        n_jobs=n_jobs, error_score="raise",
    )
    tabela = pd.DataFrame(resultados)
    tabela.index = pd.RangeIndex(1, len(tabela) + 1, name="fold")
    return tabela


# ----------------------------------------------------------------------------
# 5.1 Validação com predições fora do treino de cada fold
# ----------------------------------------------------------------------------


def _seleciona_linhas(dados, posicoes):
    if hasattr(dados, "iloc"):
        return dados.iloc[posicoes]
    if isinstance(dados, (list, tuple)):
        return np.asarray(dados)[posicoes]
    return dados[posicoes]


def validacao_cruzada_classificacao(
    classificador, x, y, *, cv=None, grupos=None, classe_positiva=1, cutoff=0.5,
):
    """Devolve métricas por fold e probabilidades de validação com posição original."""
    y = np.asarray(y)
    _target_binario(y, classe_positiva, exigir_duas=True)
    if cv is None:
        cv = cria_validacao_cruzada("classificacao")
    particao = check_cv(cv, y, classifier=True)
    metricas_folds, predicoes_folds = [], []
    for fold, (idx_treino, idx_validacao) in enumerate(particao.split(x, y, grupos), 1):
        # Cada fold ajusta sua própria imputação, seleção e classificação.
        modelo = clone(classificador).fit(_seleciona_linhas(x, idx_treino), y[idx_treino])
        escoragem = escora_classificador(
            modelo, _seleciona_linhas(x, idx_validacao),
            classe_positiva=classe_positiva, cutoff=cutoff,
        )
        observado = y[idx_validacao]
        metricas = metricas_classificacao(
            observado, escoragem["proba_positiva"], cutoff=cutoff, classe_positiva=classe_positiva,
        )
        metricas_folds.append({"fold": fold, **metricas})
        predicoes_folds.append(escoragem.assign(fold=fold, posicao=idx_validacao, observado=observado))
    return pd.DataFrame(metricas_folds).set_index("fold"), pd.concat(predicoes_folds)


def validacao_cruzada_regressao(regressor, x, y, *, cv=None, grupos=None):
    """Devolve métricas por fold e predições de validação na escala original."""
    y = np.asarray(y)
    if cv is None:
        cv = cria_validacao_cruzada("regressao")
    particao = check_cv(cv, y)
    metricas_folds, predicoes_folds = [], []
    for fold, (idx_treino, idx_validacao) in enumerate(particao.split(x, y, grupos), 1):
        modelo = clone(regressor).fit(_seleciona_linhas(x, idx_treino), y[idx_treino])
        x_validacao = _seleciona_linhas(x, idx_validacao)
        observado = y[idx_validacao]
        predicao = modelo.predict(x_validacao)
        metricas_folds.append({"fold": fold, **metricas_regressao(observado, predicao)})
        predicoes_folds.append(pd.DataFrame({
            "fold": fold, "posicao": idx_validacao, "observado": observado, "predicao": predicao,
        }, index=x_validacao.index if isinstance(x_validacao, pd.DataFrame) else None))
    return pd.DataFrame(metricas_folds).set_index("fold"), pd.concat(predicoes_folds)


# ----------------------------------------------------------------------------
# 5.2 Espaços de busca por tarefa e família de modelo
# ----------------------------------------------------------------------------


def espaco_classificacao(modelo):
    """Sugere candidatos para validação. Ajuste as faixas à população de treino."""
    if modelo == "logistica":
        return {
            "C": [0.01, 0.1, 1, 10, 100],          # Regularização inversa.
            "class_weight": [None, "balanced"],    # Ponderação pela frequência das classes.
        }
    if modelo == "random_forest":
        return {
            "n_estimators": [100, 200, 400],
            "criterion": ["gini", "entropy"],
            "max_depth": [4, 8, 12, None],
            "min_samples_leaf": [1, 5, 20],
            "class_weight": [None, "balanced"],
        }
    if modelo == "lightgbm":
        return {
            "n_estimators": [100, 200, 400],
            "learning_rate": [0.025, 0.05, 0.1],    # Avalie em conjunto com o número de árvores.
            "num_leaves": [7, 15, 31],
            "min_child_samples": [10, 30, 80],
            "reg_lambda": [0.0, 1.0, 5.0],
            "class_weight": [None, "balanced"],
        }
    raise ValueError("Use 'logistica', 'random_forest' ou 'lightgbm'.")


def espaco_regressao(modelo):
    """Sugere candidatos para as perdas e estruturas usuais de regressão."""
    if modelo == "linear":
        return {"fit_intercept": [True, False]}    # Sem intercepto, a reta passa pela origem.
    if modelo == "random_forest":
        return {
            "n_estimators": [100, 200, 400],
            "max_depth": [6, 12, 20, None],
            "min_samples_leaf": [1, 5, 20],
            "max_features": [0.5, 0.8, 1.0],       # Fração de variáveis testadas na divisão.
        }
    if modelo == "lightgbm":
        return {
            "n_estimators": [100, 250, 500],
            "learning_rate": [0.02, 0.05, 0.1],
            "num_leaves": [15, 31, 63],
            "min_child_samples": [10, 30, 80],
            "max_bin": [63, 127, 255],            # Resolução dos histogramas de valores.
            "reg_lambda": [0.0, 1.0, 5.0],
        }
    raise ValueError("Use 'linear', 'random_forest' ou 'lightgbm'.")


def _prefixa_espaco(espaco, estimador):
    prefixo = ""
    if isinstance(estimador, TransformedTargetRegressor):
        prefixo = "regressor__"
        estimador = estimador.regressor
    if isinstance(estimador, Pipeline):
        prefixo += "modelo__"
    # Permite também chaves explícitas para pré-processamento e seleção.
    return {
        chave if "__" in chave else f"{prefixo}{chave}": valores
        for chave, valores in espaco.items()
    }


def otimiza_classificador(
    modelo, x, y, *, cv=None, scoring="roc_auc", parametros_modelo=None, espaco=None,
    preprocessador=None, seletor=None, grupos=None, estrategia="aleatoria", n_iter=20,
    n_jobs=None, random_state=RANDOM_STATE,
):
    """Busca um classificador com CV estratificada por padrão e refit no desenvolvimento.

    Scorers que exigem um rótulo positivo específico devem ser configurados
    pelo projeto. Use outro splitter se houver dependência temporal ou por grupo.
    """
    classificador = cria_classificador(
        modelo, parametros_modelo, preprocessador=preprocessador,
        seletor=seletor, random_state=random_state,
    )
    candidatos = espaco_classificacao(modelo) if espaco is None else espaco
    if cv is None:
        cv = cria_validacao_cruzada("classificacao", random_state=random_state)
    return otimiza_modelo(
        classificador, x, y, _prefixa_espaco(candidatos, classificador),
        cv=cv, scoring=scoring, grupos=grupos, estrategia=estrategia, n_iter=n_iter,
        n_jobs=n_jobs, random_state=random_state,
    )


def otimiza_regressor(
    modelo, x, y, *, cv=None, scoring="neg_mean_absolute_error", parametros_modelo=None,
    espaco=None, preprocessador=None, seletor=None, perda=None, grupos=None,
    estrategia="aleatoria", n_iter=20, n_jobs=None, random_state=RANDOM_STATE,
):
    """Busca um regressor com KFold por padrão e scorer na escala original.

    A perda de treino e a métrica de seleção são decisões independentes.
    Por exemplo, use perda='rmsle' e scoring='neg_root_mean_squared_log_error'
    para selecionar o modelo pelo erro logarítmico em predições na escala original.
    """
    regressor = cria_regressor(
        modelo, parametros_modelo, preprocessador=preprocessador,
        seletor=seletor, perda=perda, random_state=random_state,
    )
    candidatos = espaco_regressao(modelo) if espaco is None else espaco
    if cv is None:
        cv = cria_validacao_cruzada("regressao", random_state=random_state)
    return otimiza_modelo(
        regressor, x, y, _prefixa_espaco(candidatos, regressor),
        cv=cv, scoring=scoring, grupos=grupos, estrategia=estrategia, n_iter=n_iter,
        n_jobs=n_jobs, random_state=random_state,
    )


# ----------------------------------------------------------------------------
# 5.3 Execução da busca e relatório de hiperparâmetros
# ----------------------------------------------------------------------------


def otimiza_modelo(
    modelo, x, y, parametros, *, cv, scoring, n_iter=20, grupos=None,
    n_jobs=None, random_state=RANDOM_STATE, estrategia="aleatoria", refit=True,
):
    """Busca hiperparâmetros e reajusta o melhor estimador em x e y.

    Use chaves como 'modelo__n_estimators' quando receber um Pipeline.
    Passe somente os dados disponibilizados para seleção do modelo.
    """
    opcoes = dict(cv=cv, scoring=scoring, n_jobs=n_jobs, error_score="raise",
                  refit=refit, return_train_score=True)
    if estrategia == "aleatoria":
        busca = RandomizedSearchCV(
            modelo, parametros, n_iter=n_iter, random_state=random_state, **opcoes
        )
    elif estrategia == "grade":
        busca = GridSearchCV(modelo, parametros, **opcoes)
    elif estrategia == "bayesiana":
        from skopt import BayesSearchCV

        # Listas representam categorias discretas, inclusive quando têm dois valores.
        from skopt.space import Categorical

        espaco_bayesiano = {
            nome: Categorical(valores) if isinstance(valores, list) else valores
            for nome, valores in parametros.items()
        }
        busca = BayesSearchCV(
            modelo, espaco_bayesiano, n_iter=n_iter, random_state=random_state, **opcoes
        )
    else:
        raise ValueError("Use estrategia='aleatoria', 'grade' ou 'bayesiana'.")
    busca.fit(x, y, groups=grupos)
    return busca


def tabela_otimizacao(busca):
    """Organiza candidatos, dispersão e gap entre scores de treino e validação."""
    tabela = pd.DataFrame(busca.cv_results_)
    sufixos = [coluna.removeprefix("mean_test_") for coluna in tabela if coluna.startswith("mean_test_")]
    for metrica in sufixos:
        coluna_treino = f"mean_train_{metrica}"
        if coluna_treino in tabela:
            tabela[f"gap_{metrica}"] = tabela[coluna_treino] - tabela[f"mean_test_{metrica}"]
    if "rank_test_score" in tabela:
        tabela = tabela.sort_values("rank_test_score", kind="stable")
    return tabela.reset_index(drop=True)


def otimiza_hyperopt(
    modelo, x, y, espaco, *, cv, scoring, max_evals=20, grupos=None,
    peso_gap=0, tolerancia_gap=0, random_state=RANDOM_STATE,
):
    """Busca TPE com um scorer sklearn e refit nos dados fornecidos.

    Devolve melhor modelo, parâmetros decodificados e Trials. Use
    hyperopt.pyll.scope.int para parâmetros inteiros e modelo__ em pipelines.
    A perda é -score_valid + peso_gap * max(0, score_treino - score_valid
    - tolerancia_gap). Scorers sklearn usam a convenção de maior é melhor.
    """
    try:
        from hyperopt import STATUS_OK, Trials, fmin, space_eval, tpe
    except ModuleNotFoundError as erro:
        if erro.name in {"hyperopt", "pkg_resources"}:
            raise ImportError(
                "Para TPE, instale hyperopt==0.2.7 e setuptools<81 no ambiente do notebook."
            ) from erro
        raise

    if peso_gap < 0 or tolerancia_gap < 0:
        raise ValueError("Peso e tolerância do gap devem ser não negativos.")
    cv = check_cv(cv, y, classifier=is_classifier(modelo))
    folds = list(cv.split(x, y, grupos))

    def objetivo(parametros):
        candidato = clone(modelo).set_params(**parametros)
        resultados = cross_validate(
            candidato, x, y, cv=folds, scoring=scoring,
            return_train_score=True, error_score="raise",
        )
        treino = resultados["train_score"].mean()
        validacao = resultados["test_score"].mean()
        if not np.isfinite([treino, validacao]).all():
            raise ValueError("O scorer retornou valores não finitos em pelo menos um fold.")
        penalidade = peso_gap * max(0, treino - validacao - tolerancia_gap)
        return {
            "loss": float(-validacao + penalidade), "status": STATUS_OK,
            "score_treino": float(treino), "score_validacao": float(validacao),
        }

    trials = Trials()
    resultado = fmin(
        objetivo, espaco, algo=tpe.suggest, max_evals=max_evals, trials=trials,
        rstate=np.random.default_rng(random_state), show_progressbar=False,
    )
    parametros = space_eval(espaco, resultado)
    return clone(modelo).set_params(**parametros).fit(x, y), parametros, trials


# ============================================================================
# 6. Avaliação
# ============================================================================


def _target_binario(y, classe_positiva, *, exigir_duas=False):
    y = np.asarray(y)
    if y.ndim != 1 or not y.size:
        raise ValueError("Informe um target unidimensional e não vazio.")
    classes = pd.unique(y)
    if pd.isna(classes).any() or len(classes) > 2 or (exigir_duas and len(classes) != 2):
        raise ValueError("Informe um target binário observado. Esta operação pode exigir as duas classes.")
    if len(classes) == 2 and classe_positiva not in classes:
        raise ValueError("A classe positiva deve pertencer ao target.")
    return (y == classe_positiva).astype(int)


def _vetor_probabilidades(proba):
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 1 or not proba.size or not np.all((proba >= 0) & (proba <= 1)):
        raise ValueError("Informe um vetor não vazio de probabilidades entre zero e um.")
    return proba


def metricas_classificacao(y_true, proba, *, cutoff=0.5, classe_positiva=1):
    """Avalia classificação binária com probabilidades da classe positiva.

    AUC, Gini, KS e Average Precision ficam ausentes quando a amostra tem
    uma só classe. O KS é a distância máxima entre as distribuições de scores.
    """
    y_binario = _target_binario(y_true, classe_positiva)
    proba = _vetor_probabilidades(proba)
    if len(y_binario) != len(proba) or not (0 <= cutoff <= 1 or cutoff == np.inf):
        raise ValueError("Verifique o tamanho dos vetores e use cutoff em [0, 1] ou +inf.")
    predicao = proba >= cutoff
    auc, ks, ap = np.nan, np.nan, np.nan
    if 0 < y_binario.sum() < len(y_binario):
        auc = roc_auc_score(y_binario, proba)
        fpr, tpr, _ = roc_curve(y_binario, proba, drop_intermediate=False)
        ks = np.abs(tpr - fpr).max()
        ap = average_precision_score(y_binario, proba)

    vn, fp, fn, vp = confusion_matrix(y_binario, predicao, labels=[0, 1]).ravel()
    return {
        "volume": len(y_binario),
        "prevalencia": y_binario.mean(),
        "cutoff": cutoff,
        "roc_auc": auc,
        "gini": 2 * auc - 1,
        "ks": ks,
        "average_precision": ap,
        "log_loss": log_loss(y_binario, proba, labels=[0, 1]),
        "brier": brier_score_loss(y_binario, proba),
        "acuracia": accuracy_score(y_binario, predicao),
        "precisao": precision_score(y_binario, predicao, zero_division=0),
        "recall": recall_score(y_binario, predicao, zero_division=0),
        "f1": f1_score(y_binario, predicao, zero_division=0),
        "taxa_acao": predicao.mean(),
        "vn": vn, "fp": fp, "fn": fn, "vp": vp,
    }


def metricas_regressao(y_true, y_pred):
    """Avalia regressão de uma saída. O viés é predito menos observado.

    RMSLE requer valores não negativos. MAPE exclui alvos iguais a zero
    e informa a quantidade de observações usadas no cálculo.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Informe vetores unidimensionais para regressão de uma saída.")
    mae = mean_absolute_error(y_true, y_pred)
    r2 = np.nan
    if len(y_true) > 1 and np.ptp(y_true) > 0:
        r2 = r2_score(y_true, y_pred)
    rmsle = np.nan
    if np.all(y_true >= 0) and np.all(y_pred >= 0):
        rmsle = np.sqrt(mean_squared_log_error(y_true, y_pred))
    alvo_nao_zero = y_true != 0
    erro_percentual = np.abs(
        (y_pred[alvo_nao_zero] - y_true[alvo_nao_zero]) / y_true[alvo_nao_zero]
    )
    return {
        "volume": len(y_true),
        "mae": mae,
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2,
        "vies": np.mean(y_pred - y_true),
        "rmsle": rmsle,
        "mape_alvos_nao_zero": erro_percentual.mean() if erro_percentual.size else np.nan,
        "volume_mape": erro_percentual.size,
    }


def avalia_classificador(classificador, amostras, *, cutoff=0.5, classe_positiva=1):
    """Avalia probabilidades e decisões de um classificador em {etapa: (x, y)}."""
    classes = list(classificador.classes_)
    if len(classes) != 2 or classe_positiva not in classes:
        raise ValueError("Informe um classificador binário com a classe positiva indicada.")
    indice_positivo = classes.index(classe_positiva)

    resultados = {}
    for etapa, (x, y) in amostras.items():
        if not pd.Series(y).isin(classes).all():
            raise ValueError(f"A amostra '{etapa}' contém rótulos fora das classes do modelo.")
        proba = classificador.predict_proba(x)[:, indice_positivo]
        resultados[etapa] = metricas_classificacao(
            y, proba, cutoff=cutoff, classe_positiva=classe_positiva
        )
    return pd.DataFrame.from_dict(resultados, orient="index").rename_axis("etapa")


def avalia_regressor(regressor, amostras):
    """Avalia erros de um regressor na escala original em {etapa: (x, y)}."""
    resultados = {
        etapa: metricas_regressao(y, regressor.predict(x))
        for etapa, (x, y) in amostras.items()
    }
    return pd.DataFrame.from_dict(resultados, orient="index").rename_axis("etapa")


def avalia_modelo(modelo, amostras, *, tarefa, cutoff=0.5, classe_positiva=1):
    """Encaminha a avaliação de um modelo já ajustado para a tarefa indicada."""
    if tarefa == "classificacao":
        return avalia_classificador(modelo, amostras, cutoff=cutoff, classe_positiva=classe_positiva)
    if tarefa == "regressao":
        return avalia_regressor(modelo, amostras)
    raise ValueError("Use tarefa='classificacao' ou tarefa='regressao'.")


def compara_modelos(modelos, amostras, *, tarefa, cutoff=0.5, classe_positiva=1):
    """Consolida métricas de estimadores já ajustados sobre as mesmas amostras."""
    tabelas = {
        nome: avalia_modelo(
            modelo, amostras, tarefa=tarefa, cutoff=cutoff, classe_positiva=classe_positiva
        )
        for nome, modelo in modelos.items()
    }
    return pd.concat(tabelas, names=["modelo", "etapa"])


def metricas_por_grupo(
    df, grupo, observado, predito, *, tarefa, cutoff=0.5, classe_positiva=1
):
    """Computa métricas por segmento, faixa, safra ou período já definido."""
    if tarefa not in {"classificacao", "regressao"}:
        raise ValueError("Use tarefa='classificacao' ou tarefa='regressao'.")
    tabelas = []
    for nome, dados in df.groupby(grupo, observed=True, dropna=False):
        if tarefa == "classificacao":
            metricas = metricas_classificacao(
                dados[observado], dados[predito], cutoff=cutoff, classe_positiva=classe_positiva
            )
        else:
            metricas = metricas_regressao(dados[observado], dados[predito])
        tabelas.append({grupo: nome, **metricas})
    return pd.DataFrame(tabelas)


def plota_curvas_classificacao(y_true, proba, *, classe_positiva=1):
    """Devolve a figura com ROC e Precision–Recall para uma amostra binária."""
    y = _target_binario(y_true, classe_positiva, exigir_duas=True)
    proba = _vetor_probabilidades(proba)
    fpr, tpr, _ = roc_curve(y, proba)
    precisao, recall, _ = precision_recall_curve(y, proba)
    figura, (roc, pr) = plt.subplots(1, 2, figsize=(10, 4))
    roc.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y, proba):.3f}")
    roc.plot([0, 1], [0, 1], "--", color="gray")
    roc.set(xlabel="Taxa de falsos positivos", ylabel="Recall", title="ROC")
    pr.plot(recall, precisao, label=f"AP = {average_precision_score(y, proba):.3f}")
    pr.axhline(y.mean(), linestyle="--", color="gray", label="Prevalência")
    pr.set(xlabel="Recall", ylabel="Precisão", title="Precision–Recall")
    roc.legend()
    pr.legend()
    figura.tight_layout()
    return figura, (roc, pr)


def plota_residuos(y_true, y_pred):
    """Mostra resíduos predito menos observado por valor predito e sua distribuição."""
    metricas_regressao(y_true, y_pred)
    residuos = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    figura, (dispersao, histograma) = plt.subplots(1, 2, figsize=(10, 4))
    dispersao.scatter(y_pred, residuos, alpha=0.4)
    dispersao.axhline(0, color="gray", linestyle="--")
    dispersao.set(xlabel="Predito", ylabel="Resíduo")
    histograma.hist(residuos, bins=30)
    histograma.set(xlabel="Resíduo", ylabel="Contagem")
    figura.tight_layout()
    return figura, (dispersao, histograma)


def plota_metricas_temporais(df, periodo, metricas, *, referencias=None):
    """Plota uma série por painel, com referência opcional por métrica."""
    metricas, eixos = _eixos_por_variavel(
        metricas, usar_subplot=True, figsize=(6, 3.5)
    )
    figura = eixos[0].figure
    dados = df
    if isinstance(df[periodo].dtype, pd.PeriodDtype):
        dados = df.assign(**{periodo: df[periodo].dt.to_timestamp()})
    for metrica, eixo in zip(metricas, eixos):
        plota_grafico_linhas(dados, periodo, metrica, ax=eixo, titulo=metrica, rotation=30)
        if metrica in (referencias or {}):
            eixo.axhline(referencias[metrica], color="gray", linestyle="--", label="Referência")
            eixo.legend()
    figura.tight_layout()
    return figura, eixos


def plota_matriz_confusao(y_true, proba, *, classe_positiva=1, cutoff=0.5, ax=None):
    """Mostra contagens de verdadeiros e falsos positivos e negativos."""
    metricas = metricas_classificacao(y_true, proba, classe_positiva=classe_positiva, cutoff=cutoff)
    matriz = np.array([[metricas["vn"], metricas["fp"]], [metricas["fn"], metricas["vp"]]])
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    imagem = ax.imshow(matriz, cmap="Blues")
    rotulos = ["Negativa", "Positiva"]
    ax.set_xticks([0, 1], labels=rotulos)
    ax.set_yticks([0, 1], labels=rotulos)
    ax.set(xlabel="Classe predita", ylabel="Classe observada", title=f"Cutoff = {cutoff:.3g}")
    for linha, coluna in np.ndindex(matriz.shape):
        cor = "white" if matriz[linha, coluna] > matriz.max() / 2 else "black"
        ax.text(coluna, linha, str(matriz[linha, coluna]), ha="center", va="center", color=cor)
    ax.figure.colorbar(imagem, ax=ax, label="Contagem")
    return ax


# ============================================================================
# 7. Calibração de probabilidades
# ============================================================================


def calibra_classificador(modelo, x, y, *, cv, metodo="sigmoid"):
    """Ajusta modelo e calibração por CV, com 'sigmoid' ou 'isotonic'.

    Forneça folds compatíveis com a amostra. Para calibrar um score já
    produzido em outra amostra, use ajusta_calibrador_score.
    """
    return CalibratedClassifierCV(modelo, method=metodo, cv=cv).fit(x, y)


def ajusta_calibrador_score(score, y, metodo="sigmoid", *, classe_positiva=1):
    """Ajusta P(evento | score) numa amostra separada do ajuste do modelo.

    'sigmoid' ajusta regressão logística sobre o score fornecido. 'isotonic'
    ajusta uma função monótona e constante fora dos limites observados.
    """
    score = _vetor_probabilidades(score)
    y = _target_binario(y, classe_positiva, exigir_duas=True)
    if metodo == "sigmoid":
        return LogisticRegression(random_state=RANDOM_STATE).fit(score.reshape(-1, 1), y)
    if metodo == "isotonic":
        return IsotonicRegression(out_of_bounds="clip").fit(score, y)
    raise ValueError("Use metodo='sigmoid' ou metodo='isotonic'.")


def prediz_calibrador(calibrador, score):
    """Devolve a probabilidade calibrada da classe positiva definida no ajuste."""
    score = _vetor_probabilidades(score)
    if isinstance(calibrador, IsotonicRegression):
        return calibrador.predict(score)
    return calibrador.predict_proba(score.reshape(-1, 1))[:, 1]


def plota_calibracao(y_true, probabilidades, *, classe_positiva=1, n_bins=10, ax=None):
    """Compara frequência observada e score médio para cada série nomeada."""
    y = _target_binario(y_true, classe_positiva, exigir_duas=True)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    for nome, proba in probabilidades.items():
        observada, prevista = calibration_curve(
            y, _vetor_probabilidades(proba), n_bins=n_bins, strategy="quantile"
        )
        ax.plot(prevista, observada, "o-", label=nome)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="Probabilidade média", ylabel="Frequência observada")
    ax.legend()
    return ax


# ============================================================================
# 8. Cutoff, capacidade e política
# ============================================================================


def curva_cutoff(
    y_true, proba, *, classe_positiva=1, ganho_acao=None, ganho_sem_acao=None,
):
    """Avalia todos os cortes distintos, incluindo +inf para nenhuma ação.

    Ganhos são escalares ou vetores por linha. O ganho incremental soma
    ganho_acao - ganho_sem_acao apenas nas linhas acionadas. Empates
    sempre entram juntos e a decisão usa proba >= cutoff.
    """
    y = _target_binario(y_true, classe_positiva)
    proba = _vetor_probabilidades(proba)
    if len(y) != len(proba):
        raise ValueError("Target e probabilidades devem ter o mesmo tamanho.")
    dados = pd.DataFrame({"cutoff": proba, "volume": 1, "vp": y})
    if ganho_acao is not None or ganho_sem_acao is not None:
        com_acao = np.broadcast_to(0 if ganho_acao is None else ganho_acao, y.shape)
        sem_acao = np.broadcast_to(0 if ganho_sem_acao is None else ganho_sem_acao, y.shape)
        dados["ganho_incremental"] = com_acao.astype(float) - sem_acao.astype(float)
        if not np.isfinite(dados["ganho_incremental"]).all():
            raise ValueError("Informe ganhos finitos em todas as linhas.")
    tabela = dados.groupby("cutoff").sum().sort_index(ascending=False).cumsum()
    tabela.loc[np.inf] = 0
    tabela = tabela.sort_index(ascending=False)
    tabela["fp"] = tabela["volume"] - tabela["vp"]
    tabela["fn"] = y.sum() - tabela["vp"]
    tabela["vn"] = len(y) - y.sum() - tabela["fp"]
    tabela["taxa_acao"] = tabela["volume"] / len(y)
    tabela["precisao"] = tabela["vp"] / tabela["volume"].clip(lower=1)
    tabela["recall"] = tabela["vp"] / max(y.sum(), 1)
    denominador = 2 * tabela["vp"] + tabela["fp"] + tabela["fn"]
    tabela["f1"] = 2 * tabela["vp"] / denominador.clip(lower=1)
    tabela["youden"] = tabela["recall"] - tabela["fp"] / max(len(y) - y.sum(), 1)
    return tabela.reset_index()


def escolhe_cutoff(y_true, proba, *, criterio="f1", capacidade_max=1, **opcoes):
    """Devolve o melhor cutoff e a curva. Empates favorecem menos ações.

    Ajuste em uma amostra de política. Capacidade se refere a essa amostra
    e pode ser diferente em períodos futuros.
    """
    if criterio not in {"f1", "youden", "precisao", "recall", "ganho_incremental"}:
        raise ValueError("Critério de cutoff inválido.")
    if not 0 <= capacidade_max <= 1:
        raise ValueError("A capacidade deve estar entre zero e um.")
    tabela = curva_cutoff(y_true, proba, **opcoes)
    if criterio not in tabela:
        raise ValueError("Informe os ganhos da política para otimizar ganho_incremental.")
    elegiveis = tabela.loc[tabela["taxa_acao"] <= capacidade_max]
    melhor = elegiveis[criterio].idxmax()
    return float(tabela.loc[melhor, "cutoff"]), tabela


def tabela_capacidade(y_true, proba, capacidades, *, classe_positiva=1):
    """Avalia fila top-k sob limite estrito. Empates seguem a ordem de entrada.

    Ordene a entrada por um critério secundário determinístico. O top-k
    pode dividir um empate na fronteira e difere de aplicar score >= corte.
    """
    y = _target_binario(y_true, classe_positiva)
    proba = _vetor_probabilidades(proba)
    if len(y) != len(proba):
        raise ValueError("Target e probabilidades devem ter o mesmo tamanho.")
    ordem = np.argsort(-proba, kind="stable")
    acumulado = np.r_[0, np.cumsum(y[ordem])]
    linhas = []
    for capacidade in capacidades:
        if not 0 <= capacidade <= 1:
            raise ValueError("Cada capacidade deve estar entre zero e um.")
        volume = int(Decimal(str(capacidade)) * len(y))
        capturados = acumulado[volume]
        linhas.append({
            "capacidade": capacidade, "volume": volume, "taxa_acao": volume / len(y),
            "eventos_capturados": capturados, "precisao": capturados / max(volume, 1),
            "recall": capturados / max(y.sum(), 1), "prevalencia": y.mean(),
            "menor_score_acionado": proba[ordem[volume - 1]] if volume else np.nan,
        })
    return pd.DataFrame(linhas)


def cria_rating(score, cortes, rotulos):
    """Classifica scores em faixas ordenadas definidas previamente."""
    return pd.cut(score, [-np.inf, *cortes, np.inf], labels=rotulos, include_lowest=True)


def plota_curva_cutoff(curva, *, metricas=("precisao", "recall", "taxa_acao"), cutoff=None):
    """Visualiza o trade-off entre métricas da curva de cutoff."""
    valores = curva.loc[np.isfinite(curva["cutoff"])].sort_values("cutoff")
    metricas, eixos = _eixos_por_variavel(metricas, usar_subplot=True, figsize=(6, 3.5))
    for metrica, eixo in zip(metricas, eixos):
        eixo.plot(valores["cutoff"], valores[metrica], color="#1F77B4")
        if cutoff is not None and np.isfinite(cutoff):
            eixo.axvline(cutoff, color="#B23A48", linestyle="--", label="Cutoff escolhido")
            eixo.legend()
        eixo.set(xlabel="Cutoff", ylabel=metrica, title=metrica)
    figura = eixos[0].figure
    figura.tight_layout()
    return figura, eixos


# ============================================================================
# 9. Estabilidade
# ============================================================================


def calcula_psi(referencia, atual, *, n_bins=10, epsilon=1e-6):
    """Calcula PSI numérico com cortes por quantis da referência e faixa de nulos.

    Devolve o PSI total e as contribuições por faixa. As extremidades são
    abertas para incluir valores novos. Nulos têm sua própria contribuição.
    """
    referencia = np.asarray(referencia, dtype=float)
    atual = np.asarray(atual, dtype=float)
    if (
        referencia.ndim != 1 or atual.ndim != 1 or not len(atual)
        or not np.isfinite(referencia).any() or np.isinf(referencia).any()
        or np.isinf(atual).any() or n_bins < 1 or not 0 < epsilon < 1
    ):
        raise ValueError("Verifique amostras numéricas, referência observada, n_bins e epsilon.")
    quantis = np.linspace(0, 1, n_bins + 1)[1:-1]
    cortes = np.unique(np.nanquantile(referencia, quantis))
    limites = [-np.inf, *cortes, np.inf]
    tabela = pd.DataFrame({
        "referencia": pd.cut(referencia, limites).value_counts(),
        "atual": pd.cut(atual, limites).value_counts(),
    })
    tabela.loc["nulos"] = [np.isnan(referencia).sum(), np.isnan(atual).sum()]
    proporcoes = (tabela / tabela.sum()).clip(lower=epsilon)
    proporcoes = proporcoes / proporcoes.sum()
    tabela["proporcao_referencia"] = proporcoes["referencia"]
    tabela["proporcao_atual"] = proporcoes["atual"]
    tabela["psi"] = (proporcoes["atual"] - proporcoes["referencia"]) * np.log(
        proporcoes["atual"] / proporcoes["referencia"]
    )
    return float(tabela["psi"].sum()), tabela


def calcula_psi_temporal(df, periodo, variavel, referencia, *, n_bins=10):
    """Compara períodos já definidos com a mesma distribuição de referência."""
    linhas = []
    for nome, dados in df.groupby(periodo, observed=True, dropna=False):
        psi, _ = calcula_psi(referencia, dados[variavel], n_bins=n_bins)
        linhas.append({periodo: nome, "volume": len(dados), "psi": psi})
    return pd.DataFrame(linhas)


def plota_psi_temporal(df, periodo, variavel, referencia, *, n_bins=10):
    """Mostra PSI e composição das faixas fixas da referência por período."""
    psis, composicoes = {}, {}
    for nome, dados in df.groupby(periodo, observed=True, dropna=False):
        psi, faixas = calcula_psi(referencia, dados[variavel], n_bins=n_bins)
        psis[nome] = psi
        # A barra usa frequências observadas. A suavização serve ao cálculo do PSI.
        composicoes[nome] = faixas["atual"] / len(dados)
    if not psis:
        raise ValueError("Informe ao menos um período com observações.")
    figura, (eixo_psi, eixo_faixas) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    posicoes = np.arange(len(psis))
    eixo_psi.plot(posicoes, list(psis.values()), marker="o", color="#1F77B4")
    eixo_psi.set(ylabel="PSI", title=f"Estabilidade de {variavel}")
    distribuicoes = pd.DataFrame(composicoes).T
    acumulado = np.zeros(len(distribuicoes))
    for faixa in distribuicoes:
        proporcao = distribuicoes[faixa].to_numpy()
        eixo_faixas.bar(posicoes, proporcao, bottom=acumulado, label=str(faixa))
        acumulado += proporcao
    eixo_faixas.set_xticks(posicoes, labels=[str(nome) for nome in psis], rotation=30, ha="right")
    eixo_faixas.set(xlabel=periodo, ylabel="Proporção observada", ylim=(0, 1))
    eixo_faixas.legend(title="Faixa", bbox_to_anchor=(1, 1), loc="upper left")
    figura.tight_layout()
    return figura, pd.Series(psis, name="psi").rename_axis(periodo), distribuicoes


# ============================================================================
# 10. Intervalos de predição
# ============================================================================


def ajusta_intervalo_conformal(y_calibracao, pred_calibracao, *, alpha=0.1):
    """Estima a margem simétrica de split conformal em calibração independente.

    Use predições de um modelo já treinado. Sob permutabilidade, o intervalo
    tem cobertura marginal de pelo menos 1 - alpha. A margem pode ser
    infinita se a amostra for pequena demais para o nível solicitado.
    """
    y = np.asarray(y_calibracao, dtype=float)
    pred = np.asarray(pred_calibracao, dtype=float)
    if (
        y.ndim != 1 or y.shape != pred.shape or not y.size
        or not np.isfinite(y).all() or not np.isfinite(pred).all() or not 0 < alpha < 1
    ):
        raise ValueError("Informe vetores finitos de mesmo tamanho e alpha entre zero e um.")
    erros = np.abs(y - pred)
    ordem = int(np.ceil((len(erros) + 1) * (1 - alpha)))
    return float(np.partition(erros, ordem - 1)[ordem - 1]) if ordem <= len(erros) else np.inf


def prediz_intervalo_conformal(predicao, margem):
    """Aplica a margem ajustada a novas predições e devolve limites por linha."""
    predicao = np.asarray(predicao, dtype=float)
    if predicao.ndim != 1 or not np.isfinite(predicao).all() or not margem >= 0:
        raise ValueError("Informe predições finitas e margem não negativa.")
    return pd.DataFrame({
        "predicao": predicao, "inferior": predicao - margem, "superior": predicao + margem,
    })


def avalia_intervalos(y_true, inferior, superior):
    """Devolve cobertura empírica e largura média dos intervalos."""
    y = np.asarray(y_true, dtype=float)
    inferior = np.asarray(inferior, dtype=float)
    superior = np.asarray(superior, dtype=float)
    if (
        y.ndim != 1 or y.shape != inferior.shape or y.shape != superior.shape
        or not y.size or not np.isfinite(y).all() or not np.all(inferior <= superior)
        or np.isposinf(inferior).any() or np.isneginf(superior).any()
    ):
        raise ValueError("Verifique vetores, observações finitas e ordem dos limites.")
    return {
        "volume": len(y),
        "cobertura": np.mean((y >= inferior) & (y <= superior)),
        "largura_media": np.mean(superior - inferior),
    }


def plota_densidades_intervalos(amostras, *, predito="predicao", inferior="inferior", superior="superior"):
    """Compara as distribuições do ponto e dos limites em cada amostra."""
    nomes, eixos = _eixos_por_variavel(list(amostras), usar_subplot=True, figsize=(6, 4))
    for nome, eixo in zip(nomes, eixos):
        dados = amostras[nome]
        series = {"Limite inferior": dados[inferior], "Predição": dados[predito],
                  "Limite superior": dados[superior]}
        if any(np.isinf(serie).any() for serie in series.values()):
            raise ValueError("KDE exige limites e predições finitos.")
        compara_distribuicoes(series, modo="kde", ax=eixo)
        eixo.set(title=str(nome), xlabel="Valor")
    figura = eixos[0].figure
    figura.tight_layout()
    return figura, eixos


def plota_bandas_temporais(
    df, periodo, *, predito="predicao", inferior="inferior", superior="superior",
    observado=None, ax=None,
):
    """Mostra médias das predições e limites individuais agregados por período.

    Se observado for informado, devolve também a cobertura individual de
    cada período. A banda desenhada é o resumo das margens individuais.
    """
    colunas = [predito, inferior, superior]
    if not np.isfinite(df[colunas].to_numpy(dtype=float)).all() or (df[inferior] > df[superior]).any():
        raise ValueError("A visualização requer predições e limites finitos e ordenados.")
    grupos = df.groupby(periodo, observed=True)
    resumo = grupos[colunas].mean()
    resumo["volume"] = grupos.size()
    if observado is not None:
        coberto = df[observado].between(df[inferior], df[superior]).where(df[observado].notna())
        resumo["cobertura"] = coberto.groupby(df[periodo], observed=True).mean()
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 4))
    coordenadas = np.arange(len(resumo))
    ax.fill_between(coordenadas, resumo[inferior].to_numpy(), resumo[superior].to_numpy(),
                    color="#1FB3E5", alpha=.25, label="Médias dos limites")
    ax.plot(coordenadas, resumo[predito], color="#1F77B4", marker="o", label="Predição média")
    ax.set_xticks(coordenadas, labels=resumo.index.map(str), rotation=30, ha="right")
    ax.set(xlabel=periodo, ylabel="Valor")
    ax.legend()
    ax.figure.tight_layout()
    return ax, resumo


# ============================================================================
# 11. Explicabilidade
# ============================================================================


def importancia_por_permutacao(
    modelo, x, y, *, scoring, n_repeticoes=5, random_state=RANDOM_STATE
):
    """Mede a queda de desempenho ao embaralhar cada coluna de um DataFrame.

    Use amostra de avaliação. A interpretação é preditiva e variáveis
    correlacionadas podem dividir a importância.
    """
    resultado = permutation_importance(
        modelo, x, y, scoring=scoring, n_repeats=n_repeticoes, random_state=random_state
    )
    return pd.DataFrame({
        "variavel": x.columns,
        "importancia_media": resultado.importances_mean,
        "importancia_std": resultado.importances_std,
    }).sort_values("importancia_media", ascending=False, ignore_index=True)


def importancia_nativa(modelo, x):
    """Extrai importâncias de árvore ou coeficientes com nomes pós-transformação."""
    estimador, transformador = _separa_pipeline(modelo)
    nomes = transformador.get_feature_names_out(x.columns) if transformador is not None else x.columns
    if hasattr(estimador, "feature_importances_"):
        valores = estimador.feature_importances_
    elif hasattr(estimador, "coef_"):
        valores = np.asarray(estimador.coef_).squeeze()
        if valores.ndim > 1:
            raise ValueError("Use regressão de uma saída ou classificação binária.")
    else:
        raise ValueError("O estimador não disponibiliza importâncias ou coeficientes.")
    return pd.DataFrame({
        "variavel": nomes, "valor": np.atleast_1d(valores),
        "importancia": np.abs(np.atleast_1d(valores)),
    }).sort_values("importancia", ascending=False, ignore_index=True)


def _separa_pipeline(modelo):
    if isinstance(modelo, TransformedTargetRegressor):
        modelo = modelo.regressor_
    if isinstance(modelo, Pipeline):
        return modelo.steps[-1][1], modelo[:-1] if len(modelo.steps) > 1 else None
    return modelo, None


def calcula_shap(
    modelo, x, *, referencia=None, classe_positiva=1,
    max_amostras=500, random_state=RANDOM_STATE, escala_original=False,
):
    """Explica features transformadas de árvores e modelos lineares ajustados.

    Para lineares, passe uma referência representativa do treino. Para
    classificação devolve a explicação da classe indicada. O espaço de
    saída depende do estimador, como log-odds em logística e LightGBM
    binário padrão, e probabilidade em Random Forest. Regressão com
    perda 'rmsle' explica a saída antes da inversão de log1p por padrão.
    Nesse caso, escala_original=True usa permutação para explicar a
    predição depois da transformação inversa e requer referência de treino.
    """
    import shap
    from scipy.sparse import issparse

    estimador, transformador = _separa_pipeline(modelo)
    if max_amostras < 1 or x.empty:
        raise ValueError("Informe uma amostra não vazia e max_amostras positivo.")
    amostra = x.sample(n=max_amostras, random_state=random_state) if len(x) > max_amostras else x

    def transforma(dados):
        matriz = transformador.transform(dados) if transformador is not None else dados
        return matriz.toarray() if issparse(matriz) else np.asarray(matriz)

    nomes = transformador.get_feature_names_out(x.columns) if transformador is not None else x.columns
    matriz = transforma(amostra)
    precisa_inverter = escala_original and isinstance(modelo, TransformedTargetRegressor)
    if precisa_inverter or hasattr(estimador, "coef_"):
        if referencia is None or referencia.empty:
            raise ValueError("Informe uma referência representativa de treino para esta explicação SHAP.")
        if len(referencia) > max_amostras:
            referencia = referencia.sample(n=max_amostras, random_state=random_state)
        matriz_referencia = transforma(referencia)

    if precisa_inverter:
        def predicao_original(valores):
            # Restaura nomes quando a etapa de treino preservou um DataFrame.
            if hasattr(estimador, "feature_names_in_"):
                valores = pd.DataFrame(valores, columns=nomes)
            predicao = estimador.predict(valores)
            return modelo.transformer_.inverse_transform(predicao.reshape(-1, 1)).ravel()

        explicador = shap.Explainer(
            predicao_original, matriz_referencia, algorithm="permutation",
            feature_names=list(nomes), seed=random_state,
        )
    elif hasattr(estimador, "coef_"):
        explicador = shap.LinearExplainer(estimador, matriz_referencia, feature_names=list(nomes))
    else:
        explicador = shap.TreeExplainer(estimador, feature_names=list(nomes))
    valores = explicador(matriz)
    if is_classifier(estimador):
        classes = list(estimador.classes_)
        if len(classes) != 2 or classe_positiva not in classes:
            raise ValueError("Informe uma classe positiva de um classificador binário.")
        indice = classes.index(classe_positiva)
        if valores.values.ndim == 3:
            return valores[:, :, indice]
        if indice == 0:
            return shap.Explanation(
                values=-valores.values, base_values=-valores.base_values,
                data=valores.data, feature_names=list(nomes),
            )
    return valores


def importancia_shap(valores, *, top_n=None):
    """Ordena features pela média do valor absoluto da contribuição SHAP."""
    if valores.values.ndim != 2:
        raise ValueError("Informe uma explicação SHAP com linhas e features de uma saída.")
    tabela = pd.DataFrame({
        "variavel": valores.feature_names,
        "shap_absoluto_medio": np.abs(valores.values).mean(axis=0),
    }).sort_values("shap_absoluto_medio", ascending=False, ignore_index=True)
    return tabela if top_n is None else tabela.head(top_n)


def plota_shap(valores, *, modo="beeswarm", linha=0, max_display=20):
    """Desenha explicação global em beeswarm ou barras, ou local em waterfall."""
    import shap

    if modo == "beeswarm":
        return shap.plots.beeswarm(valores, max_display=max_display, show=False)
    if modo == "barras":
        return shap.plots.bar(valores, max_display=max_display, show=False)
    if modo == "waterfall":
        shap.plots.waterfall(valores[linha], max_display=max_display, show=False)
        return plt.gca()
    raise ValueError("Use modo='beeswarm', 'barras' ou 'waterfall'.")


def plota_shap_por_book(valores, books, *, top_n=20, titulo="Importância SHAP por feature e book"):
    """Mostra o peso relativo de cada feature e soma esses pesos por book.

    Passe os nomes de features na saída do pipeline. Feature sem book
    entra em 'Outros'. O denominador inclui todas as features explicadas.
    """
    feature_para_book = {}
    for book, features in books.items():
        for feature in features:
            if feature in feature_para_book:
                raise ValueError(f"A feature '{feature}' foi associada a mais de um book.")
            feature_para_book[feature] = book

    tabela = importancia_shap(valores)
    tabela["book"] = tabela["variavel"].map(feature_para_book).fillna("Outros")
    total = tabela["shap_absoluto_medio"].sum()
    tabela["percentual"] = 100 * tabela["shap_absoluto_medio"] / total if total else 0.0
    por_book = tabela.groupby("book", as_index=False)["percentual"].sum()
    por_book = por_book.sort_values("percentual", ascending=False, ignore_index=True)

    figura, (ax_features, ax_books) = plt.subplots(1, 2, figsize=(13, 6))
    for eixo, dados, coluna, subtitulo in (
        (ax_features, tabela.head(top_n), "variavel", "Features"),
        (ax_books, por_book, "book", "Books"),
    ):
        dados = dados.iloc[::-1]
        barras = eixo.barh(dados[coluna], dados["percentual"], color="#1FB3E5")
        eixo.bar_label(barras, fmt="%.1f%%", padding=3)
        eixo.margins(x=.2)
        eixo.set(title=subtitulo, xlabel="Participação na importância SHAP (%)")
    figura.suptitle(titulo)
    figura.tight_layout()
    return figura, tabela, por_book


# ============================================================================
# 12. Persistência
# ============================================================================
def salva_modelo(modelo, caminho):
    """Persiste o modelo ou pipeline ajustado. O diretório deve existir."""
    joblib.dump(modelo, caminho)


def carrega_modelo(caminho):
    """Carrega um artefato joblib de origem confiável."""
    return joblib.load(caminho)
