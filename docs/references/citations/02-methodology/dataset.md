> [!check] Status: em uso na monografia
> - `alarfaj2022`: consta do `refbib.bib`, citado em Metodologia › Conjunto de Dados, na PCA aplicada às variáveis da base por confidencialidade. Os demais grifos da obra ficam nas notas de Introdução e de Trabalhos Correlatos.
> - `ghalwash2025`: consta do `refbib.bib`, citado em Metodologia › Conjunto de Dados, nas componentes da PCA como variáveis independentes do domínio. Os demais grifos da obra ficam na nota de Trabalhos Correlatos.
> - `moulavi2014`: consta do `refbib.bib`, citado na legenda da Figura 4.1 (Metodologia › Conjunto de Dados), na densidade das transações legítimas estimada com núcleo gaussiano. Os demais grifos da obra ficam nas notas de Introdução e de Trabalhos Correlatos.
> - `kaggle2018`, também citado na seção para as variáveis não fornecidas e as não transformadas, é a página do conjunto de dados, sem PDF.

## Anonimização pela PCA

> [!PDF|yellow] [[alarfaj2022_credit-card-fraud-detection-state-of-the-art.pdf#page=5&selection=30,17,33,49&color=yellow|alarfaj2022_credit-card-fraud-detection-state-of-the-art, p.5]]
> > Because disclosing a consumer’s transaction details is considered a problem of confidentiality, the main component analysis is applied to the majority of the dataset’s features using principal component analysis (PCA)
>
> Página 39704 da revista. Sustenta que a PCA foi aplicada à maior parte das variáveis da base porque divulgar os detalhes das transações é um problema de confidencialidade.

^alarfaj2022-p5

> [!PDF|yellow] [[ghalwash2025_dbscan-augmented-disjunctive-voting-ensemble.pdf#page=4&selection=54,5,56,42&color=yellow|ghalwash2025_dbscan-augmented-disjunctive-voting-ensemble, p.4]]
> > PCA-transformed features safeguard sensitive details while retaining useful patterns for evaluating models on anonymized, domain-independent features
>
> Sustenta que, em bases anonimizadas pela PCA, as componentes preservam os padrões úteis à avaliação dos modelos, mas são variáveis independentes do domínio. A consequência de não poder usar o conhecimento sobre as fraudes para criar ou selecionar variáveis é dedução do autor.

^ghalwash2025-p4

## Densidade das transações legítimas

> [!PDF|yellow] [[moulavi2014_density-based-clustering-validation.pdf#page=3&selection=309,37,313,43&color=yellow|moulavi2014_density-based-clustering-validation, p.3]]
> > consider all the points in a cluster in a way that closer objects have a greater contribution to the density than farther objects. This is a common property in density estimate methods such as Gaussian kernel density estimation.
>
> Página 841 dos anais (as nove páginas do PDF correspondem às p. 839 a 847). Sustenta a estimativa de densidade com núcleo gaussiano, que considera todos os pontos e dá mais peso aos mais próximos, usada para delimitar as regiões mais densas das transações legítimas na Figura 4.1.

^moulavi2014-p3
